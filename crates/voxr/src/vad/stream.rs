//! Stateful per-chunk Silero VAD gate and streaming speech segmenter.
//!
//! [`VadGate`] holds a [`SileroVad`] model together with its per-stream
//! [`VadState`] (LSTM `(h, c)` and sample context) so callers feed one
//! fixed-size PCM chunk at a time without reloading weights or manually
//! threading state.
//!
//! [`VadStreamSegmenter`] is a pure, model-free state machine that turns
//! per-chunk speech probabilities and PCM chunks into streaming
//! [`VadStreamEvent`] values with hysteresis, onset confirmation, circular
//! pre-roll buffering, hangover silence, short-utterance cancellation, and
//! sample-exact max-duration splitting.
//!
//! [`VadStreamGate`] composes [`VadGate`] and [`VadStreamSegmenter`] into a
//! single stateful streaming entry point.

use std::path::Path;

use boostr::model::audio::vad::{SileroVad, VadConfig, VadState};
use numr::dtype::DType;
use numr::ops::{ConvOps, TensorOps};
use numr::runtime::{Runtime, RuntimeClient};

use crate::error::{Error, Result};

/// Stateful per-chunk Silero VAD runner for one audio stream.
///
/// Retains the model weights, LSTM `(h, c)` tensors, and carried audio context
/// across chunks. Call [`VadGate::reset_states`] at turn boundaries or barge-in
/// to zero the LSTM state and context without reloading weights.
pub struct VadGate<R: Runtime> {
    vad: SileroVad<R>,
    state: VadState<R>,
    device: R::Device,
}

impl<R: Runtime<DType = DType>> VadGate<R> {
    /// Wrap an already-loaded [`SileroVad`] with fresh zeroed streaming state.
    pub fn new(vad: SileroVad<R>, device: R::Device) -> Result<Self> {
        let state = vad.new_state(&device)?;
        Ok(Self { vad, state, device })
    }

    /// Load a Silero VAD checkpoint from `dir` (or a direct `.safetensors`
    /// file path) and allocate fresh streaming state.
    ///
    /// When `dir` is a directory, this checks `silero_vad_16k.safetensors`,
    /// `model.safetensors` (16 kHz), and `silero_vad_8k.safetensors` (8 kHz)
    /// in that order.
    pub fn from_dir(dir: impl AsRef<Path>, device: R::Device) -> Result<Self> {
        let path = dir.as_ref();
        if path.is_file() {
            let vad = SileroVad::from_safetensors(path, &device)?;
            return Self::new(vad, device);
        }
        if !path.is_dir() {
            return Err(Error::ModelError {
                reason: format!(
                    "Silero VAD path does not exist: {}; pass a checkpoint directory or .safetensors file",
                    path.display()
                ),
            });
        }

        let candidates = [
            ("silero_vad_16k.safetensors", VadConfig::silero_16k()),
            ("model.safetensors", VadConfig::silero_16k()),
            ("silero_vad_8k.safetensors", VadConfig::silero_8k()),
        ];
        for (name, config) in candidates {
            let candidate = path.join(name);
            if candidate.is_file() {
                let vad = SileroVad::from_safetensors_with(&candidate, &device, config)?;
                return Self::new(vad, device);
            }
        }

        Err(Error::ModelError {
            reason: format!(
                "no Silero VAD checkpoint found in {}; expected silero_vad_16k.safetensors, model.safetensors, or silero_vad_8k.safetensors",
                path.display()
            ),
        })
    }

    /// Load a 16 kHz Silero VAD checkpoint from a `.safetensors` file.
    pub fn from_safetensors(path: impl AsRef<Path>, device: R::Device) -> Result<Self> {
        let vad = SileroVad::from_safetensors(path, &device)?;
        Self::new(vad, device)
    }

    /// Load a Silero VAD checkpoint with an explicit [`VadConfig`] (e.g.
    /// [`VadConfig::silero_8k`]).
    pub fn from_safetensors_with(
        path: impl AsRef<Path>,
        device: R::Device,
        config: VadConfig,
    ) -> Result<Self> {
        let vad = SileroVad::from_safetensors_with(path, &device, config)?;
        Self::new(vad, device)
    }

    /// Score one PCM chunk of exactly `config().chunk_samples` samples (512 at
    /// 16 kHz, 256 at 8 kHz), advancing the internal LSTM state and context.
    pub fn process_chunk<C>(&mut self, client: &C, pcm_f32: &[f32]) -> Result<f32>
    where
        C: RuntimeClient<R> + TensorOps<R> + ConvOps<R>,
    {
        let expected = self.vad.config().chunk_samples;
        if pcm_f32.len() != expected {
            return Err(Error::InvalidArgument {
                arg: "pcm_f32",
                reason: format!(
                    "expected exactly {expected} samples for {} Hz Silero VAD, got {}",
                    self.vad.config().sample_rate,
                    pcm_f32.len()
                ),
            });
        }
        let prob = self
            .vad
            .chunk_probability(client, &mut self.state, pcm_f32)?;
        Ok(prob)
    }

    /// Zero the LSTM `(h, c)` state and sample context without reloading
    /// weights.
    pub fn reset_states(&mut self) -> Result<()> {
        self.state.reset(self.vad.config(), &self.device)?;
        Ok(())
    }

    /// Active model geometry (sample rate, chunk size, context size).
    pub fn config(&self) -> &VadConfig {
        self.vad.config()
    }

    /// Borrow the underlying [`SileroVad`] model.
    pub fn vad(&self) -> &SileroVad<R> {
        &self.vad
    }

    /// Borrow the current streaming [`VadState`].
    pub fn state(&self) -> &VadState<R> {
        &self.state
    }

    /// Borrow the device this gate allocates state on.
    pub fn device(&self) -> &R::Device {
        &self.device
    }

    /// Consume the gate and return the underlying [`SileroVad`] model.
    pub fn into_inner(self) -> SileroVad<R> {
        self.vad
    }
}

/// Configuration for [`VadStreamSegmenter`] and [`VadStreamGate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadStreamOptions {
    /// Probability at or above which a chunk counts as speech onset.
    pub threshold: f32,
    /// Probability below which a chunk counts as silence during active speech.
    /// `None` derives `(threshold - 0.15).max(0.01)` for hysteresis.
    pub neg_threshold: Option<f32>,
    /// Consecutive chunks with `prob >= threshold` required to emit
    /// [`VadStreamEvent::SpeechStart`]. Must be at least 1.
    pub onset_frames: usize,
    /// Pre-roll audio retained in the circular ring buffer before onset (ms).
    pub pre_roll_ms: u32,
    /// Continuous silence (`prob < neg_threshold`) required to close an active
    /// speech segment (ms).
    pub hangover_silence_ms: u32,
    /// Minimum speech duration (excluding pre-roll and closing hangover
    /// silence). Segments shorter than this emit
    /// [`VadStreamEvent::SpeechCancel`] instead of
    /// [`VadStreamEvent::SpeechEnd`]. The rest of an utterance split at
    /// [`max_speech_ms`](Self::max_speech_ms) is speech already confirmed, so
    /// it ends in [`VadStreamEvent::SpeechEnd`] however short it is.
    pub min_speech_ms: u32,
    /// Optional hard cap on emitted segment duration (ms). Reaching the cap
    /// emits [`VadStreamEvent::SpeechEnd`] and starts the next segment at the
    /// exact same `end_sample` with empty pre-roll.
    pub max_speech_ms: Option<u32>,
}

impl Default for VadStreamOptions {
    fn default() -> Self {
        Self {
            threshold: 0.5,
            neg_threshold: None,
            onset_frames: 2,
            pre_roll_ms: 200,
            hangover_silence_ms: 300,
            min_speech_ms: 250,
            max_speech_ms: None,
        }
    }
}

impl VadStreamOptions {
    /// Effective silence threshold during active speech.
    pub fn effective_neg_threshold(&self) -> f32 {
        self.neg_threshold
            .unwrap_or_else(|| (self.threshold - 0.15).max(0.01))
    }

    /// Check all option invariants before constructing a segmenter.
    pub fn validate(&self) -> Result<()> {
        if !self.threshold.is_finite() || self.threshold <= 0.0 || self.threshold > 1.0 {
            return Err(Error::InvalidArgument {
                arg: "opts.threshold",
                reason: format!("must be finite and in (0, 1], got {}", self.threshold),
            });
        }
        if let Some(neg) = self.neg_threshold
            && (!neg.is_finite() || neg <= 0.0 || neg >= self.threshold)
        {
            return Err(Error::InvalidArgument {
                arg: "opts.neg_threshold",
                reason: format!(
                    "must be finite and in (0, threshold), got {neg} against threshold {}",
                    self.threshold
                ),
            });
        }
        if self.onset_frames == 0 {
            return Err(Error::InvalidArgument {
                arg: "opts.onset_frames",
                reason: "must be at least 1".to_string(),
            });
        }
        if let Some(max_ms) = self.max_speech_ms {
            if max_ms == 0 {
                return Err(Error::InvalidArgument {
                    arg: "opts.max_speech_ms",
                    reason: "must be non-zero when set".to_string(),
                });
            }
            if max_ms < self.min_speech_ms {
                return Err(Error::InvalidArgument {
                    arg: "opts.max_speech_ms",
                    reason: format!(
                        "must be >= min_speech_ms ({}), got {max_ms}",
                        self.min_speech_ms
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Event emitted by [`VadStreamSegmenter::push`] and
/// [`VadStreamGate::process_chunk`].
#[derive(Debug, Clone, PartialEq)]
pub enum VadStreamEvent {
    /// No active speech segment (or still confirming onset).
    Silence {
        /// Speech probability for this chunk.
        prob: f32,
    },
    /// Speech onset confirmed after `onset_frames` consecutive chunks at or
    /// above `threshold`.
    SpeechStart {
        /// Speech probability of the confirming chunk.
        prob: f32,
        /// Pre-roll samples followed by the confirming onset chunks.
        audio: Vec<f32>,
    },
    /// Continuation chunk inside an active speech segment.
    SpeechChunk {
        /// Speech probability for this chunk.
        prob: f32,
    },
    /// Completed speech segment (via hangover silence, `max_speech_ms` split,
    /// or [`VadStreamSegmenter::flush`]).
    SpeechEnd {
        /// Complete segment audio (`audio.len() == end_sample - start_sample`).
        audio: Vec<f32>,
        /// Inclusive stream sample index of `audio[0]`.
        start_sample: usize,
        /// Exclusive stream sample index one past the end of `audio`.
        end_sample: usize,
    },
    /// An active segment closed before reaching `min_speech_ms`.
    SpeechCancel {
        /// Active speech duration in samples (excluding pre-roll and closing
        /// hangover silence).
        duration_samples: usize,
    },
}

/// Flat fixed-capacity circular ring buffer for pre-roll samples.
struct PreRollRing {
    buf: Vec<f32>,
    cap: usize,
    head: usize,
    len: usize,
}

impl PreRollRing {
    fn new(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap],
            cap,
            head: 0,
            len: 0,
        }
    }

    fn push_slice(&mut self, samples: &[f32]) {
        if self.cap == 0 || samples.is_empty() {
            return;
        }
        if samples.len() >= self.cap {
            let tail = &samples[samples.len() - self.cap..];
            self.buf.copy_from_slice(tail);
            self.head = 0;
            self.len = self.cap;
            return;
        }
        let first = (self.cap - self.head).min(samples.len());
        self.buf[self.head..self.head + first].copy_from_slice(&samples[..first]);
        let rem = samples.len() - first;
        if rem > 0 {
            self.buf[..rem].copy_from_slice(&samples[first..]);
        }
        self.head = (self.head + samples.len()) % self.cap;
        self.len = (self.len + samples.len()).min(self.cap);
    }

    fn drain_into(&mut self, out: &mut Vec<f32>) -> usize {
        let count = self.len;
        if count == 0 {
            return 0;
        }
        let start = (self.head + self.cap - count) % self.cap;
        let first = (self.cap - start).min(count);
        out.extend_from_slice(&self.buf[start..start + first]);
        let rem = count - first;
        if rem > 0 {
            out.extend_from_slice(&self.buf[..rem]);
        }
        self.head = 0;
        self.len = 0;
        count
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}

fn ms_to_samples(ms: u32, sample_rate: usize) -> usize {
    ((ms as u64 * sample_rate as u64) / 1000) as usize
}

/// Pure, model-free streaming speech segmenter.
///
/// Consumes `(prob, pcm_chunk)` pairs and emits [`VadStreamEvent`] values.
/// Keeps a flat circular `pre_roll` ring buffer and a separate `pending_onset`
/// buffer so aborted onsets flush back into `pre_roll` without duplicating or
/// dropping samples.
pub struct VadStreamSegmenter {
    sample_rate: usize,
    chunk_samples: usize,
    opts: VadStreamOptions,
    neg_threshold: f32,
    hangover_silence_samples: usize,
    min_speech_samples: usize,
    max_speech_samples: Option<usize>,

    total_samples: usize,
    pre_roll: PreRollRing,
    pending_onset: Vec<f32>,
    onset_count: usize,

    in_speech: bool,
    speech_buf: Vec<f32>,
    segment_start_sample: usize,
    segment_pre_roll_samples: usize,
    trailing_silence_samples: usize,
    /// The active segment is the rest of an utterance split at the cap.
    continues_split: bool,
}

impl VadStreamSegmenter {
    /// Construct a new streaming segmenter for audio at `sample_rate` Hz fed
    /// in fixed chunks of `chunk_samples`.
    pub fn new(sample_rate: usize, chunk_samples: usize, opts: VadStreamOptions) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "must be non-zero".to_string(),
            });
        }
        if chunk_samples == 0 {
            return Err(Error::InvalidArgument {
                arg: "chunk_samples",
                reason: "must be non-zero".to_string(),
            });
        }
        opts.validate()?;

        let pre_roll_samples = ms_to_samples(opts.pre_roll_ms, sample_rate);
        let hangover_silence_samples = ms_to_samples(opts.hangover_silence_ms, sample_rate);
        let min_speech_samples = ms_to_samples(opts.min_speech_ms, sample_rate);
        let max_speech_samples = opts
            .max_speech_ms
            .map(|ms| ms_to_samples(ms, sample_rate).max(1));

        Ok(Self {
            sample_rate,
            chunk_samples,
            opts,
            neg_threshold: opts.effective_neg_threshold(),
            hangover_silence_samples,
            min_speech_samples,
            max_speech_samples,
            total_samples: 0,
            pre_roll: PreRollRing::new(pre_roll_samples),
            pending_onset: Vec::with_capacity(opts.onset_frames * chunk_samples),
            onset_count: 0,
            in_speech: false,
            speech_buf: Vec::new(),
            segment_start_sample: 0,
            segment_pre_roll_samples: 0,
            trailing_silence_samples: 0,
            continues_split: false,
        })
    }

    /// Whether a segment of `speech` samples is too short to be an utterance.
    /// The rest of a split one is too short only when it holds no speech.
    fn is_too_short(&self, speech: usize) -> bool {
        speech < self.min_speech_samples && !(self.continues_split && speech > 0)
    }

    /// Feed one chunk and its speech probability into the state machine.
    pub fn push(&mut self, prob: f32, chunk: &[f32]) -> Result<VadStreamEvent> {
        if !prob.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "prob",
                reason: format!("must be finite, got {prob}"),
            });
        }
        if chunk.len() != self.chunk_samples {
            return Err(Error::InvalidArgument {
                arg: "chunk",
                reason: format!(
                    "expected exactly {} samples, got {}",
                    self.chunk_samples,
                    chunk.len()
                ),
            });
        }

        self.total_samples += chunk.len();

        if !self.in_speech {
            if prob >= self.opts.threshold {
                self.pending_onset.extend_from_slice(chunk);
                self.onset_count += 1;

                if self.onset_count >= self.opts.onset_frames {
                    let mut start_audio =
                        Vec::with_capacity(self.pre_roll.len + self.pending_onset.len());
                    let pre_roll_len = self.pre_roll.drain_into(&mut start_audio);
                    start_audio.extend_from_slice(&self.pending_onset);
                    self.pending_onset.clear();
                    self.onset_count = 0;

                    self.segment_start_sample = self.total_samples - start_audio.len();
                    self.segment_pre_roll_samples = pre_roll_len;
                    self.trailing_silence_samples = 0;
                    self.speech_buf.clear();
                    self.speech_buf.extend_from_slice(&start_audio);
                    self.in_speech = true;
                    self.continues_split = false;

                    return Ok(VadStreamEvent::SpeechStart {
                        prob,
                        audio: start_audio,
                    });
                }

                return Ok(VadStreamEvent::Silence { prob });
            }

            // Below threshold while not in speech: flush any aborted onset into
            // pre_roll first so no onset samples are duplicated or dropped.
            if self.onset_count > 0 {
                self.pre_roll.push_slice(&self.pending_onset);
                self.pending_onset.clear();
                self.onset_count = 0;
            }
            self.pre_roll.push_slice(chunk);
            return Ok(VadStreamEvent::Silence { prob });
        }

        // Active speech segment.
        self.speech_buf.extend_from_slice(chunk);

        if prob < self.neg_threshold {
            self.trailing_silence_samples += chunk.len();
        } else {
            self.trailing_silence_samples = 0;
        }

        // The chunk that completes the pause can also cross the cap. Only
        // silence is cut off here; speech past the cap is split below.
        let past_cap = self
            .max_speech_samples
            .map_or(0, |max| self.speech_buf.len().saturating_sub(max));

        if self.trailing_silence_samples > 0
            && self.trailing_silence_samples >= self.hangover_silence_samples
            && past_cap <= self.trailing_silence_samples
        {
            let speech_duration = self
                .speech_buf
                .len()
                .saturating_sub(self.segment_pre_roll_samples)
                .saturating_sub(self.trailing_silence_samples);

            self.in_speech = false;
            self.segment_pre_roll_samples = 0;
            self.trailing_silence_samples = 0;

            if self.is_too_short(speech_duration) {
                // Keep recent non-emitted audio in pre_roll for the next onset.
                self.pre_roll.push_slice(&self.speech_buf);
                self.speech_buf.clear();
                return Ok(VadStreamEvent::SpeechCancel {
                    duration_samples: speech_duration,
                });
            }

            let silence = self.speech_buf.split_off(self.speech_buf.len() - past_cap);
            self.pre_roll.push_slice(&silence);
            let audio = std::mem::take(&mut self.speech_buf);
            let start_sample = self.segment_start_sample;
            let end_sample = start_sample + audio.len();
            return Ok(VadStreamEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            });
        }

        if let Some(max_samples) = self.max_speech_samples
            && self.speech_buf.len() >= max_samples
        {
            let overflow = self.speech_buf.split_off(max_samples);
            let audio = std::mem::replace(&mut self.speech_buf, overflow);
            let start_sample = self.segment_start_sample;
            let end_sample = start_sample + audio.len();

            // Immediately begin the next segment at the exact same end_sample
            // with empty pre-roll (zero duplicate or lost samples).
            self.segment_start_sample = end_sample;
            self.segment_pre_roll_samples = 0;
            self.trailing_silence_samples =
                self.trailing_silence_samples.min(self.speech_buf.len());
            self.in_speech = true;
            self.continues_split = true;

            return Ok(VadStreamEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            });
        }

        Ok(VadStreamEvent::SpeechChunk { prob })
    }

    /// Finalize an in-progress segment at end-of-stream.
    ///
    /// Idempotent: returns `None` when not in speech (or when called again
    /// after already flushing). Emits [`VadStreamEvent::SpeechCancel`] if the
    /// active segment is shorter than `min_speech_ms`.
    pub fn flush(&mut self) -> Option<VadStreamEvent> {
        if !self.in_speech {
            self.pending_onset.clear();
            self.onset_count = 0;
            return None;
        }

        self.in_speech = false;
        let pre_roll_len = self.segment_pre_roll_samples;
        let trailing_silence = self.trailing_silence_samples;
        self.segment_pre_roll_samples = 0;
        self.trailing_silence_samples = 0;

        if self.speech_buf.is_empty() {
            return None;
        }

        let speech_duration = self
            .speech_buf
            .len()
            .saturating_sub(pre_roll_len)
            .saturating_sub(trailing_silence);

        if self.is_too_short(speech_duration) {
            self.speech_buf.clear();
            return Some(VadStreamEvent::SpeechCancel {
                duration_samples: speech_duration,
            });
        }

        let audio = std::mem::take(&mut self.speech_buf);
        let start_sample = self.segment_start_sample;
        let end_sample = start_sample + audio.len();
        Some(VadStreamEvent::SpeechEnd {
            audio,
            start_sample,
            end_sample,
        })
    }

    /// Clear all buffered audio, sample counters, and speech state.
    pub fn reset(&mut self) {
        self.total_samples = 0;
        self.pre_roll.clear();
        self.pending_onset.clear();
        self.onset_count = 0;
        self.in_speech = false;
        self.speech_buf.clear();
        self.segment_start_sample = 0;
        self.segment_pre_roll_samples = 0;
        self.trailing_silence_samples = 0;
        self.continues_split = false;
    }

    /// Whether a speech segment is currently active.
    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// Buffered audio samples of the active speech segment (empty when idle).
    pub fn active_audio(&self) -> &[f32] {
        &self.speech_buf
    }

    /// Total number of samples pushed since creation or last [`reset`](Self::reset).
    pub fn total_samples(&self) -> usize {
        self.total_samples
    }

    /// Active segmenter options.
    pub fn options(&self) -> &VadStreamOptions {
        &self.opts
    }

    /// Configured sample rate in Hz.
    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Expected number of samples per chunk.
    pub fn chunk_samples(&self) -> usize {
        self.chunk_samples
    }
}

/// Streaming VAD gate composing [`VadGate`] (Silero model + LSTM state) with
/// [`VadStreamSegmenter`] (stateful speech boundary machine).
pub struct VadStreamGate<R: Runtime> {
    gate: VadGate<R>,
    segmenter: VadStreamSegmenter,
}

impl<R: Runtime<DType = DType>> VadStreamGate<R> {
    /// Compose an existing [`VadGate`] with a [`VadStreamSegmenter`] configured
    /// from `opts`.
    pub fn new(gate: VadGate<R>, opts: VadStreamOptions) -> Result<Self> {
        let config = *gate.config();
        let segmenter = VadStreamSegmenter::new(config.sample_rate, config.chunk_samples, opts)?;
        Ok(Self { gate, segmenter })
    }

    /// Build directly from a [`SileroVad`] model, device, and streaming
    /// options.
    pub fn from_vad(vad: SileroVad<R>, device: R::Device, opts: VadStreamOptions) -> Result<Self> {
        let gate = VadGate::new(vad, device)?;
        Self::new(gate, opts)
    }

    /// Load a Silero VAD checkpoint from `dir` (or a `.safetensors` file) and
    /// configure streaming segmentation.
    pub fn from_dir(
        dir: impl AsRef<Path>,
        device: R::Device,
        opts: VadStreamOptions,
    ) -> Result<Self> {
        let gate = VadGate::from_dir(dir, device)?;
        Self::new(gate, opts)
    }

    /// Run Silero VAD on one PCM chunk and advance the speech segmenter.
    pub fn process_chunk<C>(&mut self, client: &C, pcm_f32: &[f32]) -> Result<VadStreamEvent>
    where
        C: RuntimeClient<R> + TensorOps<R> + ConvOps<R>,
    {
        let prob = self.gate.process_chunk(client, pcm_f32)?;
        self.segmenter.push(prob, pcm_f32)
    }

    /// Finalize any active speech segment at end-of-stream (idempotent).
    pub fn flush(&mut self) -> Option<VadStreamEvent> {
        self.segmenter.flush()
    }

    /// Reset both the Silero LSTM/context state and the segmenter state.
    pub fn reset(&mut self) -> Result<()> {
        self.gate.reset_states()?;
        self.segmenter.reset();
        Ok(())
    }

    /// Borrow the underlying [`VadGate`].
    pub fn gate(&self) -> &VadGate<R> {
        &self.gate
    }

    /// Borrow the underlying [`VadStreamSegmenter`].
    pub fn segmenter(&self) -> &VadStreamSegmenter {
        &self.segmenter
    }

    /// Active model geometry.
    pub fn config(&self) -> &VadConfig {
        self.gate.config()
    }

    /// Active segmenter options.
    pub fn options(&self) -> &VadStreamOptions {
        self.segmenter.options()
    }

    /// Buffered audio samples of the active speech segment (empty when idle).
    pub fn active_audio(&self) -> &[f32] {
        self.segmenter.active_audio()
    }

    /// Consume the stream gate and return its constituent [`VadGate`] and
    /// [`VadStreamSegmenter`].
    pub fn into_inner(self) -> (VadGate<R>, VadStreamSegmenter) {
        (self.gate, self.segmenter)
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use super::*;
    use boostr::model::audio::vad::{ENCODER_KERNEL, HIDDEN_SIZE, SileroVadWeights};
    use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
    use numr::tensor::Tensor;

    fn patterned(shape: &[usize], scale: f32, device: &CpuDevice) -> Tensor<CpuRuntime> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| scale * ((i % 17) as f32 - 8.0)).collect();
        Tensor::<CpuRuntime>::from_slice(&data, shape, device).expect("patterned tensor")
    }

    fn synthetic_vad(config: VadConfig, device: &CpuDevice) -> SileroVad<CpuRuntime> {
        let bins = config.freq_bins();
        let encoder: Vec<_> = config
            .encoder_channels()
            .iter()
            .map(|&(in_c, out_c)| {
                (
                    patterned(&[out_c, in_c, ENCODER_KERNEL], 0.001, device),
                    patterned(&[out_c], 0.01, device),
                )
            })
            .collect();
        let weights = SileroVadWeights {
            stft_basis: patterned(&[2 * bins, 1, config.n_fft], 0.002, device),
            encoder,
            rnn_weight_ih: patterned(&[4 * HIDDEN_SIZE, HIDDEN_SIZE], 0.001, device),
            rnn_weight_hh: patterned(&[4 * HIDDEN_SIZE, HIDDEN_SIZE], 0.001, device),
            rnn_bias_ih: patterned(&[4 * HIDDEN_SIZE], 0.01, device),
            rnn_bias_hh: patterned(&[4 * HIDDEN_SIZE], 0.01, device),
            head_weight: patterned(&[1, HIDDEN_SIZE, 1], 0.01, device),
            head_bias: patterned(&[1], 0.02, device),
        };
        SileroVad::new(config, weights).expect("synthetic weights are shape-correct")
    }

    /// Generate a chunk whose samples equal their global stream indices so
    /// every sample can be checked for exact continuity without collisions.
    fn ramp_chunk(start_idx: usize, len: usize) -> Vec<f32> {
        (start_idx..start_idx + len).map(|i| i as f32).collect()
    }

    fn sine_chunk(chunk_idx: usize, len: usize) -> Vec<f32> {
        let base = chunk_idx * len;
        (0..len)
            .map(|i| ((base + i) as f32 * 0.013).sin() * 0.4)
            .collect()
    }

    #[test]
    fn options_validation_rejects_invalid_values() {
        assert!(VadStreamOptions::default().validate().is_ok());

        for bad_t in [0.0, -0.1, 1.1, f32::NAN, f32::INFINITY] {
            let opts = VadStreamOptions {
                threshold: bad_t,
                ..VadStreamOptions::default()
            };
            assert!(opts.validate().is_err(), "threshold {bad_t} must fail");
        }

        for bad_neg in [0.0, -0.2, 0.5, 0.8, f32::NAN] {
            let opts = VadStreamOptions {
                threshold: 0.5,
                neg_threshold: Some(bad_neg),
                ..VadStreamOptions::default()
            };
            assert!(
                opts.validate().is_err(),
                "neg_threshold {bad_neg} must fail"
            );
        }

        let zero_onset = VadStreamOptions {
            onset_frames: 0,
            ..VadStreamOptions::default()
        };
        assert!(zero_onset.validate().is_err());

        let zero_max = VadStreamOptions {
            max_speech_ms: Some(0),
            ..VadStreamOptions::default()
        };
        assert!(zero_max.validate().is_err());

        let max_below_min = VadStreamOptions {
            min_speech_ms: 500,
            max_speech_ms: Some(400),
            ..VadStreamOptions::default()
        };
        assert!(max_below_min.validate().is_err());
    }

    #[test]
    fn vad_gate_16k_and_8k_chunk_length_and_reset_zero_drift() {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());

        for config in [VadConfig::silero_16k(), VadConfig::silero_8k()] {
            let chunk_len = config.chunk_samples;
            let vad1 = synthetic_vad(config, &device);
            let vad2 = synthetic_vad(config, &device);
            let mut gate = VadGate::new(vad1, device.clone()).expect("gate");

            // Wrong chunk length must be rejected.
            let bad_short = vec![0.0f32; chunk_len - 1];
            let err = gate
                .process_chunk(&client, &bad_short)
                .expect_err("short chunk must fail");
            assert!(matches!(err, Error::InvalidArgument { arg: "pcm_f32", .. }));

            let bad_long = vec![0.0f32; chunk_len + 1];
            let err = gate
                .process_chunk(&client, &bad_long)
                .expect_err("long chunk must fail");
            assert!(matches!(err, Error::InvalidArgument { arg: "pcm_f32", .. }));

            // Run 5 chunks to advance LSTM (h, c) and context.
            let mut first_run = Vec::new();
            for i in 0..5 {
                let chunk = sine_chunk(i, chunk_len);
                let p = gate.process_chunk(&client, &chunk).expect("process_chunk");
                assert!((0.0..=1.0).contains(&p), "prob out of [0, 1]: {p}");
                first_run.push(p);
            }

            // Reset states and verify bit-exact zero-drift equivalence with a
            // fresh SileroVad + VadState.
            gate.reset_states().expect("reset_states");
            let mut fresh_state = vad2.new_state(&device).expect("fresh state");
            for (i, &orig_p) in first_run.iter().enumerate() {
                let chunk = sine_chunk(i, chunk_len);
                let after_reset = gate
                    .process_chunk(&client, &chunk)
                    .expect("process_chunk after reset");
                let fresh_p = vad2
                    .chunk_probability(&client, &mut fresh_state, &chunk)
                    .expect("fresh chunk_probability");
                assert_eq!(
                    after_reset.to_bits(),
                    orig_p.to_bits(),
                    "rate {} chunk {i}: reset_states drifted from first run",
                    config.sample_rate
                );
                assert_eq!(
                    after_reset.to_bits(),
                    fresh_p.to_bits(),
                    "rate {} chunk {i}: reset_states drifted from fresh SileroVad",
                    config.sample_rate
                );
            }
        }
    }

    #[test]
    fn segmenter_hysteresis_keeps_speech_alive_between_neg_and_pos_thresholds() {
        // 1000 Hz, 100 samples/chunk => 100 ms/chunk.
        let opts = VadStreamOptions {
            threshold: 0.6,
            neg_threshold: Some(0.3),
            onset_frames: 1,
            pre_roll_ms: 0,
            hangover_silence_ms: 200, // 2 chunks
            min_speech_ms: 100,
            max_speech_ms: None,
        };
        let mut seg = VadStreamSegmenter::new(1000, 100, opts).expect("segmenter");

        // Chunk 0: onset (>= 0.6)
        let ev0 = seg.push(0.7, &ramp_chunk(0, 100)).unwrap();
        assert!(matches!(ev0, VadStreamEvent::SpeechStart { .. }));

        // Chunk 1: dip into hysteresis band [0.3, 0.6) -> must NOT count as silence.
        let ev1 = seg.push(0.4, &ramp_chunk(100, 100)).unwrap();
        assert_eq!(ev1, VadStreamEvent::SpeechChunk { prob: 0.4 });

        // Chunk 2: another dip in hysteresis band -> still alive.
        let ev2 = seg.push(0.3, &ramp_chunk(200, 100)).unwrap();
        assert_eq!(ev2, VadStreamEvent::SpeechChunk { prob: 0.3 });

        // Chunk 3: below neg_threshold (100 ms silence, < 200 ms hangover) -> still alive.
        let ev3 = seg.push(0.2, &ramp_chunk(300, 100)).unwrap();
        assert_eq!(ev3, VadStreamEvent::SpeechChunk { prob: 0.2 });

        // Chunk 4: back into hysteresis band -> resets trailing silence counter.
        let ev4 = seg.push(0.35, &ramp_chunk(400, 100)).unwrap();
        assert_eq!(ev4, VadStreamEvent::SpeechChunk { prob: 0.35 });

        // Chunks 5 & 6: two consecutive chunks below neg_threshold (200 ms) -> closes.
        let ev5 = seg.push(0.1, &ramp_chunk(500, 100)).unwrap();
        assert_eq!(ev5, VadStreamEvent::SpeechChunk { prob: 0.1 });

        let ev6 = seg.push(0.1, &ramp_chunk(600, 100)).unwrap();
        match ev6 {
            VadStreamEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            } => {
                assert_eq!(start_sample, 0);
                assert_eq!(end_sample, 700);
                assert_eq!(audio, ramp_chunk(0, 700));
            }
            other => panic!("expected SpeechEnd, got {other:?}"),
        }
    }

    #[test]
    fn aborted_onset_flushes_to_pre_roll_without_duplicates_or_drops() {
        // 1000 Hz, 10 samples/chunk (10 ms/chunk), pre_roll = 30 ms (30 samples = 3 chunks).
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 3,
            pre_roll_ms: 30,
            hangover_silence_ms: 10,
            min_speech_ms: 10,
            max_speech_ms: None,
        };
        let mut seg = VadStreamSegmenter::new(1000, 10, opts).expect("segmenter");

        // Chunk 0: silence [0..10] -> pre_roll = [0..10]
        assert_eq!(
            seg.push(0.1, &ramp_chunk(0, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.1 }
        );
        // Chunk 1, 2: partial onset [10..20], [20..30] (2 of 3 frames)
        assert_eq!(
            seg.push(0.8, &ramp_chunk(10, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.8 }
        );
        assert_eq!(
            seg.push(0.8, &ramp_chunk(20, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.8 }
        );
        // Chunk 3: aborts onset [30..40] -> [10..30] flushes into pre_roll, then [30..40] pushes in.
        // pre_roll (cap 30) must now hold exact [10..40].
        assert_eq!(
            seg.push(0.2, &ramp_chunk(30, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.2 }
        );

        // Chunks 4, 5, 6: real 3-frame onset [40..70].
        assert_eq!(
            seg.push(0.9, &ramp_chunk(40, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.9 }
        );
        assert_eq!(
            seg.push(0.9, &ramp_chunk(50, 10)).unwrap(),
            VadStreamEvent::Silence { prob: 0.9 }
        );
        let start_ev = seg.push(0.9, &ramp_chunk(60, 10)).unwrap();
        match start_ev {
            VadStreamEvent::SpeechStart { prob, audio } => {
                assert_eq!(prob, 0.9);
                // Exact pre-roll [10..40] + onset [40..70] = [10..70], zero duplicates or drops.
                assert_eq!(audio, ramp_chunk(10, 60));
            }
            other => panic!("expected SpeechStart, got {other:?}"),
        }

        // Close with 1 chunk of silence [70..80].
        let end_ev = seg.push(0.1, &ramp_chunk(70, 10)).unwrap();
        match end_ev {
            VadStreamEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            } => {
                assert_eq!(start_sample, 10);
                assert_eq!(end_sample, 80);
                assert_eq!(audio, ramp_chunk(10, 70));
            }
            other => panic!("expected SpeechEnd, got {other:?}"),
        }
    }

    #[test]
    fn speech_cancel_emitted_when_utterance_closes_under_min_speech_ms() {
        // 1000 Hz, 50 samples/chunk (50 ms).
        // pre_roll = 100 ms, onset = 2 frames (100 ms), min_speech = 200 ms.
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 2,
            pre_roll_ms: 100,
            hangover_silence_ms: 100, // 2 chunks
            min_speech_ms: 200,
            max_speech_ms: None,
        };
        let mut seg = VadStreamSegmenter::new(1000, 50, opts).expect("segmenter");

        // 2 chunks of pre-roll silence [0..100].
        seg.push(0.1, &ramp_chunk(0, 50)).unwrap();
        seg.push(0.1, &ramp_chunk(50, 50)).unwrap();

        // 2 chunks of speech [100..200] -> SpeechStart (total audio 200 samples,
        // but speech duration excluding pre-roll is only 100 samples = 100 ms < 200 ms).
        seg.push(0.8, &ramp_chunk(100, 50)).unwrap();
        let ev = seg.push(0.8, &ramp_chunk(150, 50)).unwrap();
        assert!(matches!(ev, VadStreamEvent::SpeechStart { .. }));

        // 2 chunks of silence [200..300] -> closes with SpeechCancel (100 samples).
        let ev = seg.push(0.1, &ramp_chunk(200, 50)).unwrap();
        assert_eq!(ev, VadStreamEvent::SpeechChunk { prob: 0.1 });
        let ev = seg.push(0.1, &ramp_chunk(250, 50)).unwrap();
        assert_eq!(
            ev,
            VadStreamEvent::SpeechCancel {
                duration_samples: 100
            }
        );
        assert!(!seg.is_in_speech());
    }

    #[test]
    fn the_rest_of_a_split_utterance_is_kept_however_short() {
        // 1000 Hz, 100 samples/chunk. A 700 ms utterance splits at 600 ms and
        // leaves 100 ms, which is under min_speech_ms.
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 1,
            pre_roll_ms: 0,
            hangover_silence_ms: 200,
            min_speech_ms: 250,
            max_speech_ms: Some(600),
        };
        let speak = || {
            let mut seg = VadStreamSegmenter::new(1000, 100, opts).expect("segmenter");
            for i in 0..7 {
                seg.push(0.9, &ramp_chunk(i * 100, 100)).unwrap();
            }
            seg
        };

        // Closed by silence.
        let mut seg = speak();
        seg.push(0.1, &ramp_chunk(700, 100)).unwrap();
        assert_eq!(
            seg.push(0.1, &ramp_chunk(800, 100)).unwrap(),
            VadStreamEvent::SpeechEnd {
                audio: ramp_chunk(600, 300),
                start_sample: 600,
                end_sample: 900,
            }
        );

        // Closed by the end of the stream.
        assert_eq!(
            speak().flush(),
            Some(VadStreamEvent::SpeechEnd {
                audio: ramp_chunk(600, 100),
                start_sample: 600,
                end_sample: 700,
            })
        );
    }

    #[test]
    fn a_pause_that_ends_past_the_cap_stays_within_it() {
        // 1000 Hz, 100 samples/chunk. The fourth chunk completes the 200 ms
        // pause and crosses the 350 ms cap.
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.35),
            onset_frames: 1,
            pre_roll_ms: 100,
            hangover_silence_ms: 200,
            min_speech_ms: 100,
            max_speech_ms: Some(350),
        };
        let mut seg = VadStreamSegmenter::new(1000, 100, opts).unwrap();

        seg.push(0.9, &ramp_chunk(0, 100)).unwrap();
        seg.push(0.9, &ramp_chunk(100, 100)).unwrap();
        seg.push(0.1, &ramp_chunk(200, 100)).unwrap();
        let VadStreamEvent::SpeechEnd {
            audio,
            start_sample,
            end_sample,
        } = seg.push(0.1, &ramp_chunk(300, 100)).unwrap()
        else {
            panic!("the pause should end the segment");
        };
        assert_eq!((audio.len(), start_sample, end_sample), (350, 0, 350));
        assert!(!seg.is_in_speech());

        // The silence past the cap is the pre-roll of the next utterance.
        let VadStreamEvent::SpeechStart { audio, .. } =
            seg.push(0.9, &ramp_chunk(400, 100)).unwrap()
        else {
            panic!("speech should start again");
        };
        assert_eq!(audio, ramp_chunk(350, 150));
    }

    #[test]
    fn max_speech_ms_splits_with_sample_exact_continuity() {
        // 1000 Hz, 100 samples/chunk, pre_roll = 100 ms, max_speech_ms = 350 ms (non-multiple of chunk!).
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 1,
            pre_roll_ms: 100,
            hangover_silence_ms: 200,
            min_speech_ms: 100,
            max_speech_ms: Some(350),
        };
        let mut seg = VadStreamSegmenter::new(1000, 100, opts).expect("segmenter");

        // Chunk 0: silence [0..100] goes into pre_roll.
        assert!(matches!(
            seg.push(0.1, &ramp_chunk(0, 100)).unwrap(),
            VadStreamEvent::Silence { .. }
        ));

        // Feed 8 chunks of continuous speech [100..900].
        let mut segments = Vec::new();
        for i in 1..9 {
            let ev = seg.push(0.9, &ramp_chunk(i * 100, 100)).unwrap();
            if let VadStreamEvent::SpeechEnd {
                audio,
                start_sample,
                end_sample,
            } = ev
            {
                assert_eq!(audio.len(), end_sample - start_sample);
                segments.push((start_sample, end_sample, audio));
            }
        }
        // Flush final tail.
        if let Some(VadStreamEvent::SpeechEnd {
            audio,
            start_sample,
            end_sample,
        }) = seg.flush()
        {
            assert_eq!(audio.len(), end_sample - start_sample);
            segments.push((start_sample, end_sample, audio));
        }

        assert_eq!(segments.len(), 3, "expected 3 contiguous segments");
        // Verify exact sample continuity: [0..350), [350..700), [700..900).
        assert_eq!((segments[0].0, segments[0].1), (0, 350));
        assert_eq!((segments[1].0, segments[1].1), (350, 700));
        assert_eq!((segments[2].0, segments[2].1), (700, 900));

        let mut reassembled = Vec::new();
        for (_, _, audio) in &segments {
            reassembled.extend_from_slice(audio);
        }
        assert_eq!(
            reassembled,
            ramp_chunk(0, 900),
            "concatenated split segments must reproduce input with zero duplicate or lost samples"
        );
    }

    #[test]
    fn flush_is_idempotent_and_reset_clears_all_state() {
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 1,
            pre_roll_ms: 0,
            hangover_silence_ms: 200,
            min_speech_ms: 100,
            max_speech_ms: None,
        };
        let mut seg = VadStreamSegmenter::new(1000, 100, opts).expect("segmenter");

        // Flush on idle returns None.
        assert!(seg.flush().is_none());

        // Start speech and flush.
        seg.push(0.9, &ramp_chunk(0, 100)).unwrap();
        let flushed = seg.flush();
        assert!(matches!(
            flushed,
            Some(VadStreamEvent::SpeechEnd {
                start_sample: 0,
                end_sample: 100,
                ..
            })
        ));
        // Second flush is idempotent.
        assert!(seg.flush().is_none());
        assert!(seg.flush().is_none());

        // Reset zeroes total_samples so next segment starts at 0 again.
        seg.reset();
        assert_eq!(seg.total_samples(), 0);
        assert!(!seg.is_in_speech());
        seg.push(0.9, &ramp_chunk(0, 100)).unwrap();
        let flushed2 = seg.flush();
        assert!(matches!(
            flushed2,
            Some(VadStreamEvent::SpeechEnd {
                start_sample: 0,
                end_sample: 100,
                ..
            })
        ));
    }

    #[test]
    fn vad_stream_gate_end_to_end_and_cpu_latency() {
        let device = CpuDevice::new();
        let client = CpuClient::new(device.clone());
        let vad = synthetic_vad(VadConfig::silero_16k(), &device);
        let opts = VadStreamOptions::default();
        let mut stream = VadStreamGate::from_vad(vad, device, opts).expect("stream gate");

        let chunk = sine_chunk(0, VadConfig::silero_16k().chunk_samples);
        // Warm up 5 chunks.
        for _ in 0..5 {
            stream.process_chunk(&client, &chunk).expect("warmup");
        }
        stream.reset().expect("reset");

        let iters = 100usize;
        let t0 = Instant::now();
        for i in 0..iters {
            let c = sine_chunk(i, VadConfig::silero_16k().chunk_samples);
            stream.process_chunk(&client, &c).expect("process_chunk");
        }
        let elapsed = t0.elapsed();
        let ms_per_chunk = (elapsed.as_secs_f64() * 1000.0) / iters as f64;
        eprintln!(
            "SileroVad VadStreamGate CPU latency: {ms_per_chunk:.3} ms/chunk ({iters} chunks)"
        );
        // Idempotent flush at end.
        let _ = stream.flush();
        assert!(stream.flush().is_none());
        assert!(stream.active_audio().is_empty());
    }

    #[test]
    fn active_audio_tracks_buffered_speech_and_clears_when_idle() {
        let opts = VadStreamOptions {
            threshold: 0.5,
            neg_threshold: Some(0.3),
            onset_frames: 2,
            pre_roll_ms: 100,
            hangover_silence_ms: 200,
            min_speech_ms: 100,
            max_speech_ms: None,
        };
        let mut seg = VadStreamSegmenter::new(1000, 100, opts).expect("segmenter");
        assert!(seg.active_audio().is_empty());

        // Pre-roll silence [0..100] and partial onset [100..200]: still idle.
        seg.push(0.1, &ramp_chunk(0, 100)).unwrap();
        assert!(seg.active_audio().is_empty());
        seg.push(0.8, &ramp_chunk(100, 100)).unwrap();
        assert!(seg.active_audio().is_empty());

        // Onset confirmed at [200..300]: active_audio holds pre-roll + onset [0..300].
        let ev = seg.push(0.8, &ramp_chunk(200, 100)).unwrap();
        assert!(matches!(ev, VadStreamEvent::SpeechStart { .. }));
        assert_eq!(seg.active_audio(), ramp_chunk(0, 300));

        // First hangover silence chunk [300..400]: still in speech, buffered.
        seg.push(0.1, &ramp_chunk(300, 100)).unwrap();
        assert_eq!(seg.active_audio(), ramp_chunk(0, 400));

        // Second hangover silence chunk [400..500] closes segment -> active_audio empty.
        let end_ev = seg.push(0.1, &ramp_chunk(400, 100)).unwrap();
        assert!(matches!(end_ev, VadStreamEvent::SpeechEnd { .. }));
        assert!(seg.active_audio().is_empty());

        // Also check VadStreamGate forwarding.
        let device = CpuDevice::new();
        let vad = synthetic_vad(VadConfig::silero_16k(), &device);
        let gate = VadStreamGate::from_vad(vad, device, VadStreamOptions::default()).unwrap();
        assert_eq!(gate.active_audio(), gate.segmenter().active_audio());
        assert!(gate.active_audio().is_empty());
    }
}
