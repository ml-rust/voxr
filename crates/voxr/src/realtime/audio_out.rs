//! OS audio output sink abstraction, playback pump, and backend probe.
//!
//! [`AudioPlaybackPump`] owns a background thread that drains an
//! [`AudioRingConsumer`] in fixed `buffer_frames` chunks, pads underruns with
//! silence, writes interleaved `f32` PCM samples to an [`AudioOutSink`], and
//! advances an [`AudioHardwareClock`] by the exact number of frames written.
//! After `set_playing(false)` on the clock, queued samples stay in the ring.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::clock::AudioHardwareClock;
use super::ring::AudioRingConsumer;
use crate::error::{Error, Result};

/// Minimum accepted output sample rate in Hz.
pub const MIN_SAMPLE_RATE: u32 = 8_000;
/// Maximum accepted output sample rate in Hz.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Minimum accepted interleaved channel count.
pub const MIN_CHANNELS: u16 = 1;
/// Maximum accepted interleaved channel count.
pub const MAX_CHANNELS: u16 = 8;
/// Minimum accepted hardware buffer size in frames.
pub const MIN_BUFFER_FRAMES: usize = 64;
/// Maximum accepted hardware buffer size in frames.
pub const MAX_BUFFER_FRAMES: usize = 16_384;

/// Output stream configuration for an [`AudioOutSink`] and [`AudioPlaybackPump`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioOutConfig {
    /// Sample rate in Hz (`8_000..=384_000`).
    pub sample_rate: u32,
    /// Number of interleaved channels (`1..=8`).
    pub channels: u16,
    /// Frames per pump write chunk (`64..=16_384`).
    pub buffer_frames: usize,
}

impl Default for AudioOutConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 2,
            buffer_frames: 512,
        }
    }
}

impl AudioOutConfig {
    /// Validate sample rate, channel count, and buffer frame count bounds.
    ///
    /// Returns [`Error::InvalidArgument`] if any field is out of range or if
    /// `buffer_frames * channels` overflows `usize`.
    pub fn validate(&self) -> Result<()> {
        if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&self.sample_rate) {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: format!(
                    "sample rate {} must be within {MIN_SAMPLE_RATE}..={MAX_SAMPLE_RATE}",
                    self.sample_rate
                ),
            });
        }
        if !(MIN_CHANNELS..=MAX_CHANNELS).contains(&self.channels) {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: format!(
                    "channel count {} must be within {MIN_CHANNELS}..={MAX_CHANNELS}",
                    self.channels
                ),
            });
        }
        if !(MIN_BUFFER_FRAMES..=MAX_BUFFER_FRAMES).contains(&self.buffer_frames) {
            return Err(Error::InvalidArgument {
                arg: "buffer_frames",
                reason: format!(
                    "buffer frames {} must be within {MIN_BUFFER_FRAMES}..={MAX_BUFFER_FRAMES}",
                    self.buffer_frames
                ),
            });
        }
        let _ = self.buffer_samples()?;
        Ok(())
    }

    /// Number of interleaved `f32` samples in one `buffer_frames` chunk.
    pub fn buffer_samples(&self) -> Result<usize> {
        self.buffer_frames
            .checked_mul(usize::from(self.channels))
            .ok_or_else(|| Error::InvalidArgument {
                arg: "buffer_frames",
                reason: format!(
                    "buffer size {} * {} overflows usize",
                    self.buffer_frames, self.channels
                ),
            })
    }
}

/// Platform audio output backend kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioOutBackendKind {
    /// Linux ALSA, PulseAudio-ALSA, or PipeWire-ALSA via `libasound.so.2`.
    AlsaPipeWire,
    /// macOS CoreAudio.
    CoreAudio,
    /// Windows WASAPI.
    Wasapi,
    /// In-memory capture sink for headless tests and CI.
    Memory,
}

/// Availability report returned by [`probe_audio_out_backend`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioOutProbe {
    /// Selected native backend for the current target OS.
    pub backend: AudioOutBackendKind,
    /// `true` when the backend can open playback hardware right now.
    pub available: bool,
    /// Human-readable status or reason when unavailable.
    pub detail: String,
}

/// Probe the current target's native OS audio output backend without panicking.
pub fn probe_audio_out_backend() -> AudioOutProbe {
    #[cfg(target_os = "linux")]
    {
        super::alsa_sink::probe_alsa_backend()
    }
    #[cfg(target_os = "macos")]
    {
        AudioOutProbe {
            backend: AudioOutBackendKind::CoreAudio,
            available: false,
            detail: "CoreAudio output backend is not yet implemented".to_string(),
        }
    }
    #[cfg(target_os = "windows")]
    {
        AudioOutProbe {
            backend: AudioOutBackendKind::Wasapi,
            available: false,
            detail: "WASAPI output backend is not yet implemented".to_string(),
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        AudioOutProbe {
            backend: AudioOutBackendKind::Memory,
            available: true,
            detail: "no native OS audio backend on this target; use MemoryAudioSink".to_string(),
        }
    }
}

/// Destination sink receiving interleaved `f32` PCM samples from
/// [`AudioPlaybackPump`].
pub trait AudioOutSink {
    /// Write interleaved `f32` PCM samples and return the number of frames
    /// accepted by the sink.
    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize>;

    /// Frames written so far that the listener has not heard yet, with the
    /// delay of the sound server and the device. `None` when the sink does not
    /// know.
    fn delay_frames(&mut self) -> Option<usize> {
        None
    }

    /// Backend kind implemented by this sink.
    fn backend_kind(&self) -> AudioOutBackendKind;

    /// Hardware sample rate in Hz.
    fn sample_rate(&self) -> u32;

    /// Number of interleaved channels per frame.
    fn channels(&self) -> u16;
}

/// Cloneable read handle for samples recorded by a [`MemoryAudioSink`].
#[derive(Debug, Clone)]
pub struct MemoryAudioCapture {
    samples: Arc<Mutex<Vec<f32>>>,
    channels: u16,
}

impl MemoryAudioCapture {
    /// Return a copy of all captured interleaved `f32` samples.
    pub fn samples(&self) -> Vec<f32> {
        self.samples
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Number of complete frames currently captured.
    pub fn frames_captured(&self) -> usize {
        let ch = usize::from(self.channels);
        if ch == 0 {
            return 0;
        }
        self.samples
            .lock()
            .map(|guard| guard.len() / ch)
            .unwrap_or(0)
    }
}

/// Bounded in-memory [`AudioOutSink`] for headless verification and CI tests.
pub struct MemoryAudioSink {
    sample_rate: u32,
    channels: u16,
    max_samples: usize,
    samples: Arc<Mutex<Vec<f32>>>,
}

impl MemoryAudioSink {
    /// Create a bounded in-memory sink holding up to `max_frames` frames.
    pub fn new(config: AudioOutConfig, max_frames: usize) -> Result<Self> {
        config.validate()?;
        let max_samples = max_frames
            .checked_mul(usize::from(config.channels))
            .ok_or_else(|| Error::InvalidArgument {
                arg: "max_frames",
                reason: format!(
                    "capture capacity {max_frames} * {} overflows usize",
                    config.channels
                ),
            })?;
        Ok(Self {
            sample_rate: config.sample_rate,
            channels: config.channels,
            max_samples,
            samples: Arc::new(Mutex::new(Vec::new())),
        })
    }

    /// Return a cloneable handle for reading captured samples after moving this
    /// sink into [`AudioPlaybackPump`].
    pub fn capture(&self) -> MemoryAudioCapture {
        MemoryAudioCapture {
            samples: Arc::clone(&self.samples),
            channels: self.channels,
        }
    }
}

impl AudioOutSink for MemoryAudioSink {
    fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize> {
        let ch = usize::from(self.channels);
        if ch == 0 {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: "channel count must be greater than 0".to_string(),
            });
        }
        let complete_frames = samples.len() / ch;
        if complete_frames == 0 {
            return Ok(0);
        }
        let mut guard = self.samples.lock().map_err(|_| Error::DataError {
            reason: "memory audio sink capture buffer lock poisoned".to_string(),
        })?;
        let remaining_frames = self.max_samples.saturating_sub(guard.len()) / ch;
        let accepted_frames = complete_frames.min(remaining_frames);
        let accepted_samples = accepted_frames * ch;
        if accepted_samples > 0 {
            guard.extend_from_slice(&samples[..accepted_samples]);
        }
        Ok(accepted_frames)
    }

    fn backend_kind(&self) -> AudioOutBackendKind {
        AudioOutBackendKind::Memory
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> u16 {
        self.channels
    }
}

/// Background playback pump draining an [`AudioRingConsumer`] into an
/// [`AudioOutSink`] and advancing [`AudioHardwareClock`].
pub struct AudioPlaybackPump {
    stop: Arc<AtomicBool>,
    written_frames: Arc<AtomicU64>,
    underrun_frames: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<String>>>,
    thread: Option<JoinHandle<()>>,
}

impl AudioPlaybackPump {
    /// Start the playback thread draining `consumer` into `sink` and advancing
    /// `clock`.
    ///
    /// Returns [`Error::InvalidArgument`] if `config` is invalid or does not
    /// match `sink.sample_rate()` / `sink.channels()`.
    pub fn start(
        config: AudioOutConfig,
        mut consumer: AudioRingConsumer,
        clock: Arc<AudioHardwareClock>,
        mut sink: Box<dyn AudioOutSink + Send>,
    ) -> Result<Self> {
        config.validate()?;
        if sink.sample_rate() != config.sample_rate {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: format!(
                    "sink sample rate {} does not match config {}",
                    sink.sample_rate(),
                    config.sample_rate
                ),
            });
        }
        if sink.channels() != config.channels {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: format!(
                    "sink channel count {} does not match config {}",
                    sink.channels(),
                    config.channels
                ),
            });
        }

        let chunk_samples = config.buffer_samples()?;
        let channels = usize::from(config.channels);
        let stop = Arc::new(AtomicBool::new(false));
        let written_frames = Arc::new(AtomicU64::new(0));
        let underrun_frames = Arc::new(AtomicU64::new(0));
        let last_error = Arc::new(Mutex::new(None));

        let stop_flag = Arc::clone(&stop);
        let written_counter = Arc::clone(&written_frames);
        let underrun_counter = Arc::clone(&underrun_frames);
        let err_slot = Arc::clone(&last_error);

        let handle = thread::Builder::new()
            .name("voxr-audio-out".to_string())
            .spawn(move || {
                let mut chunk = vec![0.0f32; chunk_samples];
                // Samples of `chunk` the sink has taken.
                let mut taken = chunk.len();
                let mut last_read = 0usize;
                while !stop_flag.load(Ordering::Acquire) {
                    if clock.is_paused_by_caller() {
                        thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    if taken == chunk.len() {
                        let read = consumer.pop_slice(&mut chunk);
                        last_read = read;
                        if read == 0 && !clock.is_playing() {
                            thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                        if read < chunk.len() {
                            chunk[read..].fill(0.0);
                            if clock.is_playing() {
                                let missing_frames = (chunk.len() - read).div_ceil(channels) as u64;
                                underrun_counter.fetch_add(missing_frames, Ordering::Release);
                            }
                        }
                        taken = 0;
                    }

                    match sink.write_interleaved_f32(&chunk[taken..]) {
                        Ok(frames) => {
                            let frames_u64 = frames as u64;
                            if frames_u64 > 0 {
                                clock.advance(frames_u64);
                                written_counter.fetch_add(frames_u64, Ordering::Release);
                                taken = (taken + frames * channels).min(chunk.len());
                            } else {
                                thread::sleep(Duration::from_millis(1));
                            }
                        }
                        Err(err) => {
                            if let Ok(mut guard) = err_slot.lock() {
                                *guard = Some(err.to_string());
                            }
                            break;
                        }
                    }

                    if taken == chunk.len()
                        && last_read == 0
                        && sink.backend_kind() == AudioOutBackendKind::Memory
                    {
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            stop,
            written_frames,
            underrun_frames,
            last_error,
            thread: Some(handle),
        })
    }

    /// Signal the background thread to stop and join it cleanly.
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }

    /// Returns `true` while the playback thread has not been stopped or joined.
    pub fn is_running(&self) -> bool {
        self.thread
            .as_ref()
            .is_some_and(|handle| !handle.is_finished())
    }

    /// Total frames accepted by the sink since start.
    pub fn written_frames(&self) -> u64 {
        self.written_frames.load(Ordering::Acquire)
    }

    /// Total silence-padded frames written due to ring buffer underruns.
    pub fn underrun_frames(&self) -> u64 {
        self.underrun_frames.load(Ordering::Acquire)
    }

    /// Last sink error message if the pump exited early on error.
    pub fn last_error(&self) -> Option<String> {
        self.last_error.lock().ok().and_then(|guard| guard.clone())
    }
}

impl Drop for AudioPlaybackPump {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::audio_ring;
    use std::time::{Duration, Instant};

    #[test]
    fn config_validation_rejects_invalid_bounds() {
        let valid = AudioOutConfig::default();
        assert!(valid.validate().is_ok());

        for bad_rate in [0, 7_999, 384_001] {
            let cfg = AudioOutConfig {
                sample_rate: bad_rate,
                ..valid
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for rate {bad_rate}"
            );
        }

        for bad_ch in [0, 9, u16::MAX] {
            let cfg = AudioOutConfig {
                channels: bad_ch,
                ..valid
            };
            assert!(cfg.validate().is_err(), "expected error for ch {bad_ch}");
        }

        for bad_buf in [0, 63, 16_385] {
            let cfg = AudioOutConfig {
                buffer_frames: bad_buf,
                ..valid
            };
            assert!(
                cfg.validate().is_err(),
                "expected error for buffer_frames {bad_buf}"
            );
        }
    }

    #[test]
    fn probe_reports_without_panicking() {
        let probe = probe_audio_out_backend();
        assert!(!probe.detail.is_empty());
        #[cfg(target_os = "linux")]
        assert_eq!(probe.backend, AudioOutBackendKind::AlsaPipeWire);
    }

    #[test]
    fn playback_pump_drains_samples_pads_underruns_and_advances_clock() {
        let config = AudioOutConfig {
            sample_rate: 48_000,
            channels: 2,
            buffer_frames: 64,
        };
        let (mut tx, rx) = audio_ring(512).expect("create ring");
        let clock = Arc::new(AudioHardwareClock::new(config.sample_rate).expect("create clock"));
        clock.set_playing(true);

        // Push 100 stereo frames (200 samples): 1 full chunk of 64 frames plus
        // 36 frames of a second chunk (remaining 28 frames must be silence).
        let input_frames = 100usize;
        let input_samples: Vec<f32> = (0..input_frames * 2).map(|i| (i + 1) as f32).collect();
        assert_eq!(tx.push_slice(&input_samples), input_samples.len());

        let sink = MemoryAudioSink::new(config, 256).expect("create memory sink");
        let capture = sink.capture();

        let mut pump = AudioPlaybackPump::start(config, rx, Arc::clone(&clock), Box::new(sink))
            .expect("start pump");

        let deadline = Instant::now() + Duration::from_secs(2);
        while pump.written_frames() < 128 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        pump.stop();

        assert!(pump.last_error().is_none());
        let written = pump.written_frames();
        assert!(
            written >= 128,
            "expected >= 128 frames written, got {written}"
        );
        assert_eq!(clock.samples_played(), written);
        assert_eq!(capture.frames_captured() as u64, written);
        assert!(pump.underrun_frames() >= 28);

        let recorded = capture.samples();
        assert_eq!(&recorded[..input_samples.len()], &input_samples[..]);
        assert!(
            recorded[input_samples.len()..256].iter().all(|&s| s == 0.0),
            "underrun tail must be silence"
        );
    }

    /// Takes at most `limit` frames a call, like a device with a small buffer.
    struct SmallSink {
        inner: MemoryAudioSink,
        limit: usize,
    }

    impl AudioOutSink for SmallSink {
        fn write_interleaved_f32(&mut self, samples: &[f32]) -> Result<usize> {
            let take = samples.len().min(self.limit * usize::from(self.channels()));
            self.inner.write_interleaved_f32(&samples[..take])
        }

        fn backend_kind(&self) -> AudioOutBackendKind {
            self.inner.backend_kind()
        }

        fn sample_rate(&self) -> u32 {
            self.inner.sample_rate()
        }

        fn channels(&self) -> u16 {
            self.inner.channels()
        }
    }

    #[test]
    fn playback_pump_writes_the_rest_of_a_chunk_the_sink_took_in_part() {
        let config = AudioOutConfig {
            sample_rate: 48_000,
            channels: 2,
            buffer_frames: 64,
        };
        let input: Vec<f32> = (1..=256).map(|i| i as f32).collect();
        let (mut tx, rx) = audio_ring(input.len()).expect("create ring");
        assert_eq!(tx.push_slice(&input), input.len());
        let clock = Arc::new(AudioHardwareClock::new(config.sample_rate).expect("create clock"));
        let inner = MemoryAudioSink::new(config, 4096).expect("create memory sink");
        let capture = inner.capture();

        // A paused clock: the pump adds no silence after the last sample.
        let sink = SmallSink { inner, limit: 48 };
        let mut pump =
            AudioPlaybackPump::start(config, rx, clock, Box::new(sink)).expect("start pump");
        let deadline = Instant::now() + Duration::from_secs(2);
        while pump.written_frames() < 128 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        pump.stop();

        assert!(pump.last_error().is_none());
        assert_eq!(capture.samples(), input);
        assert_eq!(pump.written_frames(), 128);
    }

    fn full_ring_pump(clock: &Arc<AudioHardwareClock>) -> (AudioPlaybackPump, MemoryAudioCapture) {
        let config = AudioOutConfig {
            sample_rate: 48_000,
            channels: 2,
            buffer_frames: 64,
        };
        let (mut tx, rx) = audio_ring(512).expect("create ring");
        assert_eq!(tx.push_slice(&queued_samples()), 512);
        let sink = MemoryAudioSink::new(config, 512).expect("create memory sink");
        let capture = sink.capture();
        let pump = AudioPlaybackPump::start(config, rx, Arc::clone(clock), Box::new(sink))
            .expect("start pump");
        (pump, capture)
    }

    fn queued_samples() -> Vec<f32> {
        (0..512).map(|i| (i + 1) as f32).collect()
    }

    fn wait_for_frames(pump: &AudioPlaybackPump, frames: u64) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while pump.written_frames() < frames && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn playback_pump_holds_queued_audio_while_paused() {
        let clock = Arc::new(AudioHardwareClock::new(48_000).expect("create clock"));
        clock.set_playing(true);
        clock.set_playing(false);
        let (mut pump, capture) = full_ring_pump(&clock);
        thread::sleep(Duration::from_millis(20));
        assert_eq!(pump.written_frames(), 0, "played while paused");

        clock.set_playing(true);
        wait_for_frames(&pump, 256);
        pump.stop();
        assert_eq!(capture.samples()[..512], queued_samples());
        assert_eq!(clock.samples_played(), pump.written_frames());
    }

    #[test]
    fn playback_pump_plays_queued_audio_when_the_clock_was_never_started() {
        let clock = Arc::new(AudioHardwareClock::new(48_000).expect("create clock"));
        let (mut pump, capture) = full_ring_pump(&clock);
        wait_for_frames(&pump, 256);
        pump.stop();
        assert_eq!(capture.samples()[..512], queued_samples());
        assert_eq!(clock.samples_played(), 0);
    }

    #[test]
    fn playback_pump_does_not_spam_silence_or_count_underruns_when_paused() {
        let config = AudioOutConfig {
            sample_rate: 48_000,
            channels: 2,
            buffer_frames: 64,
        };
        let (_tx, rx) = audio_ring(512).expect("create ring");
        let clock = Arc::new(AudioHardwareClock::new(config.sample_rate).expect("create clock"));
        let sink = MemoryAudioSink::new(config, 256).expect("create memory sink");
        let capture = sink.capture();

        let mut pump = AudioPlaybackPump::start(config, rx, Arc::clone(&clock), Box::new(sink))
            .expect("start pump");
        thread::sleep(Duration::from_millis(20));
        pump.stop();

        assert!(pump.last_error().is_none());
        assert_eq!(pump.written_frames(), 0);
        assert_eq!(pump.underrun_frames(), 0);
        assert_eq!(clock.samples_played(), 0);
        assert_eq!(capture.frames_captured(), 0);
    }
}
