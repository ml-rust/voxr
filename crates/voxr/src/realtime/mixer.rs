//! Zero-allocation real-time multi-stream audio mixer.

use crate::error::{Error, Result};

use super::ring::AudioRingConsumer;

/// Opaque identifier for a stream registered in an [`AudioMixer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamId(u64);

impl StreamId {
    /// Raw numeric identifier value.
    pub fn raw(self) -> u64 {
        self.0
    }
}

struct MixerStream {
    id: StreamId,
    consumer: AudioRingConsumer,
    gain: f32,
    muted: bool,
}

/// Pre-allocated, zero-allocation mixer combining registered SPSC streams.
pub struct AudioMixer {
    channels: u16,
    max_streams: usize,
    next_id: u64,
    scratch: Vec<f32>,
    streams: Vec<MixerStream>,
}

fn sanitize_gain(gain: f32) -> f32 {
    if gain.is_finite() { gain } else { 0.0 }
}

fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

impl AudioMixer {
    /// Create a mixer with pre-allocated scratch storage for `max_frames` frames
    /// of `channels` interleaved channels, and capacity for up to `max_streams`
    /// simultaneous streams.
    pub fn new(channels: u16, max_frames: usize, max_streams: usize) -> Result<Self> {
        if channels == 0 {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: "channel count must be greater than 0".to_string(),
            });
        }
        if max_frames == 0 {
            return Err(Error::InvalidArgument {
                arg: "max_frames",
                reason: "max_frames must be greater than 0".to_string(),
            });
        }
        let scratch_len = max_frames
            .checked_mul(usize::from(channels))
            .ok_or_else(|| Error::InvalidArgument {
                arg: "max_frames",
                reason: "scratch buffer size overflows usize".to_string(),
            })?;
        Ok(Self {
            channels,
            max_streams,
            next_id: 1,
            scratch: vec![0.0; scratch_len],
            streams: Vec::with_capacity(max_streams),
        })
    }

    /// Configured interleaved channel count.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Number of currently registered streams.
    pub fn stream_count(&self) -> usize {
        self.streams.len()
    }

    /// Register a new stream consumer with linear `gain` (non-finite gains are
    /// sanitized to `0.0`).
    ///
    /// Returns [`Error::InvalidArgument`] when `max_streams` has been reached.
    pub fn add_stream(&mut self, consumer: AudioRingConsumer, gain: f32) -> Result<StreamId> {
        if self.streams.len() >= self.max_streams {
            return Err(Error::InvalidArgument {
                arg: "stream",
                reason: format!("mixer stream limit ({}) reached", self.max_streams),
            });
        }
        let id = StreamId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.streams.push(MixerStream {
            id,
            consumer,
            gain: sanitize_gain(gain),
            muted: false,
        });
        Ok(id)
    }

    /// Remove the stream identified by `id`. Returns `true` if it was present.
    pub fn remove_stream(&mut self, id: StreamId) -> bool {
        if let Some(pos) = self.streams.iter().position(|s| s.id == id) {
            self.streams.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Update linear `gain` for `id` (non-finite gains are sanitized to `0.0`).
    /// Returns `true` if the stream was found.
    pub fn set_gain(&mut self, id: StreamId, gain: f32) -> bool {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.gain = sanitize_gain(gain);
            true
        } else {
            false
        }
    }

    /// Mute or unmute `id`. Returns `true` if the stream was found.
    pub fn set_mute(&mut self, id: StreamId, muted: bool) -> bool {
        if let Some(s) = self.streams.iter_mut().find(|s| s.id == id) {
            s.muted = muted;
            true
        } else {
            false
        }
    }

    /// Mix all active streams into `out` without allocating.
    ///
    /// Samples containing `NaN` or `±Inf` are sanitized to `0.0`, and each
    /// mixed output sample is clamped to `[-1.0, 1.0]`. Returns `out.len()`.
    pub fn mix_into(&mut self, out: &mut [f32]) -> usize {
        out.fill(0.0);
        let chunk_cap = self.scratch.len();
        if chunk_cap == 0 || out.is_empty() {
            return out.len();
        }
        for out_chunk in out.chunks_mut(chunk_cap) {
            let n = out_chunk.len();
            for stream in &mut self.streams {
                let read = stream.consumer.pop_slice(&mut self.scratch[..n]);
                if stream.muted || stream.gain == 0.0 || read == 0 {
                    continue;
                }
                let gain = stream.gain;
                for (dst, &raw) in out_chunk[..read].iter_mut().zip(&self.scratch[..read]) {
                    *dst += sanitize_sample(raw) * gain;
                }
            }
            for dst in out_chunk.iter_mut() {
                *dst = sanitize_sample(*dst).clamp(-1.0, 1.0);
            }
        }
        out.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::realtime::audio_ring;

    #[test]
    fn mixes_gains_mutes_sanitizes_and_clamps() {
        let (mut tx1, rx1) = audio_ring(16).expect("ring1");
        let (mut tx2, rx2) = audio_ring(16).expect("ring2");

        let mut mixer = AudioMixer::new(2, 4, 2).expect("mixer");
        let id1 = mixer.add_stream(rx1, 0.5).expect("add1");
        let id2 = mixer.add_stream(rx2, 1.0).expect("add2");
        assert_eq!(mixer.stream_count(), 2);

        // Stream limit enforced.
        let (_, rx3) = audio_ring(4).expect("ring3");
        assert!(mixer.add_stream(rx3, 1.0).is_err());

        tx1.push_slice(&[1.0, f32::NAN, 0.4, f32::INFINITY]);
        tx2.push_slice(&[0.8, 0.25, -2.0, 0.5]);

        let mut out = [0.0f32; 4];
        assert_eq!(mixer.mix_into(&mut out), 4);
        // 0.5*1.0 + 1.0*0.8 = 1.3 -> clamped to 1.0
        assert_eq!(out[0], 1.0);
        // 0.5*0.0(sanitized NaN) + 1.0*0.25 = 0.25
        assert_eq!(out[1], 0.25);
        // 0.5*0.4 + 1.0*(-2.0) = -1.8 -> clamped to -1.0
        assert_eq!(out[2], -1.0);
        // 0.5*0.0(sanitized Inf) + 1.0*0.5 = 0.5
        assert_eq!(out[3], 0.5);

        // Mute stream 1, adjust gain on stream 2.
        assert!(mixer.set_mute(id1, true));
        assert!(mixer.set_gain(id2, 0.5));
        tx1.push_slice(&[1.0, 1.0]);
        tx2.push_slice(&[0.6, -0.4]);
        let mut out2 = [0.0f32; 2];
        mixer.mix_into(&mut out2);
        assert!((out2[0] - 0.3).abs() < 1e-6);
        assert!((out2[1] + 0.2).abs() < 1e-6);

        assert!(mixer.remove_stream(id1));
        assert!(!mixer.remove_stream(id1));
        assert_eq!(mixer.stream_count(), 1);
    }

    #[test]
    fn handles_output_larger_than_scratch() {
        let (mut tx, rx) = audio_ring(32).expect("ring");
        let mut mixer = AudioMixer::new(1, 3, 1).expect("mixer");
        mixer.add_stream(rx, 1.0).expect("add");
        tx.push_slice(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]);
        let mut out = [0.0f32; 7];
        assert_eq!(mixer.mix_into(&mut out), 7);
        assert_eq!(out, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]);
    }
}
