//! Streaming raised-cosine overlap-add crossfade between consecutive PCM chunks.

use std::f32::consts::PI;

use crate::error::Result;

/// Default overlap duration in milliseconds for chunk boundaries.
pub(crate) const DEFAULT_CROSSFADE_MS: f32 = 8.0;

/// Incremental overlap-add writer that holds back the trailing `fade_len`
/// samples of each chunk and crossfades them with the head of the next chunk
/// using a raised-cosine (half-Hann) ramp.
pub(crate) struct CrossfadeWriter {
    fade_len: usize,
    tail: Vec<f32>,
    scratch: Vec<f32>,
    seen_samples: bool,
}

impl CrossfadeWriter {
    /// Creates a writer with an overlap window of `fade_ms` milliseconds at
    /// `sample_rate` Hz.
    pub(crate) fn new(sample_rate: u32, fade_ms: f32) -> Self {
        let fade_len = (sample_rate as f32 * fade_ms * 0.001).round().max(0.0) as usize;
        Self {
            fade_len,
            tail: Vec::with_capacity(fade_len),
            scratch: Vec::with_capacity(fade_len),
            seen_samples: false,
        }
    }

    /// Returns `true` when no non-empty chunk has been pushed yet.
    pub(crate) fn is_empty(&self) -> bool {
        !self.seen_samples
    }

    /// Appends one rendered chunk, emitting all samples that can no longer
    /// participate in a future crossfade directly to `sink`.
    pub(crate) fn push(
        &mut self,
        chunk: &[f32],
        sink: &mut dyn FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        self.seen_samples = true;

        if self.fade_len == 0 {
            return sink(chunk);
        }

        if self.tail.is_empty() {
            if chunk.len() <= self.fade_len {
                self.tail.extend_from_slice(chunk);
                return Ok(());
            }
            let emit_end = chunk.len() - self.fade_len;
            sink(&chunk[..emit_end])?;
            self.tail.extend_from_slice(&chunk[emit_end..]);
            return Ok(());
        }

        let n = self.tail.len().min(chunk.len());
        let denom = n as f32;
        self.scratch.clear();
        self.scratch.reserve(n);
        for k in 0..n {
            let w = 0.5 * (1.0 - (PI * k as f32 / denom).cos());
            self.scratch.push(self.tail[k] * (1.0 - w) + chunk[k] * w);
        }

        // Fast path: full-sized tail and chunk large enough to hold the next tail.
        if self.tail.len() == self.fade_len && chunk.len() >= self.fade_len + n {
            sink(&self.scratch)?;
            let body_end = chunk.len() - self.fade_len;
            if body_end > n {
                sink(&chunk[n..body_end])?;
            }
            self.tail.clear();
            self.tail.extend_from_slice(&chunk[body_end..]);
            return Ok(());
        }

        // General path: handles chunks or leading tails shorter than `fade_len`.
        if self.tail.len() > n {
            self.scratch.extend_from_slice(&self.tail[n..]);
        }
        if chunk.len() > n {
            self.scratch.extend_from_slice(&chunk[n..]);
        }
        if self.scratch.len() <= self.fade_len {
            std::mem::swap(&mut self.tail, &mut self.scratch);
            return Ok(());
        }
        let emit_end = self.scratch.len() - self.fade_len;
        sink(&self.scratch[..emit_end])?;
        self.tail.clear();
        self.tail.extend_from_slice(&self.scratch[emit_end..]);
        Ok(())
    }

    /// Flushes any buffered tail samples at the end of the stream.
    pub(crate) fn finish(self, sink: &mut dyn FnMut(&[f32]) -> Result<()>) -> Result<()> {
        if self.tail.is_empty() {
            return Ok(());
        }
        sink(&self.tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    fn collect(chunks: &[&[f32]], sample_rate: u32, fade_ms: f32) -> Vec<f32> {
        let mut out = Vec::new();
        let mut writer = CrossfadeWriter::new(sample_rate, fade_ms);
        for chunk in chunks {
            writer
                .push(chunk, &mut |slice| {
                    out.extend_from_slice(slice);
                    Ok(())
                })
                .unwrap_or_else(|e| panic!("push: {e}"));
        }
        writer
            .finish(&mut |slice| {
                out.extend_from_slice(slice);
                Ok(())
            })
            .unwrap_or_else(|e| panic!("finish: {e}"));
        out
    }

    #[test]
    fn step_boundary_crossfades_without_spike() {
        let fade_ms = 8.0;
        let sample_rate = 24_000;
        let fade_len = ((sample_rate as f32 * fade_ms * 0.001).round()) as usize;
        let c0 = vec![0.8_f32; 1000];
        let c1 = vec![-0.8_f32; 1000];

        let out = collect(&[&c0, &c1], sample_rate, fade_ms);
        assert_eq!(out.len(), c0.len() + c1.len() - fade_len);

        let max_step = out
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0_f32, f32::max);
        let bound = 1.6 * PI / (2.0 * fade_len as f32) + 1e-4;
        assert!(
            max_step <= bound,
            "max sample delta {max_step} exceeded smooth bound {bound}"
        );
    }

    #[test]
    fn length_invariant_matches_overlap_add() {
        let fade_ms = 8.0;
        let sample_rate = 24_000;
        let fade_len = ((sample_rate as f32 * fade_ms * 0.001).round()) as usize;
        let c0 = vec![0.1_f32; 600];
        let c1 = vec![0.2_f32; 450];
        let c2 = vec![0.3_f32; 500];

        let out = collect(&[&c0, &c1, &c2], sample_rate, fade_ms);
        assert_eq!(out.len(), c0.len() + c1.len() + c2.len() - 2 * fade_len);
    }

    #[test]
    fn constant_signal_preserves_unity_energy() {
        let c0 = vec![1.0_f32; 600];
        let c1 = vec![1.0_f32; 600];
        let out = collect(&[&c0, &c1], 24_000, DEFAULT_CROSSFADE_MS);
        for (i, &sample) in out.iter().enumerate() {
            assert!(
                (sample - 1.0).abs() < 1e-6,
                "sample {i} drifted to {sample}"
            );
        }
    }

    #[test]
    fn single_chunk_passes_through_verbatim() {
        let c0: Vec<f32> = (0..500).map(|i| i as f32 * 0.001).collect();
        let out = collect(&[&c0], 24_000, DEFAULT_CROSSFADE_MS);
        assert_eq!(out, c0);
    }

    #[test]
    fn short_chunks_clamp_safely_without_dropping_audio() {
        let c0 = vec![0.5_f32; 30];
        let c1 = vec![-0.5_f32; 40];
        let c2 = vec![0.25_f32; 500];
        let out = collect(&[&c0, &c1, &c2], 24_000, DEFAULT_CROSSFADE_MS);
        assert_eq!(out.len(), c2.len());
    }

    #[test]
    fn sink_error_propagates_and_stops_emission() {
        let mut writer = CrossfadeWriter::new(24_000, DEFAULT_CROSSFADE_MS);
        let c0 = vec![0.5_f32; 600];
        let mut calls = 0usize;
        let err = writer
            .push(&c0, &mut |_slice| {
                calls += 1;
                Err(Error::DataError {
                    reason: "sink closed".into(),
                })
            })
            .err();
        assert!(err.is_some());
        assert_eq!(calls, 1);
    }
}
