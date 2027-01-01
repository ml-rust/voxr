//! Atomic audio hardware playback clock for A/V synchronization.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};

use crate::error::{Error, Result};

/// Unity playback rate in Q16.16 fixed-point format (`1.0 == 65_536`).
pub const Q16_ONE: u32 = 65_536;

/// Lock-free playback clock driven by hardware audio frames consumed.
pub struct AudioHardwareClock {
    seek_seq: AtomicU64,
    samples_played: AtomicU64,
    sample_rate: u32,
    playing: AtomicBool,
    /// Whether [`set_playing`](Self::set_playing) was ever called.
    controlled: AtomicBool,
    rate_q16: AtomicU32,
    base_pts_us: AtomicI64,
}

impl AudioHardwareClock {
    /// Create a new paused clock starting at 0 µs for `sample_rate` Hz.
    ///
    /// Returns [`Error::InvalidArgument`] when `sample_rate` is 0.
    pub fn new(sample_rate: u32) -> Result<Self> {
        if sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample rate must be greater than 0".to_string(),
            });
        }
        Ok(Self {
            seek_seq: AtomicU64::new(0),
            samples_played: AtomicU64::new(0),
            sample_rate,
            playing: AtomicBool::new(false),
            controlled: AtomicBool::new(false),
            rate_q16: AtomicU32::new(Q16_ONE),
            base_pts_us: AtomicI64::new(0),
        })
    }

    /// Configured hardware sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Advance the clock by `frames` hardware frames when playing.
    ///
    /// Calls while paused are ignored so a running hardware callback does not
    /// move media time forward during pause.
    pub fn advance(&self, frames: u64) {
        if self.playing.load(Ordering::Acquire) {
            self.samples_played.fetch_add(frames, Ordering::Release);
        }
    }

    /// Total frames accumulated since the last [`seek`](Self::seek).
    pub fn samples_played(&self) -> u64 {
        self.samples_played.load(Ordering::Acquire)
    }

    /// Set whether the clock advances on [`advance`](Self::advance).
    pub fn set_playing(&self, playing: bool) {
        self.playing.store(playing, Ordering::Release);
        self.controlled.store(true, Ordering::Release);
    }

    /// Whether a caller paused the clock. A new clock does not advance either,
    /// but nobody has paused it.
    #[cfg(feature = "audio-out")]
    pub(crate) fn is_paused_by_caller(&self) -> bool {
        self.controlled.load(Ordering::Acquire) && !self.is_playing()
    }

    /// Returns `true` when the clock is currently playing.
    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }

    /// Set the playback speed in Q16.16 fixed-point (`65_536 == 1.0x`).
    pub fn set_rate_q16(&self, rate_q16: u32) {
        self.rate_q16.store(rate_q16, Ordering::Release);
    }

    /// Current playback speed in Q16.16 fixed-point.
    pub fn rate_q16(&self) -> u32 {
        self.rate_q16.load(Ordering::Acquire)
    }

    /// Reset the playback anchor to `pts_us` microseconds and zero played frames.
    pub fn seek(&self, pts_us: i64) {
        // Seqlock write: odd sequence marks an in-progress seek so readers
        // never mix a new base_pts_us with pre-seek samples_played.
        self.seek_seq.fetch_add(1, Ordering::AcqRel);
        self.base_pts_us.store(pts_us, Ordering::Release);
        self.samples_played.store(0, Ordering::Release);
        self.seek_seq.fetch_add(1, Ordering::Release);
    }

    /// Compute the current presentation timestamp in microseconds using
    /// overflow-safe `u128` arithmetic.
    pub fn current_pts_us(&self) -> i64 {
        let (base, samples) = loop {
            let seq1 = self.seek_seq.load(Ordering::Acquire);
            if seq1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let base = self.base_pts_us.load(Ordering::Acquire);
            let samples = self.samples_played.load(Ordering::Acquire);
            let seq2 = self.seek_seq.load(Ordering::Acquire);
            if seq1 == seq2 {
                break (base, samples);
            }
            std::hint::spin_loop();
        };
        let rate = self.rate_q16.load(Ordering::Acquire);
        let num = u128::from(samples) * 1_000_000u128 * u128::from(rate);
        let den = u128::from(self.sample_rate) * u128::from(Q16_ONE);
        let elapsed_us = i64::try_from(num / den).unwrap_or(i64::MAX);
        base.saturating_add(elapsed_us)
    }

    /// Signed drift between `video_pts_us` and the audio clock in microseconds.
    ///
    /// Positive values mean video is ahead of audio; negative values mean
    /// video is behind audio.
    pub fn av_drift_us(&self, video_pts_us: i64) -> i64 {
        video_pts_us.saturating_sub(self.current_pts_us())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_sample_rate() {
        assert!(AudioHardwareClock::new(0).is_err());
    }

    #[test]
    fn advances_scales_seeks_and_measures_drift() {
        let clock = AudioHardwareClock::new(48_000).expect("create clock");
        assert!(!clock.is_playing());
        assert_eq!(clock.rate_q16(), Q16_ONE);
        assert_eq!(clock.current_pts_us(), 0);

        // Ignored while paused.
        clock.advance(48_000);
        assert_eq!(clock.current_pts_us(), 0);

        clock.set_playing(true);
        assert!(clock.is_playing());
        clock.advance(48_000);
        assert_eq!(clock.current_pts_us(), 1_000_000);
        assert_eq!(clock.av_drift_us(1_050_000), 50_000);
        assert_eq!(clock.av_drift_us(950_000), -50_000);

        // 2.0x rate doubles elapsed time for the same sample count.
        clock.set_rate_q16(Q16_ONE * 2);
        assert_eq!(clock.current_pts_us(), 2_000_000);

        // Seek resets anchor and frame count.
        clock.seek(5_000_000);
        assert_eq!(clock.samples_played(), 0);
        assert_eq!(clock.current_pts_us(), 5_000_000);
    }

    #[test]
    fn overflow_safe_for_large_sample_counts() {
        let clock = AudioHardwareClock::new(48_000).expect("create clock");
        clock.set_playing(true);
        // Very large sample count (~36 days * 1_000_000).
        clock.advance(10_000_000_000_000);
        let pts = clock.current_pts_us();
        assert!(pts > 0);
    }
}
