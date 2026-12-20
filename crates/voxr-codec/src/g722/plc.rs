//! ITU-T G.722 Appendix III packet-loss concealment for 16 kHz wideband audio.
//!
//! Operates in the 16 kHz output domain on 10 ms (160-sample) intrinsic frames
//! with zero extra algorithmic delay.

/// Pitch history buffer length (48.75 ms at 16 kHz).
const HISTORY_LEN: usize = 780;
/// Minimum pitch lag in samples (5 ms / 200 Hz at 16 kHz).
const PITCH_MIN: usize = 80;
/// Maximum pitch lag in samples (15 ms / 66.7 Hz at 16 kHz).
const PITCH_MAX: usize = 240;
/// Correlation template window length (20 ms at 16 kHz).
const CORR_WIN: usize = 320;
/// Initial erased samples repeated without attenuation (10 ms at 16 kHz).
const HOLD_SAMPLES: usize = 160;
/// Total erased samples before attenuation reaches silence (60 ms at 16 kHz).
const FADE_END_SAMPLES: usize = 960;
/// Attenuation ramp span in samples (50 ms = 20% per 10 ms).
const FADE_LEN: usize = FADE_END_SAMPLES - HOLD_SAMPLES;
/// Minimum recovery crossfade length in samples (4 ms at 16 kHz).
const RECOVERY_MIN: usize = 64;
/// Maximum stored pitch buffer capacity (up to 3 pitch periods).
const PITCH_BUF_LEN: usize = 3 * PITCH_MAX;

/// Stateful ITU-T G.722 Appendix III packet-loss concealment engine.
pub(super) struct G722Plc {
    /// Rolling history of the most recent decoded 16 kHz samples.
    history: [i16; HISTORY_LEN],
    /// Phase-continuous pitch waveform buffer used during erasure.
    pitch_buf: [i16; PITCH_BUF_LEN],
    /// Active length of `pitch_buf` in samples.
    pitch_buf_len: usize,
    /// Estimated fundamental pitch period in samples.
    pitch_len: usize,
    /// Current read cursor inside `pitch_buf`.
    pitch_pos: usize,
    /// Total consecutive erased samples emitted in the current loss burst.
    erased_samples: usize,
}

impl G722Plc {
    pub(super) const fn new() -> Self {
        Self {
            history: [0; HISTORY_LEN],
            pitch_buf: [0; PITCH_BUF_LEN],
            pitch_buf_len: PITCH_MIN,
            pitch_len: PITCH_MIN,
            pitch_pos: 0,
            erased_samples: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.history.fill(0);
        self.pitch_buf.fill(0);
        self.pitch_buf_len = PITCH_MIN;
        self.pitch_len = PITCH_MIN;
        self.pitch_pos = 0;
        self.erased_samples = 0;
    }

    /// Pass a decoded good frame through with zero extra delay, applying a
    /// smooth OLA recovery crossfade when exiting a loss burst.
    pub(super) fn process_good_frame(&mut self, decoded: &[i16], out: &mut [i16]) {
        let n = decoded.len();
        debug_assert_eq!(out.len(), n);

        out.copy_from_slice(decoded);

        if self.erased_samples > 0 {
            let fade_len = (self.pitch_len / 4).max(RECOVERY_MIN).min(n);
            for (i, sample) in out[..fade_len].iter_mut().enumerate() {
                let synth = self.next_concealed_sample();
                let w = (i + 1) as f32 / (fade_len + 1) as f32;
                let blended = synth as f32 * (1.0 - w) + *sample as f32 * w;
                *sample = clamp_to_i16(blended);
            }
            self.erased_samples = 0;
            self.pitch_pos = 0;
        }

        self.push_history(decoded);
    }

    /// Synthesize `out.len()` concealed 16 kHz samples for a lost packet.
    pub(super) fn conceal(&mut self, out: &mut [i16]) {
        if self.erased_samples == 0 {
            self.pitch_len = self.estimate_pitch();
            self.build_pitch_buffer(self.pitch_len, 1);
            self.pitch_pos = 0;
        }

        for sample in out.iter_mut() {
            if self.erased_samples == HOLD_SAMPLES {
                self.build_pitch_buffer(self.pitch_len, 3);
            }
            *sample = self.next_concealed_sample();
        }
    }

    #[inline]
    fn next_concealed_sample(&mut self) -> i16 {
        let erased = self.erased_samples;
        self.erased_samples = erased.saturating_add(1);

        if erased >= FADE_END_SAMPLES || self.pitch_buf_len == 0 {
            return 0;
        }

        let raw = self.pitch_buf[self.pitch_pos] as f32;
        self.pitch_pos += 1;
        if self.pitch_pos >= self.pitch_buf_len {
            self.pitch_pos = 0;
        }

        let gain = if erased < HOLD_SAMPLES {
            1.0
        } else {
            let progress = (erased - HOLD_SAMPLES) as f32 / FADE_LEN as f32;
            (1.0 - progress).clamp(0.0, 1.0)
        };
        clamp_to_i16(raw * gain)
    }

    fn push_history(&mut self, samples: &[i16]) {
        let n = samples.len();
        if n >= HISTORY_LEN {
            self.history.copy_from_slice(&samples[n - HISTORY_LEN..n]);
        } else {
            let keep = HISTORY_LEN - n;
            self.history.copy_within(n..HISTORY_LEN, 0);
            self.history[keep..HISTORY_LEN].copy_from_slice(samples);
        }
    }

    /// Estimate pitch lag using 2:1 decimated coarse normalized
    /// cross-correlation followed by a full-rate fine search around the peak.
    fn estimate_pitch(&self) -> usize {
        let ref_start = HISTORY_LEN - CORR_WIN;

        let mut best_coarse = PITCH_MIN;
        let mut best_score = -1.0_f32;

        let mut lag = PITCH_MIN;
        while lag <= PITCH_MAX {
            let score = self.normalized_corr_score(ref_start, lag, 2);
            if score > best_score {
                best_score = score;
                best_coarse = lag;
            }
            lag += 2;
        }

        if best_score <= 0.0 {
            return HOLD_SAMPLES;
        }

        let fine_lo = best_coarse.saturating_sub(2).max(PITCH_MIN);
        let fine_hi = (best_coarse + 2).min(PITCH_MAX);
        let mut best_lag = best_coarse;
        best_score = -1.0_f32;

        for candidate in fine_lo..=fine_hi {
            let score = self.normalized_corr_score(ref_start, candidate, 1);
            if score > best_score {
                best_score = score;
                best_lag = candidate;
            }
        }

        best_lag
    }

    /// Compute sign-aware `corr^2 / energy_y` avoiding `sqrt` for `no_std`.
    fn normalized_corr_score(&self, ref_start: usize, lag: usize, step: usize) -> f32 {
        let mut corr = 0.0_f32;
        let mut energy_y = 0.0_f32;
        let mut i = 0usize;
        while i < CORR_WIN {
            let x = self.history[ref_start + i] as f32;
            let y = self.history[ref_start + i - lag] as f32;
            corr += x * y;
            energy_y += y * y;
            i += step;
        }
        if corr > 0.0 && energy_y > 1.0 {
            (corr * corr) / energy_y
        } else {
            0.0
        }
    }

    /// Extract `periods` pitch cycles from the end of `history` and apply a
    /// quarter-wavelength triangular OLA across the loop wrap boundary.
    fn build_pitch_buffer(&mut self, pitch: usize, periods: usize) {
        let pitch = pitch.clamp(PITCH_MIN, PITCH_MAX);
        let periods = periods.clamp(1, 3);
        let total = (pitch * periods).min(PITCH_BUF_LEN);
        let start = HISTORY_LEN - total;
        self.pitch_buf[..total].copy_from_slice(&self.history[start..HISTORY_LEN]);

        let ola = (pitch / 4).max(1).min(total / 2);
        let prev_start = HISTORY_LEN.saturating_sub(total + ola);
        let avail = HISTORY_LEN - total - prev_start;
        let blend_len = ola.min(avail);
        for i in 0..blend_len {
            let w = (i + 1) as f32 / (blend_len + 1) as f32;
            let dst_idx = total - blend_len + i;
            let a = self.pitch_buf[dst_idx] as f32;
            let b = self.history[prev_start + i] as f32;
            self.pitch_buf[dst_idx] = clamp_to_i16(a * (1.0 - w) + b * w);
        }

        self.pitch_buf_len = total;
        if self.pitch_pos >= total {
            self.pitch_pos %= total;
        }
    }
}

#[inline]
fn clamp_to_i16(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    let clamped = v.clamp(-32_768.0, 32_767.0);
    let rounded = if clamped >= 0.0 {
        clamped + 0.5
    } else {
        clamped - 0.5
    };
    rounded as i16
}
