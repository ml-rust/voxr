//! 3GPP TS 26.090 / TS 26.091 / TS 26.092 AMR-NB decoder covering all 8 speech
//! modes (`MR475`..`MR122`), Mode 8 SID/CNG, Mode 15 `NO_DATA`, and bad-frame
//! concealment.

use crate::amr_nb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_nb::lsp::{
    decode_lsf_3, decode_lsf_5, decode_lsf_sid, exp2_f32, interpolate_lsp, log2_f32, lsf_to_lsp,
    lsp_to_az, lsp_to_lsf, sqrt_f32,
};
use crate::amr_nb::tables::{
    B60, BASE_FIVE_TABLE, CN_LSP_INIT, DTX_LOG_EN_ADJUST, ENERGY_MEAN, ENERGY_PRED_FAC,
    FIXED_GAIN_ATTEN, FRAME_SIZE, GAINS_HIGH, GAINS_LOW, GAINS_MR475, GRAY_DECODE, HIGHPASS_POLES,
    HIGHPASS_ZEROS, IR_FILTER_MEDIUM, IR_FILTER_STRONG, IR_FILTER_STRONG_MR795, LP_ORDER,
    NUM_SUBFRAMES, PITCH_GAIN_ATTEN, PITCH_LAG_MAX, PITCH_LAG_MIN, QUA_GAIN_CODE, QUA_GAIN_PIT,
    SUBFRAME_SIZE, TRACK_POSITION,
};

/// Offset in `exc_buf` where the current frame's first sample is written.
const EXC_OFFSET: usize = 195;
/// Excitation buffer length: history (`EXC_OFFSET`) + full frame (`FRAME_SIZE`) + filter tail.
const EXC_BUF_LEN: usize = EXC_OFFSET + FRAME_SIZE + 10;
/// Gain scale factors matching 3GPP TS 26.090 tables.
const Q14_INV: f32 = 1.0 / 16_384.0;
const Q12_INV: f32 = 1.0 / 4_096.0;
const Q11_INV: f32 = 1.0 / 2_048.0;
const B60_INV: f32 = 1.0 / 32_768.0;
const SHARP_MAX: f32 = 0.794_494_6;

/// Decode a pitch lag as `(lag, frac)`: the delay is `lag + frac / 6` samples,
/// `lag` is the nearest whole one and `frac` is in `-2..=3`.
pub(crate) fn decode_pitch_lag(ft: u8, sf: usize, index: u16, prev_int: usize) -> (usize, i32) {
    let idx = index as i32;
    let prev = prev_int as i32;
    let (min, max) = (PITCH_LAG_MIN as i32, PITCH_LAG_MAX as i32);

    if ft == 7 {
        // MR122: 1/6 sample resolution, 9-bit abs on sf 0/2, 6-bit delta on sf 1/3.
        let sixths = if sf == 1 || sf == 3 {
            (prev - 5).clamp(18, max - 9) * 6 + idx - 3
        } else if idx < 463 {
            idx + 105 // 17 + 3/6 ..= 94 + 3/6
        } else {
            (idx - 368) * 6
        };
        let lag = (sixths + 2) / 6;
        return (lag.clamp(17, max) as usize, sixths - lag * 6);
    }

    // Every other mode: 1/3 sample resolution.
    let thirds = if sf == 0 || (sf == 2 && ft >= 2) {
        // 8-bit absolute lag.
        if idx < 197 {
            idx + 58 // 19 + 1/3 ..= 84 + 2/3
        } else {
            (idx - 112) * 3
        }
    } else if ft == 5 {
        // MR795: 6-bit delta.
        (prev - 10).clamp(min, max - 19) * 3 + idx - 2
    } else {
        let base = (prev - 5).clamp(min, max - 9);
        if ft == 4 || ft == 6 {
            // MR74 / MR102: 5-bit delta.
            base * 3 + idx - 2
        } else if idx < 4 {
            // MR475 / MR515 / MR59 / MR67: 4-bit delta, fractions only near the middle.
            (base + idx) * 3
        } else if idx < 12 {
            base * 3 + idx + 6
        } else {
            (base + idx - 6) * 3
        }
    };
    let lag = (thirds + 1) / 3;
    (lag.clamp(19, max) as usize, (thirds - lag * 3) * 2)
}

/// Interpolate the adaptive codebook vector using the 3GPP TS 26.090 `b60`
/// 1/6-sample windowed-sinc filter.
///
/// A lag shorter than the subframe repeats the samples just written to `out`.
pub(crate) fn interp_pitch_vector(
    exc: &[f32],
    pos: usize,
    lag: usize,
    frac: i32,
    out: &mut [f32; SUBFRAME_SIZE],
) {
    // Delay by `lag + frac / 6` with `frac` in `0..6`.
    let (lag, frac) = if frac < 0 {
        (lag - 1, (frac + 6) as usize)
    } else {
        (lag, frac as usize)
    };
    for n in 0..SUBFRAME_SIZE {
        let idx = pos + n - lag;
        let at = |i: usize| if i < pos { exc[i] } else { out[i - pos] };
        let value = if frac == 0 {
            at(idx)
        } else {
            let mut sum = 0.0_f32;
            for k in 0..10 {
                sum += at(idx + k) * f32::from(B60[6 * k + frac]);
                sum += at(idx - 1 - k) * f32::from(B60[6 * (k + 1) - frac]);
            }
            sum * B60_INV
        };
        out[n] = value;
    }
}

/// Unpack three pulse positions from 10 bits: 7 in base 5, then a low bit each.
fn decode_10bit_pulses(code: u16) -> [usize; 3] {
    let code = usize::from(code);
    let digits = BASE_FIVE_TABLE[(code >> 3) & 0x7F];
    [
        usize::from(digits[2]) * 2 + (code & 1),
        usize::from(digits[1]) * 2 + ((code >> 1) & 1),
        usize::from(digits[0]) * 2 + ((code >> 2) & 1),
    ]
}

/// Unpack two pulse positions from 7 bits: 5 in base 5, then a low bit each.
pub(crate) fn decode_7bit_pulses(code: u16) -> [usize; 2] {
    let code = usize::from(code);
    let both = ((code >> 2) * 25 + 12) >> 5;
    let (mut low, high) = (both % 5, both / 5);
    if high % 2 == 1 {
        low = 4 - low;
    }
    [low * 2 + (code & 1), high * 2 + ((code >> 1) & 1)]
}

/// Decode the fixed algebraic codebook innovation vector for any AMR-NB mode,
/// sharpened at the pitch lag by `sharp`.
pub(crate) fn decode_fixed_vector(
    ft: u8,
    frame: &UnpackedFrame,
    sf: usize,
    lag_int: usize,
    sharp: f32,
    fixed: &mut [f32; SUBFRAME_SIZE],
) {
    fixed.fill(0.0);

    let code = usize::from(frame.pulse(sf, 0));
    let signs = frame.pulse(sf, 1);
    let mut pulses = |positions: &[usize]| {
        for (k, &p) in positions.iter().enumerate() {
            fixed[p] += if (signs >> k) & 1 != 0 { 1.0 } else { -1.0 };
        }
    };
    let gray = |shift: usize| usize::from(GRAY_DECODE[(code >> shift) & 7]);

    match ft {
        0 | 1 => {
            // 2 pulses (MR475 / MR515); the tracks depend on the subframe.
            let subset = ((code >> 6) & 1) * 8 + sf * 2;
            pulses(&[
                (code & 7) * 5 + usize::from(TRACK_POSITION[subset]),
                ((code >> 3) & 7) * 5 + usize::from(TRACK_POSITION[subset + 1]),
            ]);
        }
        2 => {
            // 2 pulses (MR59): tracks 1 and 3, then 0, 1, 2 and 4.
            let track = [0, 1, 2, 4][(code >> 4) & 3];
            pulses(&[
                ((code >> 1) & 7) * 5 + (code & 1) * 2 + 1,
                ((code >> 6) & 7) * 5 + track,
            ]);
        }
        3 => {
            // 3 pulses (MR67).
            pulses(&[
                (code & 7) * 5,
                ((code >> 4) & 7) * 5 + ((code >> 3) & 1) * 2 + 1,
                ((code >> 8) & 7) * 5 + ((code >> 7) & 1) * 2 + 2,
            ]);
        }
        4 | 5 => {
            // 4 pulses, Gray-coded (MR74 / MR795).
            pulses(&[
                gray(0),
                gray(3) + 1,
                gray(6) + 2,
                gray(10) + 3 + ((code >> 9) & 1),
            ]);
        }
        6 => {
            // 8-pulse algebraic codebook (MR102, 4 tracks x 2 pulses).
            let [a0, b0, a1] = decode_10bit_pulses(frame.pulse(sf, 4));
            let [a2, b2, b1] = decode_10bit_pulses(frame.pulse(sf, 5));
            let [a3, b3] = decode_7bit_pulses(frame.pulse(sf, 6));
            let (pos_a, pos_b) = ([a0, a1, a2, a3], [b0, b1, b2, b3]);
            for tr in 0..4 {
                let s = if (frame.pulse(sf, tr) & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let pa = pos_a[tr] * 4 + tr;
                let pb = pos_b[tr] * 4 + tr;
                fixed[pa] += s;
                fixed[pb] += if pb < pa { -s } else { s };
            }
        }
        _ => {
            // 10-pulse algebraic codebook (MR122, 5 tracks x 2 pulses);
            // the signed pulse of each pair is the second field.
            for tr in 0..5 {
                let g0 = frame.pulse(sf, 2 * tr + 1) as usize;
                let g1 = frame.pulse(sf, 2 * tr) as usize;
                let p0 = (usize::from(GRAY_DECODE[g0 & 7]) + tr).min(SUBFRAME_SIZE - 1);
                let p1 = (usize::from(GRAY_DECODE[g1 & 7]) + tr).min(SUBFRAME_SIZE - 1);
                let sign = if (g0 & 8) != 0 { -1.0 } else { 1.0 };
                fixed[p0] += sign;
                fixed[p1] += if p1 < p0 { -sign } else { sign };
            }
        }
    }

    // Pitch sharpening (3GPP TS 26.090 §6.1).
    if (1..SUBFRAME_SIZE).contains(&lag_int) {
        for i in lag_int..SUBFRAME_SIZE {
            fixed[i] += sharp * fixed[i - lag_int];
        }
    }
}

/// Apply 3GPP TS 26.090 anti-sparseness circular convolution when appropriate.
fn anti_sparseness(ft: u8, pitch_gain: f32, fixed: &mut [f32; SUBFRAME_SIZE]) {
    let ir = if pitch_gain < 0.6 {
        match ft {
            0..=3 => Some(&IR_FILTER_STRONG),
            5 => Some(&IR_FILTER_STRONG_MR795),
            _ => None,
        }
    } else if pitch_gain < 0.9 && matches!(ft, 0..=3 | 5) {
        Some(&IR_FILTER_MEDIUM)
    } else {
        None
    };

    if let Some(filt) = ir {
        let orig = *fixed;
        fixed.fill(0.0);
        for (i, &val) in orig.iter().enumerate() {
            if val != 0.0 {
                for (j, &f_j) in filt.iter().enumerate().take(SUBFRAME_SIZE) {
                    let k = (i + j) % SUBFRAME_SIZE;
                    fixed[k] += val * f_j;
                }
            }
        }
    }
}

/// Pitch sharpening factor of this subframe. `next` carries the previous pitch
/// gain, which every mode but MR122 uses; MR475 renews it every second subframe.
pub(crate) fn sharpening(ft: u8, sf: usize, pitch_gain: f32, next: &mut f32) -> f32 {
    let sharp = if ft == 7 { pitch_gain.min(1.0) } else { *next };
    if ft != 0 || sf % 2 == 1 {
        *next = pitch_gain.clamp(0.0, SHARP_MAX);
    }
    sharp
}

/// Fixed-gain prediction history (dB) after a SID frame of `log_en` (log2 level).
pub(crate) fn energy_history_after_sid(log_en: f32) -> f32 {
    (log_en - 8.79).clamp(-14.1, 0.0)
}

/// Core `#![no_std]` AMR-NB decoder state.
pub(crate) struct AmrNbDecCore {
    prev_lsf_res: [f32; LP_ORDER],
    prev_lsp: [f32; LP_ORDER],
    prev_lsf: [f32; LP_ORDER],
    exc_buf: [f32; EXC_BUF_LEN],
    mem_syn: [f32; LP_ORDER],
    hpf_x: [f32; 2],
    hpf_y: [f32; 2],
    past_qua_en: [f32; 4],
    prev_pitch_int: usize,
    prev_pitch_gain: f32,
    prev_fixed_gain: f32,
    /// Pitch sharpening of the next subframe's fixed vector.
    sharp: f32,
    bfi_state: usize,
    cn_lsp: [f32; LP_ORDER],
    cn_log_en: f32,
    /// LSFs (Hz) and log2 level of the last good frames, newest last: what a
    /// first SID frame, which carries no values, stands for.
    recent: [([f32; LP_ORDER], f32); 8],
    cn_prng: u32,
    has_sid: bool,
    /// The last frame was SID or `NO_DATA`.
    in_dtx: bool,
}

impl Default for AmrNbDecCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrNbDecCore {
    pub(crate) fn new() -> Self {
        let mut core = Self {
            prev_lsf_res: [0.0; LP_ORDER],
            prev_lsp: CN_LSP_INIT,
            prev_lsf: [0.0; LP_ORDER],
            exc_buf: [0.0; EXC_BUF_LEN],
            mem_syn: [0.0; LP_ORDER],
            hpf_x: [0.0; 2],
            hpf_y: [0.0; 2],
            past_qua_en: [-14.0; 4],
            prev_pitch_int: 40,
            prev_pitch_gain: 0.0,
            prev_fixed_gain: 0.0,
            sharp: 0.0,
            bfi_state: 0,
            cn_lsp: CN_LSP_INIT,
            cn_log_en: 0.0,
            recent: [([0.0; LP_ORDER], 0.0); 8],
            cn_prng: 0x5432_1098,
            has_sid: false,
            in_dtx: false,
        };
        lsp_to_lsf(&core.prev_lsp, &mut core.prev_lsf);
        core.recent = [(core.prev_lsf, 0.0); 8];
        core
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    fn next_prng(&mut self) -> f32 {
        // Linear congruential generator in [-1.0, 1.0].
        self.cn_prng = self
            .cn_prng
            .wrapping_mul(1_103_515_245)
            .wrapping_add(12_345);
        let raw = ((self.cn_prng >> 16) as i16) as f32;
        raw * (1.0 / 32_768.0)
    }

    fn update_en_history(&mut self, factor: f32) {
        let log_f = 20.0 * log2_f32(factor) * core::f32::consts::LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = log_f;
    }

    fn predict_fixed_gain(&self, ft: u8, fixed: &[f32; SUBFRAME_SIZE]) -> f32 {
        let mode_idx = (ft as usize).min(7);
        let mut pred_en = ENERGY_MEAN[mode_idx];
        for (i, &fac) in ENERGY_PRED_FAC.iter().enumerate() {
            pred_en += fac * self.past_qua_en[3 - i];
        }
        let mut energy = 1e-6_f32;
        for &s in fixed {
            energy += s * s;
        }
        let mean_en = 10.0 * log2_f32(energy / (SUBFRAME_SIZE as f32)) * core::f32::consts::LOG10_2;
        exp2_f32((pred_en - mean_en) * (0.05 * core::f32::consts::LOG2_10)).clamp(0.0, 4096.0)
    }

    fn decode_gains(&self, ft: u8, frame: &UnpackedFrame, sf: usize) -> (f32, f32) {
        match ft {
            0 => {
                // MR475: paired gain index for (sf 0,1) and (sf 2,3).
                let pair_sf = sf & !1;
                let base = (frame.p_gain(pair_sf) as usize) & 0xFF;
                let entry = GAINS_MR475[base * 2 + (sf & 1)];
                (entry[0] as f32 * Q14_INV, entry[1] as f32 * Q12_INV)
            }
            1 | 2 => {
                let entry = GAINS_LOW[(frame.p_gain(sf) as usize) & 0x3F];
                (entry[0] as f32 * Q14_INV, entry[1] as f32 * Q12_INV)
            }
            3 | 4 | 6 => {
                let entry = GAINS_HIGH[(frame.p_gain(sf) as usize) & 0x7F];
                (entry[0] as f32 * Q14_INV, entry[1] as f32 * Q12_INV)
            }
            _ => {
                // MR795 / MR122: separate scalar indices.
                let gp = QUA_GAIN_PIT[(frame.p_gain(sf) as usize) & 0x0F] as f32 * Q14_INV;
                let gf = QUA_GAIN_CODE[(frame.fixed_gain(sf) as usize) & 0x1F] as f32 * Q11_INV;
                (gp, gf)
            }
        }
    }

    /// Run the synthesis filter over one subframe. Returns whether it stayed in
    /// range.
    fn synthesize_subframe(
        &mut self,
        a: &[f32; LP_ORDER + 1],
        exc: &[f32; SUBFRAME_SIZE],
        out: &mut [f32],
    ) -> bool {
        let mut in_range = true;
        for (n, &e) in exc.iter().enumerate() {
            let mut sum = e;
            for k in 1..=LP_ORDER {
                sum -= a[k] * self.mem_syn[k - 1];
            }
            // Clamp to prevent runaway oscillation on corrupted bitstreams.
            let sample = sum.clamp(-32_768.0, 32_767.0);
            in_range &= sample == sum;
            for k in (1..LP_ORDER).rev() {
                self.mem_syn[k] = self.mem_syn[k - 1];
            }
            self.mem_syn[0] = sample;
            out[n] = sample;
        }
        in_range
    }

    fn apply_post_hpf(&mut self, samples: &mut [f32; FRAME_SIZE]) {
        for s in samples.iter_mut() {
            let x0 = *s;
            let y0 = 0.939_805_8
                * (x0 + HIGHPASS_ZEROS[0] * self.hpf_x[0] + HIGHPASS_ZEROS[1] * self.hpf_x[1])
                - HIGHPASS_POLES[0] * self.hpf_y[0]
                - HIGHPASS_POLES[1] * self.hpf_y[1];
            self.hpf_x[1] = self.hpf_x[0];
            self.hpf_x[0] = x0;
            self.hpf_y[1] = self.hpf_y[0];
            self.hpf_y[0] = y0.clamp(-32_768.0, 32_767.0);
            *s = 2.0 * self.hpf_y[0];
        }
    }

    /// Decode one good AMR-NB speech frame (`ft` in `0..=7`).
    pub(crate) fn decode_speech(
        &mut self,
        ft: u8,
        frame: &UnpackedFrame,
        out_i16: &mut [i16; FRAME_SIZE],
    ) {
        self.bfi_state = 0;
        self.in_dtx = false;

        let mut lsp_sf = [[0.0_f32; LP_ORDER]; NUM_SUBFRAMES];
        let mut curr_lsf = [0.0_f32; LP_ORDER];
        let mut curr_lsp = [0.0_f32; LP_ORDER];

        if ft == 7 {
            let mut lsf1 = [0.0_f32; LP_ORDER];
            let mut lsp1 = [0.0_f32; LP_ORDER];
            decode_lsf_5(
                [
                    frame.lsf(0),
                    frame.lsf(1),
                    frame.lsf(2),
                    frame.lsf(3),
                    frame.lsf(4),
                ],
                &mut self.prev_lsf_res,
                &mut lsf1,
                &mut curr_lsf,
            );
            lsf_to_lsp(&lsf1, &mut lsp1);
            lsf_to_lsp(&curr_lsf, &mut curr_lsp);
            for i in 0..LP_ORDER {
                lsp_sf[0][i] = 0.5 * (self.prev_lsp[i] + lsp1[i]);
                lsp_sf[1][i] = lsp1[i];
                lsp_sf[2][i] = 0.5 * (lsp1[i] + curr_lsp[i]);
                lsp_sf[3][i] = curr_lsp[i];
            }
        } else {
            decode_lsf_3(
                ft,
                frame.lsf(0) as usize,
                frame.lsf(1) as usize,
                frame.lsf(2) as usize,
                &mut self.prev_lsf_res,
                &mut curr_lsf,
            );
            lsf_to_lsp(&curr_lsf, &mut curr_lsp);
            interpolate_lsp(&self.prev_lsp, &curr_lsp, &mut lsp_sf);
        }

        let mut syn = [0.0_f32; FRAME_SIZE];
        let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];
        let mut fixed_vec = [0.0_f32; SUBFRAME_SIZE];
        let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];

        for sf in 0..NUM_SUBFRAMES {
            let mut a = [0.0_f32; LP_ORDER + 1];
            lsp_to_az(&lsp_sf[sf], &mut a);

            let (lag_int, lag_frac) =
                decode_pitch_lag(ft, sf, frame.p_lag(sf), self.prev_pitch_int);
            self.prev_pitch_int = lag_int;

            let (pitch_gain, fixed_factor) = self.decode_gains(ft, frame, sf);
            let gp = pitch_gain;
            self.prev_pitch_gain = gp;
            let sharp = sharpening(ft, sf, gp, &mut self.sharp);

            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            interp_pitch_vector(&self.exc_buf, pos, lag_int, lag_frac, &mut pitch_vec);
            decode_fixed_vector(ft, frame, sf, lag_int, sharp, &mut fixed_vec);

            let pred_gain = self.predict_fixed_gain(ft, &fixed_vec);
            let gf = (pred_gain * fixed_factor).clamp(0.0, 16_384.0);
            self.prev_fixed_gain = gf;
            self.update_en_history(fixed_factor);

            for n in 0..SUBFRAME_SIZE {
                self.exc_buf[pos + n] =
                    (gp * pitch_vec[n] + gf * fixed_vec[n]).clamp(-32_768.0, 32_767.0);
            }
            // Spreading the pulses is only for the ear: the history above keeps them.
            anti_sparseness(ft, gp, &mut fixed_vec);
            for n in 0..SUBFRAME_SIZE {
                exc_sf[n] = (gp * pitch_vec[n] + gf * fixed_vec[n]).clamp(-32_768.0, 32_767.0);
            }

            let out_slice = &mut syn[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            let mem_syn = self.mem_syn;
            if !self.synthesize_subframe(&a, &exc_sf, out_slice) {
                // Damaged frames can leave a history that later pitch gains keep
                // alive at full scale. The standard quarters it and starts over.
                self.mem_syn = mem_syn;
                for e in self.exc_buf.iter_mut().chain(exc_sf.iter_mut()) {
                    *e *= 0.25;
                }
                if !self.synthesize_subframe(&a, &exc_sf, out_slice) {
                    // Clipping can also keep the filter itself ringing.
                    self.mem_syn = self.mem_syn.map(|x| x * 0.25);
                }
            }
        }

        // Shift excitation buffer left by one frame.
        self.exc_buf.copy_within(FRAME_SIZE..EXC_BUF_LEN, 0);
        self.prev_lsp = curr_lsp;
        self.prev_lsf = curr_lsf;
        let energy = syn.iter().map(|s| s * s).sum::<f32>() / FRAME_SIZE as f32;
        self.recent.rotate_left(1);
        self.recent[7] = (curr_lsf, 0.5 * log2_f32(energy.max(1.0)));

        self.apply_post_hpf(&mut syn);
        for (dst, &src) in out_i16.iter_mut().zip(syn.iter()) {
            *dst = src.clamp(-32_768.0, 32_767.0) as i16;
        }
    }

    /// Update comfort-noise state from a Mode 8 SID frame and synthesize one
    /// comfort-noise frame (3GPP TS 26.092).
    pub(crate) fn decode_sid(&mut self, sid: &SidParams, out_i16: &mut [i16; FRAME_SIZE]) {
        let mut lsf = [0.0_f32; LP_ORDER];
        if sid.is_update {
            decode_lsf_sid(
                sid.lsf_ref,
                [sid.lsf0, sid.lsf1, sid.lsf2],
                &mut self.prev_lsf_res,
                &mut lsf,
            );
            let mode_ind = (sid.mode_ind as usize).min(8);
            self.cn_log_en = sid.log_en as f32 * 0.25 - 2.5 + DTX_LOG_EN_ADJUST[mode_ind];
        } else if !self.in_dtx {
            self.cn_log_en = 0.0;
            for (past, level) in &self.recent {
                for i in 0..LP_ORDER {
                    lsf[i] += past[i] * 0.125;
                }
                self.cn_log_en += level * 0.125;
            }
        } else {
            lsf = self.prev_lsf;
        }
        lsf_to_lsp(&lsf, &mut self.cn_lsp);
        self.prev_lsf = lsf;
        self.prev_lsp = self.cn_lsp;
        self.past_qua_en = [energy_history_after_sid(self.cn_log_en); 4];
        self.has_sid = true;

        self.synthesize_cng(out_i16);
    }

    /// Peak of the uniform noise that leaves the synthesis filter `a` at the
    /// comfort-noise level.
    fn cng_gain(&self, a: &[f32; LP_ORDER + 1]) -> f32 {
        // Energy of the filter's impulse response, to divide out.
        let mut mem = [0.0_f32; LP_ORDER];
        let mut energy = 0.0_f32;
        for n in 0..FRAME_SIZE {
            let mut y = if n == 0 { 1.0 } else { 0.0 };
            for k in 0..LP_ORDER {
                y -= a[k + 1] * mem[k];
            }
            mem.rotate_right(1);
            mem[0] = y;
            energy += y * y;
        }
        exp2_f32(self.cn_log_en) * sqrt_f32(3.0 / energy)
    }

    /// Synthesize one frame of comfort noise (`NO_DATA` or SID continuation).
    pub(crate) fn synthesize_cng(&mut self, out_i16: &mut [i16; FRAME_SIZE]) {
        let mut a = [0.0_f32; LP_ORDER + 1];
        lsp_to_az(&self.cn_lsp, &mut a);

        let gain = if self.has_sid { self.cng_gain(&a) } else { 0.0 };
        let mut syn = [0.0_f32; FRAME_SIZE];
        let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];

        for sf in 0..NUM_SUBFRAMES {
            for e in exc_sf.iter_mut() {
                *e = self.next_prng() * gain;
            }
            let out_slice = &mut syn[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, out_slice);
        }

        // Speech after a pause starts from an empty history, as in the encoder.
        self.exc_buf.fill(0.0);
        self.sharp = 0.0;
        self.prev_pitch_int = 40;
        self.in_dtx = true;
        self.apply_post_hpf(&mut syn);
        for (dst, &src) in out_i16.iter_mut().zip(syn.iter()) {
            *dst = src.clamp(-32_768.0, 32_767.0) as i16;
        }
    }

    /// Conceal a lost or bad frame (`Q == 0` or `decode_lost_*`, 3GPP TS 26.091).
    pub(crate) fn conceal_frame(&mut self, out_i16: &mut [i16; FRAME_SIZE]) {
        if self.bfi_state < 6 {
            self.bfi_state += 1;
        }
        let gp_atten = PITCH_GAIN_ATTEN[self.bfi_state];
        let gf_atten = FIXED_GAIN_ATTEN[self.bfi_state];

        self.prev_pitch_gain = (self.prev_pitch_gain * gp_atten).clamp(0.0, 0.9);
        self.prev_fixed_gain = (self.prev_fixed_gain * gf_atten).clamp(0.0, 8_192.0);
        let gp = self.prev_pitch_gain;
        let gf = self.prev_fixed_gain * 0.25;

        let mut a = [0.0_f32; LP_ORDER + 1];
        lsp_to_az(&self.prev_lsp, &mut a);

        let mut syn = [0.0_f32; FRAME_SIZE];
        let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];
        let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];

        let lag = self.prev_pitch_int.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX);
        for sf in 0..NUM_SUBFRAMES {
            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            interp_pitch_vector(&self.exc_buf, pos, lag, 0, &mut pitch_vec);
            for n in 0..SUBFRAME_SIZE {
                let noise = self.next_prng() * sqrt_f32(gf * gf + 1e-6);
                let e = (gp * pitch_vec[n] + noise).clamp(-32_768.0, 32_767.0);
                exc_sf[n] = e;
                self.exc_buf[pos + n] = e;
            }
            let out_slice = &mut syn[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, out_slice);
        }

        self.exc_buf.copy_within(FRAME_SIZE..EXC_BUF_LEN, 0);
        self.apply_post_hpf(&mut syn);
        for (dst, &src) in out_i16.iter_mut().zip(syn.iter()) {
            *dst = src.clamp(-32_768.0, 32_767.0) as i16;
        }
    }
}
