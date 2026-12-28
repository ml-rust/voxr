//! 3GPP TS 26.090 / TS 26.091 / TS 26.092 AMR-NB decoder covering all 8 speech
//! modes (`MR475`..`MR122`), Mode 8 SID/CNG, Mode 15 `NO_DATA`, and bad-frame
//! concealment.

use crate::amr_nb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_nb::lsp::{
    decode_lsf_3, decode_lsf_5, exp2_f32, interpolate_lsp, log2_f32, lsf_to_lsp, lsp_to_az,
    lsp_to_lsf, sqrt_f32, stabilize_lsf,
};
use crate::amr_nb::tables::{
    B60, CN_LSP_INIT, DTX_LOG_EN_ADJUST, ENERGY_MEAN, ENERGY_PRED_FAC, FIXED_GAIN_ATTEN,
    FRAME_SIZE, GAINS_HIGH, GAINS_LOW, GAINS_MR475, GRAY_DECODE, HIGHPASS_POLES, HIGHPASS_ZEROS,
    IR_FILTER_MEDIUM, IR_FILTER_STRONG, IR_FILTER_STRONG_MR795, LP_ORDER, LSF_HIST_MEAN_SCALE,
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

/// Decode a fractional pitch lag `(lag_int, lag_frac_6)` where `lag_frac_6` is
/// in `0..=5` (units of `1/6` sample).
pub(crate) fn decode_pitch_lag(ft: u8, sf: usize, index: u16, prev_int: usize) -> (usize, usize) {
    let idx = index as i32;
    if ft == 7 {
        // MR122: 1/6 sample resolution, 9-bit abs on sf 0/2, 6-bit delta on sf 1/3.
        if sf == 0 || sf == 2 {
            if idx < 463 {
                let total = idx + 105; // 17 + 3/6 ..= 94 + 3/6
                ((total / 6) as usize, (total % 6) as usize)
            } else {
                (
                    (idx - 368).clamp(PITCH_LAG_MIN as i32, PITCH_LAG_MAX as i32) as usize,
                    0,
                )
            }
        } else {
            let t0_min = (prev_int as i32 - 5).clamp(18, 134);
            let total = t0_min * 6 + idx - 3;
            let clamped = total.clamp(108, (PITCH_LAG_MAX as i32) * 6);
            ((clamped / 6) as usize, (clamped % 6) as usize)
        }
    } else if sf == 0 || (sf == 2 && ft >= 2) {
        // 8-bit absolute lag, 1/3 sample resolution (3GPP TS 26.073 `Dec_lag3`).
        if idx < 197 {
            let total_3 = idx + 58; // 19 + 1/3 ..= 84 + 2/3
            ((total_3 / 3) as usize, ((total_3 % 3) * 2) as usize)
        } else {
            (
                (idx - 112).clamp(PITCH_LAG_MIN as i32, PITCH_LAG_MAX as i32) as usize,
                0,
            )
        }
    } else if ft == 5 {
        // MR795: 6-bit delta, 1/3 sample resolution.
        let t0_min = (prev_int as i32 - 10).clamp(PITCH_LAG_MIN as i32, 124);
        let total_3 = t0_min * 3 + idx - 2;
        let clamped = total_3.clamp((PITCH_LAG_MIN as i32) * 3, (PITCH_LAG_MAX as i32) * 3);
        ((clamped / 3) as usize, ((clamped % 3) * 2) as usize)
    } else if ft == 4 || ft == 6 {
        // MR74 / MR102: 5-bit delta, 1/3 sample resolution.
        let t0_min = (prev_int as i32 - 5).clamp(PITCH_LAG_MIN as i32, 134);
        let total_3 = t0_min * 3 + idx - 2;
        let clamped = total_3.clamp((PITCH_LAG_MIN as i32) * 3, (PITCH_LAG_MAX as i32) * 3);
        ((clamped / 3) as usize, ((clamped % 3) * 2) as usize)
    } else {
        // MR475 / MR515 / MR59 / MR67: 4-bit delta, 1/3 sample resolution
        // (3GPP TS 26.073 `Dec_lag3` with `flag4 == 1`).
        let base_lag = (prev_int as i32 - 5).clamp(PITCH_LAG_MIN as i32, 134);
        let (lag, frac_3) = if idx < 4 {
            (base_lag + idx, 0)
        } else if idx < 12 {
            let total_3 = (base_lag + 4) * 3 + (idx - 4) - 1;
            (total_3 / 3, total_3 % 3)
        } else {
            (base_lag + 7 + (idx - 12), 0)
        };
        (
            lag.clamp(PITCH_LAG_MIN as i32, PITCH_LAG_MAX as i32) as usize,
            (frac_3 * 2) as usize,
        )
    }
}

/// Interpolate the adaptive codebook vector using the 3GPP TS 26.090 `b60`
/// 1/6-sample windowed-sinc filter.
pub(crate) fn interp_pitch_vector(
    exc: &[f32],
    pos: usize,
    lag_int: usize,
    lag_frac_6: usize,
    out: &mut [f32; SUBFRAME_SIZE],
) {
    let base_lag = lag_int.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX);
    let frac = lag_frac_6 % 6;
    for (n, dst) in out.iter_mut().enumerate() {
        let idx = pos + n - base_lag;
        if frac == 0 {
            *dst = exc[idx];
        } else {
            // 3GPP TS 26.073 `Pred_lt_3or6`: for positive `lag_frac_6`, the
            // target delay is `base_lag + frac / 6`, so sample lies between
            // `exc[idx - 1]` and `exc[idx]`.
            let f_inv = 6 - frac;
            let base = idx - 1;
            let mut sum = 0.0_f32;
            for k in 0..10 {
                let c1 = 6 * k + f_inv;
                let c2 = 6 * k + frac;
                if c1 < B60.len() && base >= k {
                    sum += exc[base - k] * (B60[c1] as f32) * B60_INV;
                }
                if c2 < B60.len() && base + k + 1 < exc.len() {
                    sum += exc[base + k + 1] * (B60[c2] as f32) * B60_INV;
                }
            }
            *dst = sum;
        }
    }
}

/// Decode the fixed algebraic codebook innovation vector for any AMR-NB mode.
pub(crate) fn decode_fixed_vector(
    ft: u8,
    frame: &UnpackedFrame,
    sf: usize,
    lag_int: usize,
    pitch_gain: f32,
    fixed: &mut [f32; SUBFRAME_SIZE],
) {
    fixed.fill(0.0);

    match ft {
        0 | 1 => {
            // 2-pulse algebraic codebook (MR475 / MR515, 3GPP TS 26.073 `d2_9pf.c`).
            let pos_code = frame.pulse(sf, 0) as usize;
            let sign_code = frame.pulse(sf, 1);
            let j = ((pos_code >> 6) & 1) << 3;
            let k = sf * 2 + j;
            let p0 = ((pos_code & 7) * 5 + usize::from(TRACK_POSITION[k])).min(SUBFRAME_SIZE - 1);
            let p1 = (((pos_code >> 3) & 7) * 5 + usize::from(TRACK_POSITION[k + 1]))
                .min(SUBFRAME_SIZE - 1);
            let s0 = if (sign_code & 1) != 0 { 1.0 } else { -1.0 };
            let s1 = if (sign_code & 2) != 0 { 1.0 } else { -1.0 };
            fixed[p0] += s0;
            fixed[p1] += s1;
        }
        2 => {
            // 2-pulse algebraic codebook (MR59, 3GPP TS 26.073 `d2_11pf.c`).
            let pos_code = frame.pulse(sf, 0) as usize;
            let sign_code = frame.pulse(sf, 1);
            let j0 = pos_code & 1;
            let i0 = (pos_code >> 1) & 7;
            let j1 = (pos_code >> 4) & 3;
            let i1 = (pos_code >> 6) & 7;
            let t1 = if j1 == 3 { 4 } else { j1 };
            let p0 = (i0 * 5 + j0 * 2 + 1).min(SUBFRAME_SIZE - 1);
            let p1 = (i1 * 5 + t1).min(SUBFRAME_SIZE - 1);
            let s0 = if (sign_code & 1) != 0 { 1.0 } else { -1.0 };
            let s1 = if (sign_code & 2) != 0 { 1.0 } else { -1.0 };
            fixed[p0] += s0;
            fixed[p1] += s1;
        }
        3 => {
            // 3-pulse algebraic codebook (MR67, 3GPP TS 26.073 `d3_14pf.c`).
            let pos_code = frame.pulse(sf, 0) as usize;
            let sign_code = frame.pulse(sf, 1);
            let p0 = ((pos_code & 7) * 5).min(SUBFRAME_SIZE - 1);
            let p1 =
                (((pos_code >> 4) & 7) * 5 + ((pos_code >> 3) & 1) * 2 + 1).min(SUBFRAME_SIZE - 1);
            let p2 =
                (((pos_code >> 8) & 7) * 5 + ((pos_code >> 7) & 1) * 2 + 2).min(SUBFRAME_SIZE - 1);
            for (k, &p) in [p0, p1, p2].iter().enumerate() {
                let s = if ((sign_code >> k) & 1) != 0 {
                    1.0
                } else {
                    -1.0
                };
                fixed[p] += s;
            }
        }
        4 | 5 => {
            // 4-pulse algebraic codebook (MR74 / MR795, 3GPP TS 26.073 `d4_17pf.c`).
            let pos_code = frame.pulse(sf, 0) as usize;
            let sign_code = frame.pulse(sf, 1);
            let p0 = usize::from(GRAY_DECODE[pos_code & 7]).min(SUBFRAME_SIZE - 1);
            let p1 = (usize::from(GRAY_DECODE[(pos_code >> 3) & 7]) + 1).min(SUBFRAME_SIZE - 1);
            let p2 = (usize::from(GRAY_DECODE[(pos_code >> 6) & 7]) + 2).min(SUBFRAME_SIZE - 1);
            let j = (pos_code >> 9) & 1;
            let p3 =
                (usize::from(GRAY_DECODE[(pos_code >> 10) & 7]) + 3 + j).min(SUBFRAME_SIZE - 1);
            for (k, &p) in [p0, p1, p2, p3].iter().enumerate() {
                let s = if ((sign_code >> k) & 1) != 0 {
                    1.0
                } else {
                    -1.0
                };
                fixed[p] += s;
            }
        }
        6 => {
            // 8-pulse algebraic codebook (MR102, 3GPP TS 26.073 `d8_31pf.c`).
            let decompress10 = |msbs: usize, lsbs: usize| -> (usize, usize, usize) {
                let m = msbs.min(124);
                let rem = m % 25;
                let l_low = lsbs & 3;
                (
                    (rem % 5) * 2 + (l_low & 1),
                    (rem / 5) * 2 + (l_low >> 1),
                    (m / 25) * 2 + ((lsbs >> 2) & 1),
                )
            };
            let w0 = frame.pulse(sf, 4) as usize;
            let w1 = frame.pulse(sf, 5) as usize;
            let w2 = frame.pulse(sf, 6) as usize;
            let mut pos_idx = [0usize; 8];
            let (p0, p4, p1) = decompress10(w0 >> 3, w0 & 7);
            pos_idx[0] = p0;
            pos_idx[4] = p4;
            pos_idx[1] = p1;
            let (p5, p2, p6) = decompress10(w1 >> 3, w1 & 7);
            pos_idx[5] = p5;
            pos_idx[2] = p2;
            pos_idx[6] = p6;
            let m2 = (w2 >> 2).min(24);
            pos_idx[3] = (m2 % 5) * 2 + (w2 & 1);
            pos_idx[7] = (m2 / 5) * 2 + ((w2 >> 1) & 1);

            for tr in 0..4 {
                let s = if (frame.pulse(sf, tr) & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let pa = (pos_idx[tr] * 4 + tr).min(SUBFRAME_SIZE - 1);
                let pb = (pos_idx[tr + 4] * 4 + tr).min(SUBFRAME_SIZE - 1);
                fixed[pa] += s;
                fixed[pb] += if pb < pa { -s } else { s };
            }
        }
        _ => {
            // 10-pulse algebraic codebook (MR122, 3GPP TS 26.073 `d1035pf.c`).
            // In `ORDER_MR122`, `pulse(sf, 2*tr)` holds 3-bit `index[tr+5]` and
            // `pulse(sf, 2*tr+1)` holds 4-bit `index[tr]` (sign in bit 3).
            for tr in 0..5 {
                let g1 = frame.pulse(sf, 2 * tr) as usize;
                let g0 = frame.pulse(sf, 2 * tr + 1) as usize;
                let p0 = (usize::from(GRAY_DECODE[g0 & 7]) + tr).min(SUBFRAME_SIZE - 1);
                let p1 = (usize::from(GRAY_DECODE[g1 & 7]) + tr).min(SUBFRAME_SIZE - 1);
                let sign = if (g0 & 8) != 0 { -1.0 } else { 1.0 };
                fixed[p0] += sign;
                fixed[p1] += if p1 < p0 { -sign } else { sign };
            }
        }
    }

    // Pitch sharpening (3GPP TS 26.090 §6.1).
    let sharp = pitch_gain.clamp(0.2, 0.8);
    if (1..SUBFRAME_SIZE).contains(&lag_int) {
        for i in lag_int..SUBFRAME_SIZE {
            fixed[i] += sharp * fixed[i - lag_int];
        }
    }
}

/// Apply 3GPP TS 26.090 anti-sparseness circular convolution when appropriate.
fn anti_sparseness(ft: u8, pitch_gain: f32, fixed: &mut [f32; SUBFRAME_SIZE]) {
    let ir = if pitch_gain < 0.6 {
        if ft == 5 {
            Some(&IR_FILTER_STRONG_MR795)
        } else if ft <= 4 {
            Some(&IR_FILTER_STRONG)
        } else {
            None
        }
    } else if pitch_gain < 0.9 && ft <= 5 {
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
    bfi_state: usize,
    cn_lsp: [f32; LP_ORDER],
    cn_log_en: f32,
    cn_prng: u32,
    has_sid: bool,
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
            bfi_state: 0,
            cn_lsp: CN_LSP_INIT,
            cn_log_en: 0.0,
            cn_prng: 0x5432_1098,
            has_sid: false,
        };
        lsp_to_lsf(&core.prev_lsp, &mut core.prev_lsf);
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
        let f = factor.max(1e-4);
        let log_f = 20.0 * log2_f32(f) * core::f32::consts::LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = log_f.clamp(-30.0, 20.0);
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

    fn synthesize_subframe(
        &mut self,
        a: &[f32; LP_ORDER + 1],
        exc: &[f32; SUBFRAME_SIZE],
        out: &mut [f32],
    ) {
        for (n, &e) in exc.iter().enumerate() {
            let mut sum = e;
            for k in 1..=LP_ORDER {
                sum -= a[k] * self.mem_syn[k - 1];
            }
            // Clamp to prevent runaway oscillation on corrupted bitstreams.
            let sample = sum.clamp(-32_768.0, 32_767.0);
            for k in (1..LP_ORDER).rev() {
                self.mem_syn[k] = self.mem_syn[k - 1];
            }
            self.mem_syn[0] = sample;
            out[n] = sample;
        }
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
            // 3GPP TS 26.073 `Post_Process` scales output up by 2.0 to undo
            // the encoder `Pre_Process` 0.5x attenuation.
            *s = (2.0 * self.hpf_y[0]).clamp(-32_768.0, 32_767.0);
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
            let gp = pitch_gain.clamp(0.0, 1.2);
            self.prev_pitch_gain = gp;

            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            interp_pitch_vector(&self.exc_buf, pos, lag_int, lag_frac, &mut pitch_vec);
            decode_fixed_vector(ft, frame, sf, lag_int, gp, &mut fixed_vec);
            anti_sparseness(ft, gp, &mut fixed_vec);

            let pred_gain = self.predict_fixed_gain(ft, &fixed_vec);
            let gf = (pred_gain * fixed_factor).clamp(0.0, 16_384.0);
            self.prev_fixed_gain = gf;
            self.update_en_history(fixed_factor);

            for n in 0..SUBFRAME_SIZE {
                let e = (gp * pitch_vec[n] + gf * fixed_vec[n]).clamp(-32_768.0, 32_767.0);
                exc_sf[n] = e;
                self.exc_buf[pos + n] = e;
            }

            let out_slice = &mut syn[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, out_slice);
        }

        // Shift excitation buffer left by one frame.
        self.exc_buf.copy_within(FRAME_SIZE..EXC_BUF_LEN, 0);
        self.prev_lsp = curr_lsp;
        self.prev_lsf = curr_lsf;

        self.apply_post_hpf(&mut syn);
        for (dst, &src) in out_i16.iter_mut().zip(syn.iter()) {
            *dst = src.clamp(-32_768.0, 32_767.0) as i16;
        }
    }

    /// Update comfort-noise state from a Mode 8 SID frame and synthesize one
    /// comfort-noise frame (3GPP TS 26.092).
    pub(crate) fn decode_sid(&mut self, sid: &SidParams, out_i16: &mut [i16; FRAME_SIZE]) {
        let mut lsf = self.prev_lsf;
        let mut init_lsf = [0.0_f32; LP_ORDER];
        lsp_to_lsf(&CN_LSP_INIT, &mut init_lsf);
        let mode_ind = (sid.mode_ind as usize).min(8);
        for i in 0..LP_ORDER {
            let dev = (sid.lsf0 as f32 / 255.0 - 0.5) * 80.0 * LSF_HIST_MEAN_SCALE[i];
            lsf[i] = (lsf[i] * 0.75 + (init_lsf[i] + dev) * 0.25).clamp(50.0, 3950.0);
        }
        stabilize_lsf(&mut lsf);
        lsf_to_lsp(&lsf, &mut self.cn_lsp);
        self.prev_lsf = lsf;
        self.prev_lsp = self.cn_lsp;

        let log_en = ((sid.log_en as f32) - 10.0) * 0.5 + DTX_LOG_EN_ADJUST[mode_ind];
        self.cn_log_en = log_en.clamp(-12.0, 12.0);
        self.has_sid = true;

        self.synthesize_cng(out_i16);
    }

    fn cng_gain(&self) -> f32 {
        exp2_f32(self.cn_log_en).clamp(0.0, 1200.0)
    }

    /// Synthesize one frame of comfort noise (`NO_DATA` or SID continuation).
    pub(crate) fn synthesize_cng(&mut self, out_i16: &mut [i16; FRAME_SIZE]) {
        let mut a = [0.0_f32; LP_ORDER + 1];
        lsp_to_az(&self.cn_lsp, &mut a);

        let gain = if self.has_sid { self.cng_gain() } else { 0.0 };
        let mut syn = [0.0_f32; FRAME_SIZE];
        let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];

        for sf in 0..NUM_SUBFRAMES {
            for e in exc_sf.iter_mut() {
                *e = self.next_prng() * gain;
            }
            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            self.exc_buf[pos..pos + SUBFRAME_SIZE].copy_from_slice(&exc_sf);
            let out_slice = &mut syn[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, out_slice);
        }

        self.exc_buf.copy_within(FRAME_SIZE..EXC_BUF_LEN, 0);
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
