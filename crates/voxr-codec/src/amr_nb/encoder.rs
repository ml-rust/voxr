//! 3GPP TS 26.090 / TS 26.093 AMR-NB encoder covering all 8 speech modes
//! (`MR475`..`MR122`) and DTX/SID comfort-noise emission.

use crate::amr_nb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_nb::decoder::{decode_fixed_vector, decode_pitch_lag, interp_pitch_vector};
use crate::amr_nb::lsp::{
    abs_f32, az_to_lsp, encode_lsf_3, encode_lsf_5, exp2_f32, interpolate_lsp, log2_f32,
    lsf_to_lsp, lsp_to_az, lsp_to_lsf,
};
use crate::amr_nb::tables::{
    CN_LSP_INIT, ENERGY_MEAN, ENERGY_PRED_FAC, FRAME_SIZE, GAINS_HIGH, GAINS_LOW, GAINS_MR475,
    GRAY_DECODE, HIGHPASS_POLES, HIGHPASS_ZEROS, LP_ORDER, NUM_SUBFRAMES, PITCH_LAG_MAX,
    PITCH_LAG_MIN, QUA_GAIN_CODE, QUA_GAIN_PIT, SUBFRAME_SIZE, TRACK_POSITION, WINDOW_200_40,
};

const WINDOW_LEN: usize = 240;
const EXC_OFFSET: usize = 195;
const EXC_BUF_LEN: usize = EXC_OFFSET + FRAME_SIZE + 10;
const Q14_INV: f32 = 1.0 / 16_384.0;
const Q12_INV: f32 = 1.0 / 4_096.0;
const Q11_INV: f32 = 1.0 / 2_048.0;
const WIN_INV: f32 = 1.0 / 32_768.0;
const PITCH_GAIN_MAX: f32 = 0.98;
const DTX_HANGOVER_FRAMES: u8 = 7;
const DTX_SID_PERIOD: u8 = 8;

/// Encoded output frame produced by [`AmrNbEncCore`].
pub(crate) enum EncodedFrame {
    Speech(UnpackedFrame),
    Sid(SidParams),
    NoData,
}

/// Core `#![no_std]` AMR-NB encoder state.
pub(crate) struct AmrNbEncCore {
    /// Rolling 240-sample preprocessed signal buffer (80 past + 160 current).
    speech_buf: [f32; WINDOW_LEN],
    prev_lsf_res: [f32; LP_ORDER],
    prev_lsp: [f32; LP_ORDER],
    prev_lsf: [f32; LP_ORDER],
    exc_buf: [f32; EXC_BUF_LEN],
    hpf_x: [f32; 2],
    hpf_y: [f32; 2],
    past_qua_en: [f32; 4],
    prev_pitch_int: usize,
    noise_floor_en: f32,
    hangover: u8,
    sid_counter: u8,
    in_dtx: bool,
}

impl Default for AmrNbEncCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrNbEncCore {
    pub(crate) fn new() -> Self {
        let mut core = Self {
            speech_buf: [0.0; WINDOW_LEN],
            prev_lsf_res: [0.0; LP_ORDER],
            prev_lsp: CN_LSP_INIT,
            prev_lsf: [0.0; LP_ORDER],
            exc_buf: [0.0; EXC_BUF_LEN],
            hpf_x: [0.0; 2],
            hpf_y: [0.0; 2],
            past_qua_en: [-14.0; 4],
            prev_pitch_int: 40,
            noise_floor_en: 500.0,
            hangover: 0,
            sid_counter: 0,
            in_dtx: false,
        };
        lsp_to_lsf(&core.prev_lsp, &mut core.prev_lsf);
        core
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    fn preprocess_hpf(&mut self, pcm: &[i16; FRAME_SIZE], out: &mut [f32; FRAME_SIZE]) {
        for (dst, &src) in out.iter_mut().zip(pcm.iter()) {
            let x0 = src as f32;
            let y0 = 0.939_805_8
                * (x0 + HIGHPASS_ZEROS[0] * self.hpf_x[0] + HIGHPASS_ZEROS[1] * self.hpf_x[1])
                - HIGHPASS_POLES[0] * self.hpf_y[0]
                - HIGHPASS_POLES[1] * self.hpf_y[1];
            self.hpf_x[1] = self.hpf_x[0];
            self.hpf_x[0] = x0;
            self.hpf_y[1] = self.hpf_y[0];
            // 3GPP TS 26.073 `Pre_Process` scales input down by 0.5 before
            // LPC analysis and fixed-codebook energy prediction.
            self.hpf_y[0] = y0.clamp(-32_768.0, 32_767.0);
            *dst = 0.5 * self.hpf_y[0];
        }
    }

    fn lpc_analysis(&self, a: &mut [f32; LP_ORDER + 1]) {
        let mut w = [0.0_f32; WINDOW_LEN];
        for ((dst, &src), &win) in w
            .iter_mut()
            .zip(self.speech_buf.iter())
            .zip(WINDOW_200_40.iter())
        {
            *dst = src * (win as f32) * WIN_INV;
        }

        let mut r = [0.0_f32; LP_ORDER + 1];
        for lag in 0..=LP_ORDER {
            let mut sum = 0.0_f32;
            for n in lag..WINDOW_LEN {
                sum += w[n] * w[n - lag];
            }
            r[lag] = sum;
        }

        if r[0] < 1.0 {
            a.fill(0.0);
            a[0] = 1.0;
            return;
        }

        // White-noise correction + gentle lag window for pole stability.
        r[0] *= 1.0001;
        const LAG_WIN: [f32; LP_ORDER] = [
            0.998_89, 0.995_56, 0.990_04, 0.982_36, 0.972_57, 0.960_74, 0.946_92, 0.931_21,
            0.913_71, 0.894_51,
        ];
        for (dst, &win) in r[1..].iter_mut().zip(LAG_WIN.iter()) {
            *dst *= win;
        }

        // Levinson-Durbin recursion.
        let mut err = r[0];
        let mut prev_a = [0.0_f32; LP_ORDER + 1];
        a.fill(0.0);
        a[0] = 1.0;
        prev_a[0] = 1.0;

        for i in 1..=LP_ORDER {
            let mut sum = 0.0_f32;
            for j in 1..i {
                sum += prev_a[j] * r[i - j];
            }
            let rc = (-(r[i] + sum) / err).clamp(-0.99, 0.99);
            a[i] = rc;
            for j in 1..i {
                a[j] = prev_a[j] + rc * prev_a[i - j];
            }
            err *= 1.0 - rc * rc;
            if err <= 1e-6 {
                break;
            }
            prev_a.copy_from_slice(a);
        }
    }

    fn open_loop_pitch(&self, res: &[f32; FRAME_SIZE]) -> usize {
        let mut best_lag = 40usize;
        let mut best_corr = -1.0_f32;
        for lag in PITCH_LAG_MIN..=PITCH_LAG_MAX {
            let mut corr = 0.0_f32;
            let mut e0 = 1e-6_f32;
            let mut e1 = 1e-6_f32;
            for n in lag..FRAME_SIZE {
                let x = res[n];
                let y = res[n - lag];
                corr += x * y;
                e0 += x * x;
                e1 += y * y;
            }
            let norm = corr / (e0 + e1);
            if norm > best_corr {
                best_corr = norm;
                best_lag = lag;
            }
        }
        best_lag
    }

    fn encode_pitch_lag(
        &self,
        ft: u8,
        sf: usize,
        target_int: usize,
        prev_int: usize,
        best_frac: usize,
    ) -> u16 {
        let lag = target_int.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX) as i32;
        if ft == 7 {
            if sf == 0 || sf == 2 {
                if lag <= 94 {
                    let frac = (best_frac as i32).clamp(0, 5);
                    ((lag * 6 + frac) - 105).clamp(0, 462) as u16
                } else {
                    (lag + 368).clamp(463, 511) as u16
                }
            } else {
                let t0_min = (prev_int as i32 - 5).clamp(18, 134);
                let frac = (best_frac as i32).clamp(0, 5);
                ((lag * 6 + frac) - t0_min * 6 + 3).clamp(0, 63) as u16
            }
        } else if sf == 0 || (sf == 2 && ft >= 2) {
            if lag <= 85 {
                let frac3 = (best_frac as i32 / 2).clamp(0, 2);
                ((lag * 3 + frac3) - 58).clamp(0, 196) as u16
            } else {
                (lag + 112).clamp(197, 255) as u16
            }
        } else if ft == 5 {
            let t0_min = (prev_int as i32 - 10).clamp(PITCH_LAG_MIN as i32, 124);
            let frac3 = (best_frac as i32 / 2).clamp(0, 2);
            ((lag * 3 + frac3) - t0_min * 3 + 2).clamp(0, 63) as u16
        } else if ft == 4 || ft == 6 {
            let t0_min = (prev_int as i32 - 5).clamp(PITCH_LAG_MIN as i32, 134);
            let frac3 = (best_frac as i32 / 2).clamp(0, 2);
            ((lag * 3 + frac3) - t0_min * 3 + 2).clamp(0, 31) as u16
        } else {
            let base_lag = (prev_int as i32 - 5).clamp(PITCH_LAG_MIN as i32, 134);
            let frac3 = (best_frac as i32 / 2).clamp(0, 2);
            let d = lag - base_lag;
            if d <= 3 {
                d.clamp(0, 3) as u16
            } else if d <= 6 {
                let total_3 = lag * 3 + frac3;
                (total_3 - (base_lag + 4) * 3 + 5).clamp(4, 11) as u16
            } else {
                (12 + (d - 7)).clamp(12, 15) as u16
            }
        }
    }

    fn search_fixed_codebook(
        &self,
        ft: u8,
        target: &[f32; SUBFRAME_SIZE],
        frame: &mut UnpackedFrame,
        sf: usize,
    ) {
        match ft {
            0 | 1 => {
                // 2-pulse search across tracks (3GPP TS 26.073 `c2_9pf.c`).
                let mut best_p0 = 0usize;
                let mut best_p1 = 0usize;
                let mut best_s0 = 1u16;
                let mut best_s1 = 1u16;
                let mut best_score = -1.0_f32;
                let mut best_set = 0usize;
                for set in 0..2 {
                    let k = sf * 2 + (set << 3);
                    let t0 = usize::from(TRACK_POSITION[k]);
                    let t1 = usize::from(TRACK_POSITION[k + 1]);
                    let (mut p0, mut v0) = (0usize, 0.0_f32);
                    let (mut p1, mut v1) = (0usize, 0.0_f32);
                    for i in 0..8 {
                        let idx0 = (i * 5 + t0).min(SUBFRAME_SIZE - 1);
                        let idx1 = (i * 5 + t1).min(SUBFRAME_SIZE - 1);
                        if abs_f32(target[idx0]) >= abs_f32(v0) {
                            v0 = target[idx0];
                            p0 = i;
                        }
                        if abs_f32(target[idx1]) >= abs_f32(v1) {
                            v1 = target[idx1];
                            p1 = i;
                        }
                    }
                    let score = abs_f32(v0) + abs_f32(v1);
                    if score > best_score {
                        best_score = score;
                        best_p0 = p0;
                        best_p1 = p1;
                        best_s0 = u16::from(v0 >= 0.0);
                        best_s1 = u16::from(v1 >= 0.0);
                        best_set = set;
                    }
                }
                frame.set_pulse(sf, 0, (best_p0 | (best_p1 << 3) | (best_set << 6)) as u16);
                frame.set_pulse(sf, 1, best_s0 | (best_s1 << 1));
            }
            2 => {
                // 2-pulse search (MR59, 3GPP TS 26.073 `c2_11pf.c`).
                let mut best_code = 0u16;
                let mut best_signs = 0u16;
                let mut best_score = -1.0_f32;
                for j0 in 0..2usize {
                    let t0 = j0 * 2 + 1;
                    let (mut p0, mut v0) = (0usize, 0.0_f32);
                    for i in 0..8 {
                        let idx0 = (i * 5 + t0).min(SUBFRAME_SIZE - 1);
                        if abs_f32(target[idx0]) >= abs_f32(v0) {
                            v0 = target[idx0];
                            p0 = i;
                        }
                    }
                    for j1 in 0..4usize {
                        let t1 = if j1 == 3 { 4 } else { j1 };
                        let (mut p1, mut v1) = (0usize, 0.0_f32);
                        for i in 0..8 {
                            let idx1 = (i * 5 + t1).min(SUBFRAME_SIZE - 1);
                            if abs_f32(target[idx1]) >= abs_f32(v1) {
                                v1 = target[idx1];
                                p1 = i;
                            }
                        }
                        let score = abs_f32(v0) + abs_f32(v1);
                        if score > best_score {
                            best_score = score;
                            best_code = (j0 | (p0 << 1) | (j1 << 4) | (p1 << 6)) as u16;
                            best_signs = u16::from(v0 >= 0.0) | (u16::from(v1 >= 0.0) << 1);
                        }
                    }
                }
                frame.set_pulse(sf, 0, best_code);
                frame.set_pulse(sf, 1, best_signs);
            }
            3 => {
                // 3-pulse search (MR67, 3GPP TS 26.073 `c3_14pf.c`).
                let (mut p0, mut v0) = (0usize, 0.0_f32);
                for i in 0..8 {
                    let idx = i * 5;
                    if abs_f32(target[idx]) >= abs_f32(v0) {
                        v0 = target[idx];
                        p0 = i;
                    }
                }
                let mut best_p1 = 0usize;
                let mut best_j1 = 0usize;
                let mut best_v1 = 0.0_f32;
                for j1 in 0..2usize {
                    let tr = j1 * 2 + 1;
                    for i in 0..8 {
                        let idx = (i * 5 + tr).min(SUBFRAME_SIZE - 1);
                        if abs_f32(target[idx]) >= abs_f32(best_v1) {
                            best_v1 = target[idx];
                            best_p1 = i;
                            best_j1 = j1;
                        }
                    }
                }
                let mut best_p2 = 0usize;
                let mut best_j2 = 0usize;
                let mut best_v2 = 0.0_f32;
                for j2 in 0..2usize {
                    let tr = j2 * 2 + 2;
                    for i in 0..8 {
                        let idx = (i * 5 + tr).min(SUBFRAME_SIZE - 1);
                        if abs_f32(target[idx]) >= abs_f32(best_v2) {
                            best_v2 = target[idx];
                            best_p2 = i;
                            best_j2 = j2;
                        }
                    }
                }
                let code =
                    (p0 | (best_j1 << 3) | (best_p1 << 4) | (best_j2 << 7) | (best_p2 << 8)) as u16;
                let signs = u16::from(v0 >= 0.0)
                    | (u16::from(best_v1 >= 0.0) << 1)
                    | (u16::from(best_v2 >= 0.0) << 2);
                frame.set_pulse(sf, 0, code);
                frame.set_pulse(sf, 1, signs);
            }
            4 | 5 => {
                // 4-pulse search (MR74 / MR795, 3GPP TS 26.073 `c4_17pf.c`).
                let encode_gray = |pos_div_5: usize| -> usize {
                    let target_p = (pos_div_5 * 5).min(35);
                    for (g, &val) in GRAY_DECODE.iter().enumerate() {
                        if usize::from(val) == target_p {
                            return g;
                        }
                    }
                    0
                };
                let mut best_pos = [0usize; 3];
                let mut best_val = [0.0_f32; 3];
                for tr in 0..3usize {
                    for i in 0..8 {
                        let idx = i * 5 + tr;
                        if abs_f32(target[idx]) >= abs_f32(best_val[tr]) {
                            best_val[tr] = target[idx];
                            best_pos[tr] = i;
                        }
                    }
                }
                let mut best_p3 = 0usize;
                let mut best_j = 0usize;
                let mut best_v3 = 0.0_f32;
                for j in 0..2usize {
                    let tr = 3 + j;
                    for i in 0..8 {
                        let idx = (i * 5 + tr).min(SUBFRAME_SIZE - 1);
                        if abs_f32(target[idx]) >= abs_f32(best_v3) {
                            best_v3 = target[idx];
                            best_p3 = i;
                            best_j = j;
                        }
                    }
                }
                let code = (encode_gray(best_pos[0])
                    | (encode_gray(best_pos[1]) << 3)
                    | (encode_gray(best_pos[2]) << 6)
                    | (best_j << 9)
                    | (encode_gray(best_p3) << 10)) as u16;
                let signs = u16::from(best_val[0] >= 0.0)
                    | (u16::from(best_val[1] >= 0.0) << 1)
                    | (u16::from(best_val[2] >= 0.0) << 2)
                    | (u16::from(best_v3 >= 0.0) << 3);
                frame.set_pulse(sf, 0, code);
                frame.set_pulse(sf, 1, signs);
            }
            6 => {
                // 8-pulse search (MR102, 3GPP TS 26.073 `s10_8pf.c`).
                let mut pos_idx = [0usize; 8];
                for tr in 0..4 {
                    let (mut p0, mut v0) = (0usize, -1.0_f32);
                    let (mut p1, mut v1) = (0usize, -1.0_f32);
                    for i in 0..10 {
                        let idx = (i * 4 + tr).min(SUBFRAME_SIZE - 1);
                        let mag = abs_f32(target[idx]);
                        if mag > v0 {
                            v1 = v0;
                            p1 = p0;
                            v0 = mag;
                            p0 = i;
                        } else if mag > v1 {
                            v1 = mag;
                            p1 = i;
                        }
                    }
                    pos_idx[tr] = p0;
                    pos_idx[tr + 4] = p1;
                    let idx0 = (p0 * 4 + tr).min(SUBFRAME_SIZE - 1);
                    frame.set_pulse(sf, tr, u16::from(target[idx0] < 0.0));
                }
                let compress10 = |a: usize, b: usize, c: usize| -> u16 {
                    let msbs = (a >> 1) + (b >> 1) * 5 + (c >> 1) * 25;
                    let lsbs = (a & 1) | ((b & 1) << 1) | ((c & 1) << 2);
                    ((msbs << 3) | lsbs) as u16
                };
                frame.set_pulse(sf, 4, compress10(pos_idx[0], pos_idx[4], pos_idx[1]));
                frame.set_pulse(sf, 5, compress10(pos_idx[5], pos_idx[2], pos_idx[6]));
                let m2 = (pos_idx[3] >> 1) + (pos_idx[7] >> 1) * 5;
                let l2 = (pos_idx[3] & 1) | ((pos_idx[7] & 1) << 1);
                frame.set_pulse(sf, 6, ((m2 << 2) | l2) as u16);
            }
            _ => {
                // 10-pulse search (MR122, 3GPP TS 26.073 `c1035pf.c`).
                // In `ORDER_MR122`, `pulse(sf, 2*tr)` holds 3-bit `index[tr+5]`
                // and `pulse(sf, 2*tr+1)` holds 4-bit `index[tr]` (sign in bit 3).
                let encode_gray = |pos_div_5: usize| -> u16 {
                    let target_p = (pos_div_5 * 5).min(35);
                    for (g, &val) in GRAY_DECODE.iter().enumerate() {
                        if usize::from(val) == target_p {
                            return g as u16;
                        }
                    }
                    0
                };
                for tr in 0..5 {
                    let (mut p0, mut v0) = (0usize, -1.0_f32);
                    let (mut p1, mut v1) = (0usize, -1.0_f32);
                    for i in 0..8 {
                        let idx = (i * 5 + tr).min(SUBFRAME_SIZE - 1);
                        let mag = abs_f32(target[idx]);
                        if mag > v0 {
                            v1 = v0;
                            p1 = p0;
                            v0 = mag;
                            p0 = i;
                        } else if mag > v1 {
                            v1 = mag;
                            p1 = i;
                        }
                    }
                    let idx0 = (p0 * 5 + tr).min(SUBFRAME_SIZE - 1);
                    let sign_bit = u16::from(target[idx0] < 0.0) << 3;
                    let g0 = encode_gray(p0);
                    let g1 = encode_gray(p1);
                    frame.set_pulse(sf, 2 * tr, g1);
                    frame.set_pulse(sf, 2 * tr + 1, g0 | sign_bit);
                }
            }
        }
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

    fn update_en_history(&mut self, factor: f32) {
        let f = factor.max(1e-4);
        let log_f = 20.0 * log2_f32(f) * core::f32::consts::LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = log_f.clamp(-30.0, 20.0);
    }

    fn quantize_gains(
        &self,
        ft: u8,
        sf: usize,
        gp_target: f32,
        gf_target: f32,
        frame: &mut UnpackedFrame,
    ) -> (f32, f32) {
        let gp_t = gp_target.clamp(0.0, PITCH_GAIN_MAX);
        let gf_t = gf_target.clamp(0.0, 8.0);

        match ft {
            0 => {
                // MR475: pick best table entry for pair; commit index on even subframes.
                if (sf & 1) == 0 {
                    let mut best = 0usize;
                    let mut best_err = f32::MAX;
                    for i in 0..256 {
                        let e = GAINS_MR475[i * 2];
                        let gp = e[0] as f32 * Q14_INV;
                        let gf = e[1] as f32 * Q12_INV;
                        let dp = gp - gp_t;
                        let df = (gf - gf_t) * 0.5;
                        let err = dp * dp + df * df;
                        if err < best_err {
                            best_err = err;
                            best = i;
                        }
                    }
                    frame.set_p_gain(sf, best as u16);
                    let e = GAINS_MR475[best * 2];
                    (e[0] as f32 * Q14_INV, e[1] as f32 * Q12_INV)
                } else {
                    let best = (frame.p_gain(sf - 1) as usize) & 0xFF;
                    let e = GAINS_MR475[best * 2 + 1];
                    (e[0] as f32 * Q14_INV, e[1] as f32 * Q12_INV)
                }
            }
            1 | 2 => {
                let mut best = 0usize;
                let mut best_err = f32::MAX;
                for (i, e) in GAINS_LOW.iter().enumerate() {
                    let gp = e[0] as f32 * Q14_INV;
                    let gf = e[1] as f32 * Q12_INV;
                    let dp = gp - gp_t;
                    let df = (gf - gf_t) * 0.5;
                    let err = dp * dp + df * df;
                    if err < best_err {
                        best_err = err;
                        best = i;
                    }
                }
                frame.set_p_gain(sf, best as u16);
                let e = GAINS_LOW[best];
                (e[0] as f32 * Q14_INV, e[1] as f32 * Q12_INV)
            }
            3 | 4 | 6 => {
                let mut best = 0usize;
                let mut best_err = f32::MAX;
                for (i, e) in GAINS_HIGH.iter().enumerate() {
                    let gp = e[0] as f32 * Q14_INV;
                    let gf = e[1] as f32 * Q12_INV;
                    let dp = gp - gp_t;
                    let df = (gf - gf_t) * 0.5;
                    let err = dp * dp + df * df;
                    if err < best_err {
                        best_err = err;
                        best = i;
                    }
                }
                frame.set_p_gain(sf, best as u16);
                let e = GAINS_HIGH[best];
                (e[0] as f32 * Q14_INV, e[1] as f32 * Q12_INV)
            }
            _ => {
                // MR795 / MR122: separate scalar quantizers.
                let mut best_p = 0usize;
                let mut best_pe = f32::MAX;
                for (i, &val) in QUA_GAIN_PIT.iter().enumerate() {
                    let err = abs_f32(val as f32 * Q14_INV - gp_t);
                    if err < best_pe {
                        best_pe = err;
                        best_p = i;
                    }
                }
                let mut best_f = 0usize;
                let mut best_fe = f32::MAX;
                for (i, &val) in QUA_GAIN_CODE.iter().enumerate() {
                    let err = abs_f32(val as f32 * Q11_INV - gf_t);
                    if err < best_fe {
                        best_fe = err;
                        best_f = i;
                    }
                }
                frame.set_p_gain(sf, best_p as u16);
                frame.set_fixed_gain(sf, best_f as u16);
                (
                    QUA_GAIN_PIT[best_p] as f32 * Q14_INV,
                    QUA_GAIN_CODE[best_f] as f32 * Q11_INV,
                )
            }
        }
    }

    fn compute_residual_frame(&self, a: &[f32; LP_ORDER + 1], res: &mut [f32; FRAME_SIZE]) {
        for (n, dst) in res.iter_mut().enumerate() {
            let idx = 80 + n;
            let mut sum = self.speech_buf[idx];
            for k in 1..=LP_ORDER {
                sum += a[k] * self.speech_buf[idx - k];
            }
            *dst = sum;
        }
    }

    /// Encode one 160-sample (20 ms) frame in speech mode `ft` (`0..=7`).
    pub(crate) fn encode_frame(
        &mut self,
        ft: u8,
        dtx: bool,
        pcm: &[i16; FRAME_SIZE],
    ) -> EncodedFrame {
        let mut hpf = [0.0_f32; FRAME_SIZE];
        self.preprocess_hpf(pcm, &mut hpf);

        // Shift 240-sample analysis buffer left by 160 and append current frame.
        self.speech_buf.copy_within(FRAME_SIZE..WINDOW_LEN, 0);
        self.speech_buf[WINDOW_LEN - FRAME_SIZE..WINDOW_LEN].copy_from_slice(&hpf);

        // Energy-based VAD / DTX decision when enabled.
        if dtx {
            let mut energy = 0.0_f32;
            for &s in &hpf {
                energy += s * s;
            }
            let mean_en = energy / (FRAME_SIZE as f32);
            if mean_en < self.noise_floor_en * 2.5 {
                self.noise_floor_en = 0.95 * self.noise_floor_en + 0.05 * mean_en;
                if self.hangover < DTX_HANGOVER_FRAMES {
                    self.hangover += 1;
                } else {
                    self.sid_counter = self.sid_counter.wrapping_add(1);
                    if !self.in_dtx || self.sid_counter >= DTX_SID_PERIOD {
                        let is_update = self.in_dtx;
                        self.in_dtx = true;
                        self.sid_counter = 0;
                        let log_en =
                            ((log2_f32(mean_en.max(1.0)) * 0.5 + 10.5) as i32).clamp(0, 63) as u8;
                        return EncodedFrame::Sid(SidParams {
                            lsf_ref: 0,
                            lsf0: 128,
                            lsf1: 256,
                            lsf2: 256,
                            is_update,
                            mode_ind: ft & 0x07,
                            log_en,
                        });
                    }
                    return EncodedFrame::NoData;
                }
            } else {
                self.hangover = 0;
                self.in_dtx = false;
                self.sid_counter = 0;
            }
        } else {
            self.hangover = 0;
            self.in_dtx = false;
            self.sid_counter = 0;
        }

        // LPC analysis -> LSP -> LSF -> VQ.
        let mut a_raw = [0.0_f32; LP_ORDER + 1];
        self.lpc_analysis(&mut a_raw);

        let mut lsp_raw = [0.0_f32; LP_ORDER];
        az_to_lsp(&a_raw, &self.prev_lsp, &mut lsp_raw);
        let mut lsf_raw = [0.0_f32; LP_ORDER];
        lsp_to_lsf(&lsp_raw, &mut lsf_raw);

        let mut frame = UnpackedFrame::default();
        let mut lsp_sf = [[0.0_f32; LP_ORDER]; NUM_SUBFRAMES];
        let mut curr_lsf = [0.0_f32; LP_ORDER];
        let mut curr_lsp = [0.0_f32; LP_ORDER];

        if ft == 7 {
            let mut mid_lsf = [0.0_f32; LP_ORDER];
            for i in 0..LP_ORDER {
                mid_lsf[i] = 0.5 * (self.prev_lsf[i] + lsf_raw[i]);
            }
            let mut lsf1_q = [0.0_f32; LP_ORDER];
            let indices = encode_lsf_5(
                &mid_lsf,
                &lsf_raw,
                &mut self.prev_lsf_res,
                &mut lsf1_q,
                &mut curr_lsf,
            );
            for (k, &idx) in indices.iter().enumerate() {
                frame.set_lsf(k, idx);
            }
            let mut lsp1_q = [0.0_f32; LP_ORDER];
            lsf_to_lsp(&lsf1_q, &mut lsp1_q);
            lsf_to_lsp(&curr_lsf, &mut curr_lsp);
            for i in 0..LP_ORDER {
                lsp_sf[0][i] = 0.5 * (self.prev_lsp[i] + lsp1_q[i]);
                lsp_sf[1][i] = lsp1_q[i];
                lsp_sf[2][i] = 0.5 * (lsp1_q[i] + curr_lsp[i]);
                lsp_sf[3][i] = curr_lsp[i];
            }
        } else {
            let (i0, i1, i2) = encode_lsf_3(ft, &lsf_raw, &mut self.prev_lsf_res, &mut curr_lsf);
            frame.set_lsf(0, i0);
            frame.set_lsf(1, i1);
            frame.set_lsf(2, i2);
            lsf_to_lsp(&curr_lsf, &mut curr_lsp);
            interpolate_lsp(&self.prev_lsp, &curr_lsp, &mut lsp_sf);
        }

        // Open-loop pitch estimate on LP residual.
        let mut res_frame = [0.0_f32; FRAME_SIZE];
        self.compute_residual_frame(&a_raw, &mut res_frame);
        let ol_lag = self.open_loop_pitch(&res_frame);

        let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];
        let mut fixed_vec = [0.0_f32; SUBFRAME_SIZE];
        let mut res_sf = [0.0_f32; SUBFRAME_SIZE];

        for (sf, lsp_vec) in lsp_sf.iter().enumerate().take(NUM_SUBFRAMES) {
            let mut a = [0.0_f32; LP_ORDER + 1];
            lsp_to_az(lsp_vec, &mut a);

            // Compute subframe residual (excitation target).
            let start = sf * SUBFRAME_SIZE;
            for (n, dst) in res_sf.iter_mut().enumerate().take(SUBFRAME_SIZE) {
                let idx = 80 + start + n;
                let mut r = self.speech_buf[idx];
                for k in 1..=LP_ORDER {
                    r += a[k] * self.speech_buf[idx - k];
                }
                *dst = r;
            }

            // Closed-loop fractional pitch search around open-loop / previous lag.
            let center = if sf == 0 || (sf == 2 && ft >= 2) {
                ol_lag
            } else {
                self.prev_pitch_int
            };
            let lo = center.saturating_sub(4).max(PITCH_LAG_MIN);
            let hi = (center + 4).min(PITCH_LAG_MAX);
            let pos = EXC_OFFSET + start;

            let mut best_lag = center.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX);
            let mut best_frac = 0usize;
            let mut best_corr = -1.0_f32;
            let frac_step = if ft == 7 { 1 } else { 2 };

            for lag in lo..=hi {
                let mut f = 0usize;
                while f < 6 {
                    interp_pitch_vector(&self.exc_buf, pos, lag, f, &mut pitch_vec);
                    let mut num = 0.0_f32;
                    let mut den = 1e-6_f32;
                    for n in 0..SUBFRAME_SIZE {
                        num += res_sf[n] * pitch_vec[n];
                        den += pitch_vec[n] * pitch_vec[n];
                    }
                    let score = if num > 0.0 { (num * num) / den } else { 0.0 };
                    if score > best_corr {
                        best_corr = score;
                        best_lag = lag;
                        best_frac = f;
                    }
                    f += frac_step;
                }
            }

            let p_lag_idx = self.encode_pitch_lag(ft, sf, best_lag, self.prev_pitch_int, best_frac);
            let (dec_lag, dec_frac) = decode_pitch_lag(ft, sf, p_lag_idx, self.prev_pitch_int);
            frame.set_p_lag(sf, p_lag_idx);
            self.prev_pitch_int = dec_lag;

            interp_pitch_vector(&self.exc_buf, pos, dec_lag, dec_frac, &mut pitch_vec);
            let mut num_p = 0.0_f32;
            let mut den_p = 1e-6_f32;
            for n in 0..SUBFRAME_SIZE {
                num_p += res_sf[n] * pitch_vec[n];
                den_p += pitch_vec[n] * pitch_vec[n];
            }
            let gp_opt = (num_p / den_p).clamp(0.0, PITCH_GAIN_MAX);

            let mut target_f = [0.0_f32; SUBFRAME_SIZE];
            for n in 0..SUBFRAME_SIZE {
                target_f[n] = res_sf[n] - gp_opt * pitch_vec[n];
            }

            self.search_fixed_codebook(ft, &target_f, &mut frame, sf);
            decode_fixed_vector(ft, &frame, sf, dec_lag, gp_opt, &mut fixed_vec);

            let mut num_f = 0.0_f32;
            let mut den_f = 1e-6_f32;
            for n in 0..SUBFRAME_SIZE {
                num_f += target_f[n] * fixed_vec[n];
                den_f += fixed_vec[n] * fixed_vec[n];
            }
            let gf_opt = (num_f / den_f).max(0.0);
            let pred_gain = self.predict_fixed_gain(ft, &fixed_vec);
            let factor_opt = if pred_gain > 1e-6 {
                gf_opt / pred_gain
            } else {
                0.0
            };

            let (gp_q, factor_q) = self.quantize_gains(ft, sf, gp_opt, factor_opt, &mut frame);
            let gf_q = (pred_gain * factor_q).clamp(0.0, 16_384.0);
            self.update_en_history(factor_q);

            for n in 0..SUBFRAME_SIZE {
                let e = (gp_q * pitch_vec[n] + gf_q * fixed_vec[n]).clamp(-32_768.0, 32_767.0);
                self.exc_buf[pos + n] = e;
            }
        }

        self.exc_buf.copy_within(FRAME_SIZE..EXC_BUF_LEN, 0);
        self.prev_lsp = curr_lsp;
        self.prev_lsf = curr_lsf;

        EncodedFrame::Speech(frame)
    }
}
