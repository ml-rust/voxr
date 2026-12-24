//! 3GPP TS 26.090 / TS 26.093 AMR-NB encoder covering all 8 speech modes
//! (`MR475`..`MR122`) and DTX/SID comfort-noise emission.

use crate::amr_nb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_nb::decoder::{
    decode_7bit_pulses, decode_fixed_vector, decode_pitch_lag, energy_history_after_sid,
    interp_pitch_vector, sharpening,
};
use crate::amr_nb::lsp::{
    abs_f32, az_to_lsp, decode_lsf_sid, encode_lsf_3, encode_lsf_5, encode_lsf_sid, exp2_f32,
    interpolate_lsp, log2_f32, lsf_to_lsp, lsp_to_az, lsp_to_lsf,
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
    /// Pitch sharpening of the next subframe's fixed vector.
    sharp: f32,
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

/// Index of the scalar pitch gain closest to `gain` (MR795 / MR122).
fn nearest_pitch_gain(gain: f32) -> usize {
    let mut best = 0usize;
    let mut best_err = f32::MAX;
    for (i, &val) in QUA_GAIN_PIT.iter().enumerate() {
        let err = abs_f32(val as f32 * Q14_INV - gain);
        if err < best_err {
            best_err = err;
            best = i;
        }
    }
    best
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
            sharp: 0.0,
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
            let x0 = 0.5 * src as f32;
            let y0 = 0.939_805_8
                * (x0 + HIGHPASS_ZEROS[0] * self.hpf_x[0] + HIGHPASS_ZEROS[1] * self.hpf_x[1])
                - HIGHPASS_POLES[0] * self.hpf_y[0]
                - HIGHPASS_POLES[1] * self.hpf_y[1];
            self.hpf_x[1] = self.hpf_x[0];
            self.hpf_x[0] = x0;
            self.hpf_y[1] = self.hpf_y[0];
            self.hpf_y[0] = y0.clamp(-32_768.0, 32_767.0);
            *dst = self.hpf_y[0];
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

    fn search_fixed_codebook(
        &self,
        ft: u8,
        target: &[f32; SUBFRAME_SIZE],
        frame: &mut UnpackedFrame,
        sf: usize,
    ) {
        // Strongest position on a track of 8 (or 10) positions, `step` apart.
        let peak = |track: usize, step: usize| -> (usize, f32) {
            let mut best = (0usize, 0.0_f32);
            for i in 0..SUBFRAME_SIZE / step {
                let v = target[i * step + track];
                if abs_f32(v) > abs_f32(best.1) {
                    best = (i, v);
                }
            }
            best
        };
        // Strongest of a few tracks, as (which track, position, value).
        let peak_of = |tracks: &[usize]| -> (usize, usize, f32) {
            let mut best = (0usize, 0usize, 0.0_f32);
            for (k, &track) in tracks.iter().enumerate() {
                let (i, v) = peak(track, 5);
                if abs_f32(v) > abs_f32(best.2) {
                    best = (k, i, v);
                }
            }
            best
        };
        let signs = |values: &[f32]| -> u16 {
            let mut bits = 0u16;
            for (k, &v) in values.iter().enumerate() {
                bits |= u16::from(v >= 0.0) << k;
            }
            bits
        };
        // Two strongest positions on a track, ordered so that the second pulse
        // gets the right sign: it is the opposite one if it comes first.
        let pair = |track: usize, step: usize| -> (usize, usize, bool) {
            let (mut a, mut b) = ((0usize, 0.0_f32), (0usize, 0.0_f32));
            for i in 0..SUBFRAME_SIZE / step {
                let v = target[i * step + track];
                if abs_f32(v) > abs_f32(a.1) {
                    b = a;
                    a = (i, v);
                } else if abs_f32(v) > abs_f32(b.1) {
                    b = (i, v);
                }
            }
            if b.1 == 0.0 {
                b = a;
            }
            let opposite = (a.1 < 0.0) != (b.1 < 0.0);
            if (b.0 < a.0) != opposite && a.0 != b.0 {
                core::mem::swap(&mut a, &mut b);
            }
            (a.0, b.0, a.1 < 0.0)
        };
        let gray = |i: usize| -> usize {
            GRAY_DECODE
                .iter()
                .position(|&v| usize::from(v) == i * 5)
                .unwrap_or(0)
        };

        match ft {
            0 | 1 => {
                // 2 pulses (MR475 / MR515) on one of two track pairs.
                let mut best = (-1.0_f32, 0usize, 0u16);
                for set in 0..2usize {
                    let subset = set * 8 + sf * 2;
                    let (p0, v0) = peak(usize::from(TRACK_POSITION[subset]), 5);
                    let (p1, v1) = peak(usize::from(TRACK_POSITION[subset + 1]), 5);
                    let score = abs_f32(v0) + abs_f32(v1);
                    if score > best.0 {
                        best = (score, p0 | (p1 << 3) | (set << 6), signs(&[v0, v1]));
                    }
                }
                frame.set_pulse(sf, 0, best.1 as u16);
                frame.set_pulse(sf, 1, best.2);
            }
            2 => {
                // 2 pulses (MR59).
                let (s0, p0, v0) = peak_of(&[1, 3]);
                let (s1, p1, v1) = peak_of(&[0, 1, 2, 4]);
                frame.set_pulse(sf, 0, (s0 | (p0 << 1) | (s1 << 4) | (p1 << 6)) as u16);
                frame.set_pulse(sf, 1, signs(&[v0, v1]));
            }
            3 => {
                // 3 pulses (MR67).
                let (p0, v0) = peak(0, 5);
                let (s1, p1, v1) = peak_of(&[1, 3]);
                let (s2, p2, v2) = peak_of(&[2, 4]);
                let code = p0 | (s1 << 3) | (p1 << 4) | (s2 << 7) | (p2 << 8);
                frame.set_pulse(sf, 0, code as u16);
                frame.set_pulse(sf, 1, signs(&[v0, v1, v2]));
            }
            4 | 5 => {
                // 4 pulses, Gray-coded (MR74 / MR795).
                let (p0, v0) = peak(0, 5);
                let (p1, v1) = peak(1, 5);
                let (p2, v2) = peak(2, 5);
                let (s3, p3, v3) = peak_of(&[3, 4]);
                let code =
                    gray(p0) | (gray(p1) << 3) | (gray(p2) << 6) | (s3 << 9) | (gray(p3) << 10);
                frame.set_pulse(sf, 0, code as u16);
                frame.set_pulse(sf, 1, signs(&[v0, v1, v2, v3]));
            }
            6 => {
                // 8 pulses (MR102), 4 tracks x 2.
                let mut a = [0usize; 4];
                let mut b = [0usize; 4];
                for tr in 0..4 {
                    let negative;
                    (a[tr], b[tr], negative) = pair(tr, 4);
                    frame.set_pulse(sf, tr, u16::from(negative));
                }
                let pack = |x: usize, y: usize, z: usize| -> u16 {
                    let digits = (z / 2) * 25 + (y / 2) * 5 + x / 2;
                    ((digits << 3) | (x % 2) | ((y % 2) << 1) | ((z % 2) << 2)) as u16
                };
                frame.set_pulse(sf, 4, pack(a[0], b[0], a[1]));
                frame.set_pulse(sf, 5, pack(a[2], b[2], b[1]));
                let last = (0..128)
                    .find(|&code| decode_7bit_pulses(code) == [a[3], b[3]])
                    .unwrap_or(0);
                frame.set_pulse(sf, 6, last);
            }
            _ => {
                // 10 pulses, Gray-coded (MR122), 5 tracks x 2.
                for tr in 0..5 {
                    let (p0, p1, negative) = pair(tr, 5);
                    frame.set_pulse(
                        sf,
                        2 * tr + 1,
                        (gray(p0) | (usize::from(negative) << 3)) as u16,
                    );
                    frame.set_pulse(sf, 2 * tr, gray(p1) as u16);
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
        let log_f = 20.0 * log2_f32(factor) * core::f32::consts::LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = log_f;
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
        let gf_t = gf_target.max(0.0);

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
                let best_p = nearest_pitch_gain(gp_t);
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
            // `hpf` is at half level: the thresholds are for the input's.
            let mean_en = 4.0 * energy / (FRAME_SIZE as f32);
            if mean_en < self.noise_floor_en * 2.5 {
                self.noise_floor_en = 0.95 * self.noise_floor_en + 0.05 * mean_en;
                if self.hangover < DTX_HANGOVER_FRAMES {
                    self.hangover += 1;
                } else {
                    self.sid_counter = self.sid_counter.wrapping_add(1);
                    // Speech after a pause starts from an empty history.
                    self.exc_buf.fill(0.0);
                    self.sharp = 0.0;
                    self.prev_pitch_int = 40;
                    if !self.in_dtx || self.sid_counter >= DTX_SID_PERIOD {
                        let is_update = self.in_dtx;
                        self.in_dtx = true;
                        self.sid_counter = 0;
                        let level = 0.5 * log2_f32((0.25 * mean_en).max(1.0));
                        let log_en = ((level + 2.5) * 4.0 + 0.5).clamp(0.0, 63.0) as u8;
                        self.past_qua_en =
                            [energy_history_after_sid(f32::from(log_en) * 0.25 - 2.5); 4];

                        let mut a = [0.0_f32; LP_ORDER + 1];
                        self.lpc_analysis(&mut a);
                        let mut lsp = [0.0_f32; LP_ORDER];
                        az_to_lsp(&a, &self.prev_lsp, &mut lsp);
                        let mut lsf = [0.0_f32; LP_ORDER];
                        lsp_to_lsf(&lsp, &mut lsf);
                        let (lsf_ref, indices) = encode_lsf_sid(&lsf);
                        decode_lsf_sid(lsf_ref, indices, &mut self.prev_lsf_res, &mut lsf);
                        lsf_to_lsp(&lsf, &mut self.prev_lsp);
                        self.prev_lsf = lsf;

                        let [lsf0, lsf1, lsf2] = indices;
                        return EncodedFrame::Sid(SidParams {
                            lsf_ref,
                            lsf0,
                            lsf1,
                            lsf2,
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

            // Closed-loop fractional pitch search around open-loop / previous lag,
            // over the lags this subframe can send.
            let (center, bits) = match (ft, sf) {
                (7, 0 | 2) => (ol_lag, 9),
                (7, _) | (5, 1 | 3) => (self.prev_pitch_int, 6),
                (_, 0) | (2.., 2) => (ol_lag, 8),
                (4 | 6, _) => (self.prev_pitch_int, 5),
                _ => (self.prev_pitch_int, 4),
            };
            let pos = EXC_OFFSET + start;

            let mut p_lag_idx = 0u16;
            let (mut dec_lag, mut dec_frac) = (PITCH_LAG_MIN, 0i32);
            let mut best_corr = -1.0_f32;
            for idx in 0..1u16 << bits {
                let (lag, frac) = decode_pitch_lag(ft, sf, idx, self.prev_pitch_int);
                if lag.abs_diff(center) > 4 {
                    continue;
                }
                interp_pitch_vector(&self.exc_buf, pos, lag, frac, &mut pitch_vec);
                let mut num = 0.0_f32;
                let mut den = 1e-6_f32;
                for n in 0..SUBFRAME_SIZE {
                    num += res_sf[n] * pitch_vec[n];
                    den += pitch_vec[n] * pitch_vec[n];
                }
                let score = if num > 0.0 { (num * num) / den } else { 0.0 };
                if score > best_corr {
                    best_corr = score;
                    p_lag_idx = idx;
                    (dec_lag, dec_frac) = (lag, frac);
                }
            }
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
            let sharp = if ft == 7 {
                // MR122 sends the pitch gain on its own, so it is known by now.
                QUA_GAIN_PIT[nearest_pitch_gain(gp_opt)] as f32 * Q14_INV
            } else {
                self.sharp
            };
            decode_fixed_vector(ft, &frame, sf, dec_lag, sharp.min(1.0), &mut fixed_vec);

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
            sharpening(ft, sf, gp_q, &mut self.sharp);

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
