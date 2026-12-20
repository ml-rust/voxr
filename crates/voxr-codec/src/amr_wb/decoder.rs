//! 3GPP TS 26.190 / TS 26.191 / TS 26.192 AMR-WB decoder covering all 9
//! speech modes (`WB660`..`WB2385`), Mode 9 SID/CNG, Mode 14 `SPEECH_LOST`,
//! Mode 15 `NO_DATA`, and bad-frame concealment.

use core::f32::consts::{LOG2_10, LOG10_2};

use crate::amr_wb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_wb::isf::{
    decode_isf_36b, decode_isf_46b, decode_isf_noise, exp2_f32, interpolate_isp, isf_to_isp,
    isp_to_az, log2_f32, stabilize_isf,
};
use crate::amr_wb::resample_wb::Upsampler12k8To16k;
use crate::amr_wb::tables::{
    AC_INTER, BPF_6_7_COEF, ENERGY_MEAN, ENERGY_PRED_FAC, FRAME_SIZE_12K8, FRAME_SIZE_16K,
    HB_FIR_LEN, HPF_31_GAIN, HPF_31_POLES, HPF_ZEROS, IR_FILTER_MID, IR_FILTER_STR, ISF_INIT,
    ISF_Q15_SCALE, LP_ORDER, LPF_7_COEF, MIN_ENERGY, MIN_ISF_SPACING, NUM_SUBFRAMES, PITCH_LAG_MAX,
    PITCH_LAG_MIN, PREEMPH_FAC, Q14_INV, QUA_GAIN_6B, QUA_GAIN_7B, QUA_HB_GAIN, SUBFRAME_SIZE,
    SUBFRAME_SIZE_16K,
};

/// History offset in `exc_buf` where the current frame starts.
const EXC_OFFSET: usize = 256;
/// Full excitation buffer length: history + 256-sample frame + interpolation tail.
const EXC_BUF_LEN: usize = EXC_OFFSET + FRAME_SIZE_12K8 + 16;
/// Initial LCG seed for comfort-noise and high-band excitation generation.
const NOISE_SEED_INIT: u16 = 21_845;
/// Pitch-gain attenuation factor during consecutive bad frames (TS 26.191).
const PITCH_GAIN_ATTEN: f32 = 0.85;
/// Fixed-gain attenuation factor during consecutive bad frames (TS 26.191).
const FIXED_GAIN_ATTEN: f32 = 0.90;

/// Decode a fractional pitch lag `(lag_int, lag_frac_4)` where `lag_frac_4` is
/// in `0..=3` (units of `1/4` sample).
pub(crate) fn decode_pitch_lag(ft: u8, sf: usize, index: u16, prev_int: usize) -> (usize, usize) {
    let idx = index as i32;
    if ft <= 1 {
        // WB660 / WB885: 1/2-sample resolution.
        if sf == 0 || sf == 2 {
            if idx < 116 {
                let lag = (idx >> 1) + (PITCH_LAG_MIN as i32);
                let frac = ((idx & 1) * 2) as usize;
                (lag as usize, frac)
            } else {
                (
                    (idx - 24).clamp(PITCH_LAG_MIN as i32, PITCH_LAG_MAX as i32) as usize,
                    0,
                )
            }
        } else {
            let t0_min = (prev_int as i32 - 8).clamp(PITCH_LAG_MIN as i32, 216);
            let total_2 = t0_min * 2 + idx - 1;
            let clamped = total_2.clamp((PITCH_LAG_MIN as i32) * 2, (PITCH_LAG_MAX as i32) * 2);
            ((clamped / 2) as usize, ((clamped & 1) * 2) as usize)
        }
    } else if sf == 0 || sf == 2 {
        // WB1265..WB2385: 9-bit absolute lag, 1/4-sample resolution up to 128.
        if idx < 377 {
            let total_4 = idx + (PITCH_LAG_MIN as i32) * 4;
            ((total_4 / 4) as usize, (total_4 % 4) as usize)
        } else if idx < 441 {
            let total_2 = (idx - 377) + 256;
            ((total_2 / 2) as usize, ((total_2 & 1) * 2) as usize)
        } else {
            ((idx - 281).clamp(160, PITCH_LAG_MAX as i32) as usize, 0)
        }
    } else {
        // WB1265..WB2385: 6-bit delta lag, 1/4-sample resolution.
        let t0_min = (prev_int as i32 - 8).clamp(PITCH_LAG_MIN as i32, 216);
        let total_4 = t0_min * 4 + idx - 1;
        let clamped = total_4.clamp((PITCH_LAG_MIN as i32) * 4, (PITCH_LAG_MAX as i32) * 4);
        ((clamped / 4) as usize, (clamped % 4) as usize)
    }
}

/// Interpolate the adaptive codebook vector using `AC_INTER` (1/4-sample sinc).
pub(crate) fn interp_pitch_vector(
    exc: &[f32],
    pos: usize,
    lag_int: usize,
    lag_frac_4: usize,
    out: &mut [f32; SUBFRAME_SIZE],
) {
    let base_lag = lag_int.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX);
    let frac = lag_frac_4 & 3;
    for (n, dst) in out.iter_mut().enumerate() {
        let idx = pos + n - base_lag;
        if frac == 0 {
            *dst = exc[idx];
        } else {
            let mut sum = 0.0_f32;
            for k in 0..16 {
                let c_pos = 4 * k + frac;
                let c_neg = 4 * k + (4 - frac);
                if c_pos < AC_INTER.len() && idx >= k {
                    sum += exc[idx - k] * AC_INTER[c_pos];
                }
                if c_neg < AC_INTER.len() && idx + k + 1 < exc.len() {
                    sum += exc[idx + k + 1] * AC_INTER[c_neg];
                }
            }
            *dst = sum;
        }
    }
}

/// Add a single signed pulse on a 16-position track (`step = 4`).
#[inline]
fn add_pulse(code: &mut [f32; SUBFRAME_SIZE], pos_16: usize, track: usize, sign: f32) {
    let p = ((pos_16 & 0x0F) << 2) + (track & 3);
    code[p] += sign;
}

/// Decode 1 pulse in 16 positions (5 bits: 4 position + 1 sign).
#[inline]
fn dec_1p(idx: u16, offset: usize, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    let pos = (idx as usize & 0x0F) + offset;
    let sign = if (idx & 0x10) != 0 { -1.0 } else { 1.0 };
    add_pulse(code, pos, track, sign);
}

/// Decode 2 pulses in `2^n` positions (`2*n + 1` bits).
#[inline]
fn dec_2p(idx: u16, n: u32, offset: usize, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    let mask = (1u16 << n) - 1;
    let p0 = (idx & mask) as usize;
    let p1 = ((idx >> n) & mask) as usize;
    let s0 = if ((idx >> (2 * n)) & 1) != 0 {
        -1.0
    } else {
        1.0
    };
    let s1 = if p1 < p0 { -s0 } else { s0 };
    add_pulse(code, p0 + offset, track, s0);
    add_pulse(code, p1 + offset, track, s1);
}

/// Decode 3 pulses in 16 positions (13 bits = 1 half-bit + 7-bit pair + 5-bit single).
#[inline]
fn dec_3p(idx: u16, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    let offset = if (idx & 1) != 0 { 8 } else { 0 };
    let idx_2p = (idx >> 1) & 0x7F;
    let idx_1p = (idx >> 8) & 0x1F;
    dec_2p(idx_2p, 3, offset, track, code);
    dec_1p(idx_1p, 0, track, code);
}

/// Decode 4 pulses in 16 positions (16 bits = `ih:2`, `il:14`).
#[inline]
fn dec_4p(ih: u16, il: u16, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    let sel = ih & 3;
    match sel {
        0 => {
            // Two pairs in the same half (`offset` = 0 or 8): 1 + 7 + 6 split (`offset`: 1, `p_a`: 7, `p_b`: 6).
            let offset = if (il & 1) != 0 { 8 } else { 0 };
            let p_a = (il >> 1) & 0x7F;
            let p_b = (il >> 8) & 0x3F;
            dec_2p(p_a, 3, offset, track, code);
            let q0 = (p_b & 7) as usize;
            let q1 = ((p_b >> 3) & 7) as usize;
            add_pulse(code, q0 + offset, track, 1.0);
            add_pulse(code, q1 + offset, track, if q1 < q0 { -1.0 } else { 1.0 });
        }
        1 => {
            // 2 pulses in half 0, 2 pulses in half 8 (7 + 7 = 14 bits).
            dec_2p(il & 0x7F, 3, 0, track, code);
            dec_2p((il >> 7) & 0x7F, 3, 8, track, code);
        }
        2 => {
            // 3 pulses in half 0 (10 bits), 1 in half 8 (4 bits).
            dec_2p(il & 0x7F, 3, 0, track, code);
            let q = ((il >> 7) & 7) as usize;
            let s = if ((il >> 10) & 1) != 0 { -1.0 } else { 1.0 };
            add_pulse(code, q, track, s);
            let r = ((il >> 11) & 7) as usize;
            add_pulse(code, r + 8, track, 1.0);
        }
        _ => {
            // 3 pulses in half 8 (10 bits), 1 in half 0 (4 bits).
            dec_2p(il & 0x7F, 3, 8, track, code);
            let q = ((il >> 7) & 7) as usize;
            let s = if ((il >> 10) & 1) != 0 { -1.0 } else { 1.0 };
            add_pulse(code, q + 8, track, s);
            let r = ((il >> 11) & 7) as usize;
            add_pulse(code, r, track, 1.0);
        }
    }
}

/// Decode 5 pulses in 16 positions (20 bits = `ih:10`, `il:10`).
#[inline]
fn dec_5p(ih: u16, il: u16, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    // 2 pulses in lower half (ih & 0x7F) + 2 pulses in upper half (il & 0x7F) + 1 free (6 bits).
    dec_2p(ih & 0x7F, 3, 0, track, code);
    dec_2p(il & 0x7F, 3, 8, track, code);
    let extra = (((ih >> 7) & 7) << 3) | ((il >> 7) & 7);
    let pos = (extra & 0x0F) as usize;
    let sign = if ((extra >> 4) & 1) != 0 { -1.0 } else { 1.0 };
    add_pulse(code, pos, track, sign);
}

/// Decode 6 pulses in 16 positions (22 bits = `ih:11`, `il:11`).
#[inline]
fn dec_6p(ih: u16, il: u16, track: usize, code: &mut [f32; SUBFRAME_SIZE]) {
    // 3 pulses in half 0 (`ih`: 11 bits) + 3 pulses in half 8 (`il`: 11 bits).
    dec_2p(ih & 0x7F, 3, 0, track, code);
    let p2_0 = ((ih >> 7) & 7) as usize;
    let s2_0 = if ((ih >> 10) & 1) != 0 { -1.0 } else { 1.0 };
    add_pulse(code, p2_0, track, s2_0);

    dec_2p(il & 0x7F, 3, 8, track, code);
    let p2_1 = ((il >> 7) & 7) as usize;
    let s2_1 = if ((il >> 10) & 1) != 0 { -1.0 } else { 1.0 };
    add_pulse(code, p2_1 + 8, track, s2_1);
}

/// Decode the fixed (algebraic) codebook vector for subframe `sf` of mode `ft`.
pub(crate) fn decode_fixed_vector(
    ft: u8,
    frame: &UnpackedFrame,
    sf: usize,
    code: &mut [f32; SUBFRAME_SIZE],
) {
    code.fill(0.0);
    match ft {
        0 => {
            // WB660: 2 tracks (step 2), 1 pulse each, 6 bits each.
            for track in 0..2 {
                let idx = frame.pul_il(sf, track);
                let pos = ((idx as usize & 0x1F) << 1) + track;
                let sign = if (idx & 0x20) != 0 { -1.0 } else { 1.0 };
                if pos < SUBFRAME_SIZE {
                    code[pos] += sign;
                }
            }
        }
        1 => {
            // WB885: 4 tracks, 1 pulse each (5 bits).
            for track in 0..4 {
                dec_1p(frame.pul_il(sf, track), 0, track, code);
            }
        }
        2 => {
            // WB1265: 4 tracks, 2 pulses each (9 bits).
            for track in 0..4 {
                dec_2p(frame.pul_il(sf, track), 4, 0, track, code);
            }
        }
        3 => {
            // WB1425: tracks 0,1 = 3p (13b), tracks 2,3 = 2p (9b).
            for track in 0..2 {
                dec_3p(frame.pul_il(sf, track), track, code);
            }
            for track in 2..4 {
                dec_2p(frame.pul_il(sf, track), 4, 0, track, code);
            }
        }
        4 => {
            // WB1585: 4 tracks, 3 pulses each (13b).
            for track in 0..4 {
                dec_3p(frame.pul_il(sf, track), track, code);
            }
        }
        5 => {
            // WB1825: 4 tracks, 4 pulses each (ih:2, il:14).
            for track in 0..4 {
                dec_4p(
                    frame.pul_ih(sf, track),
                    frame.pul_il(sf, track),
                    track,
                    code,
                );
            }
        }
        6 => {
            // WB1985: tracks 0,1 = 5p (ih:10, il:10), tracks 2,3 = 4p (ih:2, il:14).
            for track in 0..2 {
                dec_5p(
                    frame.pul_ih(sf, track),
                    frame.pul_il(sf, track),
                    track,
                    code,
                );
            }
            for track in 2..4 {
                dec_4p(
                    frame.pul_ih(sf, track),
                    frame.pul_il(sf, track),
                    track,
                    code,
                );
            }
        }
        _ => {
            // WB2305 / WB2385: 4 tracks, 6 pulses each (ih:11, il:11).
            for track in 0..4 {
                dec_6p(
                    frame.pul_ih(sf, track),
                    frame.pul_il(sf, track),
                    track,
                    code,
                );
            }
        }
    }
}

/// Core `#![no_std]` AMR-WB decoder state.
pub(crate) struct AmrWbDecCore {
    prev_isf_res: [f32; LP_ORDER],
    prev_isp: [f32; LP_ORDER],
    prev_isf: [f32; LP_ORDER],
    exc_buf: [f32; EXC_BUF_LEN],
    syn_mem: [f32; LP_ORDER],
    deemph_mem: f32,
    hpf_31_x: [f32; 2],
    hpf_31_y: [f32; 2],
    upsampler: Upsampler12k8To16k,
    bpf_mem: [f32; HB_FIR_LEN],
    lpf_mem: [f32; HB_FIR_LEN],
    hb_syn_mem: [f32; LP_ORDER],
    past_qua_en: [f32; 4],
    prev_pitch_int: usize,
    prev_pitch_gain: f32,
    prev_fixed_gain: f32,
    noise_seed: u16,
    cn_log_en: f32,
    cn_isf: [f32; LP_ORDER],
    bad_frame_count: u8,
}

impl Default for AmrWbDecCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrWbDecCore {
    pub(crate) fn new() -> Self {
        let mut init_isf = [0.0_f32; LP_ORDER];
        for (dst, &src) in init_isf.iter_mut().zip(ISF_INIT.iter()) {
            *dst = (src as f32) * ISF_Q15_SCALE;
        }
        let mut init_isp = [0.0_f32; LP_ORDER];
        isf_to_isp(&init_isf, &mut init_isp);

        Self {
            prev_isf_res: [0.0; LP_ORDER],
            prev_isp: init_isp,
            prev_isf: init_isf,
            exc_buf: [0.0; EXC_BUF_LEN],
            syn_mem: [0.0; LP_ORDER],
            deemph_mem: 0.0,
            hpf_31_x: [0.0; 2],
            hpf_31_y: [0.0; 2],
            upsampler: Upsampler12k8To16k::new(),
            bpf_mem: [0.0; HB_FIR_LEN],
            lpf_mem: [0.0; HB_FIR_LEN],
            hb_syn_mem: [0.0; LP_ORDER],
            past_qua_en: [MIN_ENERGY; 4],
            prev_pitch_int: 60,
            prev_pitch_gain: 0.0,
            prev_fixed_gain: 1.0,
            noise_seed: NOISE_SEED_INIT,
            cn_log_en: 3500.0 / 512.0,
            cn_isf: init_isf,
            bad_frame_count: 0,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn next_noise(&mut self) -> f32 {
        self.noise_seed = self.noise_seed.wrapping_mul(31_821).wrapping_add(13_849);
        (self.noise_seed as i16) as f32 / 32_768.0
    }

    #[inline]
    fn decode_gain_vq(&mut self, ft: u8, idx: u16, code: &[f32; SUBFRAME_SIZE]) -> (f32, f32) {
        let mut pred_en = ENERGY_MEAN;
        for i in 0..4 {
            pred_en += ENERGY_PRED_FAC[i] * self.past_qua_en[i];
        }
        let mut code_en = 0.0_f32;
        for &s in code.iter() {
            code_en += s * s;
        }
        let mean_en = 10.0 * log2_f32((code_en / (SUBFRAME_SIZE as f32)).max(1.0e-6)) * LOG10_2;
        let g_code0 = exp2_f32(((pred_en - mean_en) / 20.0) * LOG2_10);

        let (gp_q14, gc_fac_q14) = if ft <= 1 {
            let entry = QUA_GAIN_6B[(idx as usize) & 0x3F];
            (entry[0], entry[1])
        } else {
            let entry = QUA_GAIN_7B[(idx as usize) & 0x7F];
            (entry[0], entry[1])
        };

        let gp = ((gp_q14 as f32) * Q14_INV).clamp(0.0, 1.2);
        let gamma_gc = ((gc_fac_q14 as f32) * (1.0 / 4_096.0)).clamp(0.05, 8.0);
        let gc = g_code0 * gamma_gc;

        let qua_en = 20.0 * log2_f32(gamma_gc.max(1.0e-4)) * LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = qua_en.clamp(MIN_ENERGY, 20.0);

        (gp, gc)
    }

    fn apply_anti_sparseness(&self, ft: u8, code: &mut [f32; SUBFRAME_SIZE], gp: f32) {
        let ir = if ft == 0 {
            if gp < 0.6 {
                &IR_FILTER_STR
            } else if gp < 0.9 {
                &IR_FILTER_MID
            } else {
                return;
            }
        } else if ft == 1 && gp < 0.6 {
            &IR_FILTER_MID
        } else {
            return;
        };
        let mut out = [0.0_f32; SUBFRAME_SIZE];
        for (n, dst) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for (k, &c) in code.iter().enumerate() {
                sum += c * ir[(n + SUBFRAME_SIZE - k) & (SUBFRAME_SIZE - 1)];
            }
            *dst = sum;
        }
        *code = out;
    }

    fn synthesize_subframe(
        &mut self,
        a: &[f32; LP_ORDER + 1],
        exc: &[f32; SUBFRAME_SIZE],
        out: &mut [f32],
    ) {
        for (n, dst) in out.iter_mut().take(SUBFRAME_SIZE).enumerate() {
            let mut acc = exc[n];
            for k in 0..LP_ORDER {
                acc -= a[k + 1] * self.syn_mem[k];
            }
            let val = acc.clamp(-32_768.0, 32_767.0);
            for k in (1..LP_ORDER).rev() {
                self.syn_mem[k] = self.syn_mem[k - 1];
            }
            self.syn_mem[0] = val;
            *dst = val;
        }
    }

    fn postprocess_to_16k(
        &mut self,
        syn_12k8: &[f32; FRAME_SIZE_12K8],
        hb_gains: &[f32; NUM_SUBFRAMES],
        is_wb2385: bool,
        out_i16: &mut [i16; FRAME_SIZE_16K],
    ) {
        // 1. De-emphasis: 1 / (1 - 0.68 z^-1).
        let mut deemph = [0.0_f32; FRAME_SIZE_12K8];
        for (dst, &src) in deemph.iter_mut().zip(syn_12k8.iter()) {
            let y = src + PREEMPH_FAC * self.deemph_mem;
            self.deemph_mem = y.clamp(-32_768.0, 32_767.0);
            *dst = self.deemph_mem;
        }

        // 2. 31 Hz high-pass filter.
        let mut hp = [0.0_f32; FRAME_SIZE_12K8];
        for (dst, &x0) in hp.iter_mut().zip(deemph.iter()) {
            let y0 = HPF_31_GAIN
                * (x0 + HPF_ZEROS[0] * self.hpf_31_x[0] + HPF_ZEROS[1] * self.hpf_31_x[1])
                - HPF_31_POLES[0] * self.hpf_31_y[0]
                - HPF_31_POLES[1] * self.hpf_31_y[1];
            self.hpf_31_x[1] = self.hpf_31_x[0];
            self.hpf_31_x[0] = x0;
            self.hpf_31_y[1] = self.hpf_31_y[0];
            self.hpf_31_y[0] = y0.clamp(-32_768.0, 32_767.0);
            *dst = self.hpf_31_y[0];
        }

        // 3. 4:5 upsampling (12.8 kHz -> 16 kHz, 256 -> 320 samples).
        let mut out_16k = [0.0_f32; FRAME_SIZE_16K];
        self.upsampler.process(&hp, &mut out_16k);

        // 4. High-band (6.4–7.0 kHz) noise shaping synthesis for WB2385.
        if is_wb2385 {
            for (sf, &hb_gain) in hb_gains.iter().enumerate() {
                let start = sf * SUBFRAME_SIZE_16K;
                let mut hb_buf = [0.0_f32; SUBFRAME_SIZE_16K];
                for dst in hb_buf.iter_mut() {
                    let n = self.next_noise() * 400.0 * hb_gain;
                    // Smooth single-pole shaping matching high-band envelope.
                    let mut y = n;
                    for k in (1..LP_ORDER).rev() {
                        self.hb_syn_mem[k] = self.hb_syn_mem[k - 1];
                    }
                    y += 0.2 * self.hb_syn_mem[0];
                    self.hb_syn_mem[0] = y;
                    *dst = y;
                }
                // Band-pass 6–7 kHz and add to 16 kHz output.
                for (i, &x) in hb_buf.iter().enumerate() {
                    self.bpf_mem.copy_within(1..HB_FIR_LEN, 0);
                    self.bpf_mem[HB_FIR_LEN - 1] = x;
                    let mut bp = 0.0_f32;
                    for (t, &c) in self.bpf_mem.iter().zip(BPF_6_7_COEF.iter()) {
                        bp += t * c;
                    }
                    out_16k[start + i] += bp;
                }
            }
        }

        // 5. Low-pass 7 kHz anti-image filter & saturate to i16.
        for (dst, &x) in out_i16.iter_mut().zip(out_16k.iter()) {
            self.lpf_mem.copy_within(1..HB_FIR_LEN, 0);
            self.lpf_mem[HB_FIR_LEN - 1] = x;
            let mut y = 0.0_f32;
            for (t, &c) in self.lpf_mem.iter().zip(LPF_7_COEF.iter()) {
                y += t * c;
            }
            let clamped = y.clamp(-32_768.0, 32_767.0);
            *dst = clamped as i16;
        }
    }

    fn shift_exc_history(&mut self) {
        self.exc_buf.copy_within(FRAME_SIZE_12K8..EXC_BUF_LEN, 0);
        self.exc_buf[EXC_OFFSET + FRAME_SIZE_12K8..EXC_BUF_LEN].fill(0.0);
    }

    /// Decode one good AMR-WB speech frame (`ft` in `0..=8`).
    pub(crate) fn decode_speech(
        &mut self,
        ft: u8,
        frame: &UnpackedFrame,
        out: &mut [i16; FRAME_SIZE_16K],
    ) {
        self.bad_frame_count = 0;

        let mut curr_isf = [0.0_f32; LP_ORDER];
        if ft == 0 {
            let idx = [
                frame.isp_id(0),
                frame.isp_id(1),
                frame.isp_id(2),
                frame.isp_id(3),
                frame.isp_id(4),
            ];
            decode_isf_36b(idx, &mut self.prev_isf_res, &mut curr_isf);
        } else {
            let idx = [
                frame.isp_id(0),
                frame.isp_id(1),
                frame.isp_id(2),
                frame.isp_id(3),
                frame.isp_id(4),
                frame.isp_id(5),
                frame.isp_id(6),
            ];
            decode_isf_46b(idx, &mut self.prev_isf_res, &mut curr_isf);
        }

        let mut curr_isp = [0.0_f32; LP_ORDER];
        isf_to_isp(&curr_isf, &mut curr_isp);

        let mut sub_isp = [[0.0_f32; LP_ORDER]; NUM_SUBFRAMES];
        interpolate_isp(&self.prev_isp, &curr_isp, &mut sub_isp);

        let mut syn_12k8 = [0.0_f32; FRAME_SIZE_12K8];
        let mut hb_gains = [0.0_f32; NUM_SUBFRAMES];

        for sf in 0..NUM_SUBFRAMES {
            let mut a = [0.0_f32; LP_ORDER + 1];
            isp_to_az(&sub_isp[sf], &mut a);

            let (lag_int, lag_frac_4) =
                decode_pitch_lag(ft, sf, frame.adap(sf), self.prev_pitch_int);
            self.prev_pitch_int = lag_int;

            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];
            interp_pitch_vector(&self.exc_buf, pos, lag_int, lag_frac_4, &mut pitch_vec);

            // Pitch pre-filtering flag (ltp == 0 applies mild smoothing for ft >= 2).
            if ft >= 2 && frame.ltp(sf) == 0 {
                let mut filt = [0.0_f32; SUBFRAME_SIZE];
                for n in 0..SUBFRAME_SIZE {
                    let prev = if n > 0 {
                        pitch_vec[n - 1]
                    } else {
                        pitch_vec[n]
                    };
                    let next = if n + 1 < SUBFRAME_SIZE {
                        pitch_vec[n + 1]
                    } else {
                        pitch_vec[n]
                    };
                    filt[n] = 0.18 * prev + 0.64 * pitch_vec[n] + 0.18 * next;
                }
                pitch_vec = filt;
            }

            let mut code_vec = [0.0_f32; SUBFRAME_SIZE];
            decode_fixed_vector(ft, frame, sf, &mut code_vec);

            // Pitch sharpening (3GPP TS 26.190 §6.1).
            let (gp, gc) = self.decode_gain_vq(ft, frame.vq_gain(sf), &code_vec);
            let sharp = gp.clamp(0.0, 0.85);
            if lag_int < SUBFRAME_SIZE {
                for n in lag_int..SUBFRAME_SIZE {
                    code_vec[n] += sharp * code_vec[n - lag_int];
                }
            }
            if ft <= 1 {
                self.apply_anti_sparseness(ft, &mut code_vec, gp);
            }

            self.prev_pitch_gain = gp;
            self.prev_fixed_gain = gc;
            if ft == 8 {
                hb_gains[sf] = (QUA_HB_GAIN[(frame.hb_gain(sf) as usize) & 0x0F] as f32) * Q14_INV;
            }

            let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];
            for n in 0..SUBFRAME_SIZE {
                let e = (gp * pitch_vec[n] + gc * code_vec[n]).clamp(-32_768.0, 32_767.0);
                exc_sf[n] = e;
                self.exc_buf[pos + n] = e;
            }

            let sf_out = &mut syn_12k8[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, sf_out);
        }

        self.prev_isp = curr_isp;
        self.prev_isf = curr_isf;
        self.shift_exc_history();
        self.postprocess_to_16k(&syn_12k8, &hb_gains, ft == 8, out);
    }

    /// Decode a Mode 9 SID comfort-noise frame.
    pub(crate) fn decode_sid(&mut self, sid: &SidParams, out: &mut [i16; FRAME_SIZE_16K]) {
        decode_isf_noise(sid.isf_idx, &mut self.cn_isf);
        stabilize_isf(&mut self.cn_isf, MIN_ISF_SPACING);
        self.cn_log_en = ((sid.log_en as f32) - 2.0) * 0.5 + 3.0;
        self.synthesize_cng(out);
    }

    /// Synthesize comfort noise for `NO_DATA` frames.
    pub(crate) fn synthesize_cng(&mut self, out: &mut [i16; FRAME_SIZE_16K]) {
        let mut isp = [0.0_f32; LP_ORDER];
        isf_to_isp(&self.cn_isf, &mut isp);
        let mut a = [0.0_f32; LP_ORDER + 1];
        isp_to_az(&isp, &mut a);

        let amp = exp2_f32(self.cn_log_en.clamp(-4.0, 12.0)) * 0.25;
        let mut syn_12k8 = [0.0_f32; FRAME_SIZE_12K8];
        for sf in 0..NUM_SUBFRAMES {
            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];
            for (n, dst) in exc_sf.iter_mut().enumerate() {
                let e = (self.next_noise() * amp).clamp(-16_384.0, 16_384.0);
                *dst = e;
                self.exc_buf[pos + n] = e;
            }
            let sf_out = &mut syn_12k8[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, sf_out);
        }

        self.prev_isp = isp;
        self.prev_isf = self.cn_isf;
        self.shift_exc_history();
        self.postprocess_to_16k(&syn_12k8, &[0.0; NUM_SUBFRAMES], false, out);
    }

    /// Conceal a lost or bad frame following 3GPP TS 26.191 attenuation.
    pub(crate) fn conceal_frame(&mut self, out: &mut [i16; FRAME_SIZE_16K]) {
        self.bad_frame_count = self.bad_frame_count.saturating_add(1);
        let decay = if self.bad_frame_count <= 2 {
            1.0
        } else {
            PITCH_GAIN_ATTEN
        };
        self.prev_pitch_gain = (self.prev_pitch_gain * decay).clamp(0.0, 0.9);
        self.prev_fixed_gain *= FIXED_GAIN_ATTEN;

        // Drift ISF gently toward mean initialization vector.
        for i in 0..LP_ORDER {
            let mean = (ISF_INIT[i] as f32) * ISF_Q15_SCALE;
            self.prev_isf[i] = 0.9 * self.prev_isf[i] + 0.1 * mean;
        }
        stabilize_isf(&mut self.prev_isf, MIN_ISF_SPACING);
        isf_to_isp(&self.prev_isf, &mut self.prev_isp);

        let mut a = [0.0_f32; LP_ORDER + 1];
        isp_to_az(&self.prev_isp, &mut a);

        let lag = self.prev_pitch_int.clamp(PITCH_LAG_MIN, PITCH_LAG_MAX);
        let mut syn_12k8 = [0.0_f32; FRAME_SIZE_12K8];
        for sf in 0..NUM_SUBFRAMES {
            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            let mut exc_sf = [0.0_f32; SUBFRAME_SIZE];
            for (n, dst) in exc_sf.iter_mut().enumerate() {
                let pitch = self.exc_buf[pos + n - lag] * self.prev_pitch_gain;
                let noise = self.next_noise() * self.prev_fixed_gain * 0.25;
                let e = (pitch + noise).clamp(-32_768.0, 32_767.0);
                *dst = e;
                self.exc_buf[pos + n] = e;
            }
            let sf_out = &mut syn_12k8[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];
            self.synthesize_subframe(&a, &exc_sf, sf_out);
        }

        self.shift_exc_history();
        self.postprocess_to_16k(&syn_12k8, &[0.0; NUM_SUBFRAMES], false, out);
    }
}
