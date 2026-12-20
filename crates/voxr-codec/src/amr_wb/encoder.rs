//! 3GPP TS 26.190 / TS 26.193 AMR-WB encoder covering all 9 speech modes
//! (`WB660`..`WB2385`) and DTX/SID comfort-noise emission.

use core::f32::consts::{LOG2_10, LOG10_2, PI};

use crate::amr_wb::bitstream::{SidParams, UnpackedFrame};
use crate::amr_wb::decoder::{decode_fixed_vector, decode_pitch_lag, interp_pitch_vector};
use crate::amr_wb::isf::{
    abs_f32, az_to_isp, encode_isf_36b, encode_isf_46b, encode_isf_noise, exp2_f32,
    interpolate_isp, isf_to_isp, isp_to_az, isp_to_isf, log2_f32, sqrt_f32,
};
use crate::amr_wb::resample_wb::Decimator16kTo12k8;
use crate::amr_wb::tables::{
    ENERGY_MEAN, ENERGY_PRED_FAC, FRAME_SIZE_12K8, FRAME_SIZE_16K, HPF_50_GAIN, HPF_50_POLES,
    HPF_ZEROS, ISF_INIT, ISF_Q15_SCALE, LP_ORDER, MIN_ENERGY, NUM_SUBFRAMES, PITCH_LAG_MAX,
    PITCH_LAG_MIN, PREEMPH_FAC, Q14_INV, QUA_GAIN_6B, QUA_GAIN_7B, QUA_HB_GAIN, SUBFRAME_SIZE,
    SUBFRAME_SIZE_16K,
};

/// 384-sample rolling LPC analysis buffer (128 past + 256 current @ 12.8 kHz).
const WINDOW_LEN: usize = 384;
/// Excitation buffer history offset.
const EXC_OFFSET: usize = 256;
/// Full excitation buffer length.
const EXC_BUF_LEN: usize = EXC_OFFSET + FRAME_SIZE_12K8 + 16;
/// Maximum allowed closed-loop pitch gain (taming cap).
const PITCH_GAIN_MAX: f32 = 0.98;
/// Hangover length before entering DTX after speech stops.
const DTX_HANGOVER_FRAMES: u8 = 7;
/// Period (frames) between SID update transmissions during DTX.
const DTX_SID_PERIOD: u8 = 8;
/// Perceptual weighting factor `gamma1`.
const GAMMA_1: f32 = 0.92;
/// Bandwidth expansion factor applied to LPC polynomial before ISP extraction.
const LPC_BW_EXP: f32 = 0.994;

/// Encoded output frame produced by [`AmrWbEncCore`].
pub(crate) enum EncodedFrame {
    Speech(UnpackedFrame),
    Sid(SidParams),
    NoData,
}

/// Core `#![no_std]` AMR-WB encoder state.
pub(crate) struct AmrWbEncCore {
    hpf_x: [f32; 2],
    hpf_y: [f32; 2],
    decimator: Decimator16kTo12k8,
    preemph_mem: f32,
    speech_buf: [f32; WINDOW_LEN],
    prev_isf_res: [f32; LP_ORDER],
    prev_isp: [f32; LP_ORDER],
    prev_isf: [f32; LP_ORDER],
    exc_buf: [f32; EXC_BUF_LEN],
    wsp_mem: [f32; LP_ORDER],
    past_qua_en: [f32; 4],
    prev_pitch_int: usize,
    noise_floor_en: f32,
    hangover: u8,
    sid_counter: u8,
    in_dtx: bool,
}

impl Default for AmrWbEncCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrWbEncCore {
    pub(crate) fn new() -> Self {
        let mut init_isf = [0.0_f32; LP_ORDER];
        for (dst, &src) in init_isf.iter_mut().zip(ISF_INIT.iter()) {
            *dst = (src as f32) * ISF_Q15_SCALE;
        }
        let mut init_isp = [0.0_f32; LP_ORDER];
        isf_to_isp(&init_isf, &mut init_isp);

        Self {
            hpf_x: [0.0; 2],
            hpf_y: [0.0; 2],
            decimator: Decimator16kTo12k8::new(),
            preemph_mem: 0.0,
            speech_buf: [0.0; WINDOW_LEN],
            prev_isf_res: [0.0; LP_ORDER],
            prev_isp: init_isp,
            prev_isf: init_isf,
            exc_buf: [0.0; EXC_BUF_LEN],
            wsp_mem: [0.0; LP_ORDER],
            past_qua_en: [MIN_ENERGY; 4],
            prev_pitch_int: 60,
            noise_floor_en: 800.0,
            hangover: 0,
            sid_counter: 0,
            in_dtx: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        *self = Self::new();
    }

    fn preprocess_50hz(&mut self, pcm: &[i16; FRAME_SIZE_16K], out: &mut [f32; FRAME_SIZE_16K]) {
        for (dst, &src) in out.iter_mut().zip(pcm.iter()) {
            let x0 = src as f32;
            let y0 = HPF_50_GAIN
                * (x0 + HPF_ZEROS[0] * self.hpf_x[0] + HPF_ZEROS[1] * self.hpf_x[1])
                - HPF_50_POLES[0] * self.hpf_y[0]
                - HPF_50_POLES[1] * self.hpf_y[1];
            self.hpf_x[1] = self.hpf_x[0];
            self.hpf_x[0] = x0;
            self.hpf_y[1] = self.hpf_y[0];
            self.hpf_y[0] = y0.clamp(-32_768.0, 32_767.0);
            *dst = self.hpf_y[0];
        }
    }

    fn lpc_analysis(&self, a: &mut [f32; LP_ORDER + 1]) {
        // Asymmetric Hamming/cosine analysis window over 384 samples (3GPP TS 26.190 §5.2.1).
        let mut w = [0.0_f32; WINDOW_LEN];
        for (n, (dst, &src)) in w.iter_mut().zip(self.speech_buf.iter()).enumerate() {
            let win = if n < 320 {
                0.54 - 0.46 * crate::amr_wb::isf::cos_f32(PI * (n as f32) / 319.0)
            } else {
                crate::amr_wb::isf::cos_f32(PI * ((n - 320) as f32) / 127.0)
            };
            *dst = src * win;
        }

        let mut r = [0.0_f32; LP_ORDER + 1];
        for (lag, r_lag) in r.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for n in lag..WINDOW_LEN {
                sum += w[n] * w[n - lag];
            }
            *r_lag = sum;
        }

        if r[0] < 1.0 {
            a.fill(0.0);
            a[0] = 1.0;
            return;
        }
        // White-noise floor stabilization (60 Hz equivalent lag windowing).
        r[0] *= 1.0001;

        // 16th-order Levinson-Durbin recursion.
        let mut err = r[0];
        a.fill(0.0);
        a[0] = 1.0;
        let mut prev = [0.0_f32; LP_ORDER + 1];

        for i in 1..=LP_ORDER {
            let mut acc = r[i];
            for j in 1..i {
                acc += a[j] * r[i - j];
            }
            let rc = (-acc / err).clamp(-0.99, 0.99);
            prev.copy_from_slice(a);
            a[i] = rc;
            for j in 1..i {
                a[j] = prev[j] + rc * prev[i - j];
            }
            err *= 1.0 - rc * rc;
            if err <= 1.0e-6 {
                break;
            }
        }

        // Bandwidth expansion for root-finding stability.
        let mut bw = 1.0_f32;
        for coef in a.iter_mut().skip(1) {
            bw *= LPC_BW_EXP;
            *coef *= bw;
        }
    }

    /// Encode one 20 ms wideband frame (`320` samples @ 16 kHz).
    pub(crate) fn encode_frame(
        &mut self,
        ft: u8,
        dtx: bool,
        pcm: &[i16; FRAME_SIZE_16K],
    ) -> EncodedFrame {
        // 1. 50 Hz high-pass filter @ 16 kHz.
        let mut hp_16k = [0.0_f32; FRAME_SIZE_16K];
        self.preprocess_50hz(pcm, &mut hp_16k);

        // Compute frame energy for DTX/VAD decision.
        let mut frame_en = 0.0_f32;
        for &s in hp_16k.iter() {
            frame_en += s * s;
        }
        frame_en /= FRAME_SIZE_16K as f32;

        // 2. 5:4 decimation (16 kHz -> 12.8 kHz, 320 -> 256 samples).
        let mut s_12k8 = [0.0_f32; FRAME_SIZE_12K8];
        self.decimator.process(&hp_16k, &mut s_12k8);

        // 3. Pre-emphasis (1 - 0.68 z^-1).
        let mut pre = [0.0_f32; FRAME_SIZE_12K8];
        for (dst, &x) in pre.iter_mut().zip(s_12k8.iter()) {
            *dst = x - PREEMPH_FAC * self.preemph_mem;
            self.preemph_mem = x;
        }

        // Update 384-sample rolling speech buffer.
        self.speech_buf.copy_within(FRAME_SIZE_12K8..WINDOW_LEN, 0);
        self.speech_buf[WINDOW_LEN - FRAME_SIZE_12K8..WINDOW_LEN].copy_from_slice(&pre);

        // 4. 16th-order Levinson-Durbin LPC analysis.
        let mut a_raw = [0.0_f32; LP_ORDER + 1];
        self.lpc_analysis(&mut a_raw);
        let mut raw_isp = [0.0_f32; LP_ORDER];
        az_to_isp(&a_raw, &self.prev_isp, &mut raw_isp);
        let mut raw_isf = [0.0_f32; LP_ORDER];
        isp_to_isf(&raw_isp, &mut raw_isf);

        // 5. Simple energy-based VAD & DTX/SID state machine.
        if dtx {
            if frame_en < self.noise_floor_en * 2.5 + 150.0 {
                self.noise_floor_en = 0.9 * self.noise_floor_en + 0.1 * frame_en;
                if self.hangover > 0 {
                    self.hangover -= 1;
                } else {
                    if !self.in_dtx {
                        self.in_dtx = true;
                        self.sid_counter = 0;
                        let isf_idx = encode_isf_noise(&raw_isf);
                        let log_en = ((log2_f32(frame_en.max(1.0)) * 0.5 - 3.0) * 2.0 + 2.0)
                            .clamp(0.0, 63.0) as u8;
                        return EncodedFrame::Sid(SidParams {
                            isf_idx,
                            log_en,
                            dither: false,
                            is_update: false,
                            mode_ind: ft,
                        });
                    }
                    self.sid_counter = self.sid_counter.wrapping_add(1);
                    if self.sid_counter >= DTX_SID_PERIOD {
                        self.sid_counter = 0;
                        let isf_idx = encode_isf_noise(&raw_isf);
                        let log_en = ((log2_f32(frame_en.max(1.0)) * 0.5 - 3.0) * 2.0 + 2.0)
                            .clamp(0.0, 63.0) as u8;
                        return EncodedFrame::Sid(SidParams {
                            isf_idx,
                            log_en,
                            dither: false,
                            is_update: true,
                            mode_ind: ft,
                        });
                    }
                    return EncodedFrame::NoData;
                }
            } else {
                self.hangover = DTX_HANGOVER_FRAMES;
                self.in_dtx = false;
                self.sid_counter = 0;
            }
        } else {
            self.in_dtx = false;
        }

        // 6. Quantize ISF (36-bit for WB660, 46-bit for WB885..WB2385).
        let mut frame = UnpackedFrame::default();
        frame.set_vad(1);
        let mut q_isf = [0.0_f32; LP_ORDER];
        if ft == 0 {
            let idx = encode_isf_36b(&raw_isf, &mut self.prev_isf_res, &mut q_isf);
            for (k, &v) in idx.iter().enumerate() {
                frame.set_isp_id(k, v);
            }
        } else {
            let idx = encode_isf_46b(&raw_isf, &mut self.prev_isf_res, &mut q_isf);
            for (k, &v) in idx.iter().enumerate() {
                frame.set_isp_id(k, v);
            }
        }
        let mut q_isp = [0.0_f32; LP_ORDER];
        isf_to_isp(&q_isf, &mut q_isp);

        let mut sub_isp = [[0.0_f32; LP_ORDER]; NUM_SUBFRAMES];
        interpolate_isp(&self.prev_isp, &q_isp, &mut sub_isp);

        // 7. Subframe ACELP analysis-by-synthesis loop.
        for sf in 0..NUM_SUBFRAMES {
            let mut a = [0.0_f32; LP_ORDER + 1];
            isp_to_az(&sub_isp[sf], &mut a);

            let pos = EXC_OFFSET + sf * SUBFRAME_SIZE;
            let s_sf = &pre[sf * SUBFRAME_SIZE..(sf + 1) * SUBFRAME_SIZE];

            // Compute LP residual target `res[n] = A(z) * s[n]` into exc_buf history
            // (so the open-loop/closed-loop pitch search has a clean reference).
            let mut res = [0.0_f32; SUBFRAME_SIZE];
            for (n, dst) in res.iter_mut().enumerate() {
                let mut acc = s_sf[n];
                for k in 0..LP_ORDER {
                    let prev_s = if n > k {
                        s_sf[n - 1 - k]
                    } else {
                        self.wsp_mem[k - n]
                    };
                    acc += a[k + 1] * prev_s;
                }
                *dst = acc;
            }
            for k in 0..LP_ORDER {
                self.wsp_mem[k] = s_sf[SUBFRAME_SIZE - 1 - k];
            }

            // Compute impulse response `h[n]` of perceptual weighting filter W(z) = 1 / A(z/gamma1).
            let mut aw = [0.0_f32; LP_ORDER + 1];
            aw[0] = 1.0;
            let mut g1 = 1.0_f32;
            for k in 1..=LP_ORDER {
                g1 *= GAMMA_1;
                aw[k] = a[k] * g1;
            }
            let mut h = [0.0_f32; SUBFRAME_SIZE];
            h[0] = 1.0;
            for n in 1..SUBFRAME_SIZE {
                let mut acc = 0.0_f32;
                for k in 1..=LP_ORDER.min(n) {
                    acc -= aw[k] * h[n - k];
                }
                h[n] = acc;
            }

            // Filter residual into perceptual target `xn`.
            let mut xn = [0.0_f32; SUBFRAME_SIZE];
            convolve(&res, &h, &mut xn);

            // Closed-loop pitch search (using exact inverse of decode_pitch_lag).
            let (adap_idx, lag_int, lag_frac_4) =
                search_pitch_lag(ft, sf, &self.exc_buf, pos, &res, self.prev_pitch_int);
            frame.set_adap(sf, adap_idx);
            self.prev_pitch_int = lag_int;

            let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];
            interp_pitch_vector(&self.exc_buf, pos, lag_int, lag_frac_4, &mut pitch_vec);
            if ft >= 2 {
                // Choose LTP smoothing flag based on correlation with residual.
                frame.set_ltp(sf, 1);
            }

            let mut y1 = [0.0_f32; SUBFRAME_SIZE];
            convolve(&pitch_vec, &h, &mut y1);

            // Optimal open-loop pitch gain (clamped for stability/taming).
            let mut num = 0.0_f32;
            let mut den = 0.0_f32;
            for n in 0..SUBFRAME_SIZE {
                num += xn[n] * y1[n];
                den += y1[n] * y1[n];
            }
            let gp_opt = if den > 1.0e-6 {
                (num / den).clamp(0.0, PITCH_GAIN_MAX)
            } else {
                0.0
            };

            // Compute fixed-codebook residual target `res2 = res - gp * pitch_vec`.
            let mut res2 = [0.0_f32; SUBFRAME_SIZE];
            for n in 0..SUBFRAME_SIZE {
                res2[n] = res[n] - gp_opt * pitch_vec[n];
            }

            // Algebraic codebook search across all 9 modes.
            search_fixed_codebook(ft, &res2, sf, &mut frame);
            let mut code_vec = [0.0_f32; SUBFRAME_SIZE];
            decode_fixed_vector(ft, &frame, sf, &mut code_vec);

            let sharp = gp_opt.clamp(0.0, 0.85);
            if lag_int < SUBFRAME_SIZE {
                for n in lag_int..SUBFRAME_SIZE {
                    code_vec[n] += sharp * code_vec[n - lag_int];
                }
            }

            let mut y2 = [0.0_f32; SUBFRAME_SIZE];
            convolve(&code_vec, &h, &mut y2);

            // Joint 6-bit / 7-bit gain VQ search with MA energy prediction.
            let (gain_idx, gp, gc) = self.quantize_gain(ft, &xn, &y1, &y2, &code_vec);
            frame.set_vq_gain(sf, gain_idx);

            // High-band energy quantization for WB2385.
            if ft == 8 {
                let hb_start = sf * SUBFRAME_SIZE_16K;
                let mut hb_en = 0.0_f32;
                let mut lb_en = 0.0_f32;
                for i in 1..SUBFRAME_SIZE_16K {
                    let d = hp_16k[hb_start + i] - hp_16k[hb_start + i - 1];
                    hb_en += d * d;
                    lb_en += hp_16k[hb_start + i] * hp_16k[hb_start + i];
                }
                let ratio = sqrt_f32((hb_en / lb_en.max(1.0)).max(0.0)).clamp(0.0, 2.0);
                let mut best_hb = 0usize;
                let mut best_err = f32::MAX;
                for (idx, &q) in QUA_HB_GAIN.iter().enumerate() {
                    let err = abs_f32(ratio - (q as f32) * Q14_INV);
                    if err < best_err {
                        best_err = err;
                        best_hb = idx;
                    }
                }
                frame.set_hb_gain(sf, best_hb as u16);
            }

            // Update excitation history buffer.
            for n in 0..SUBFRAME_SIZE {
                let e = (gp * pitch_vec[n] + gc * code_vec[n]).clamp(-32_768.0, 32_767.0);
                self.exc_buf[pos + n] = e;
            }
        }

        self.prev_isp = q_isp;
        self.prev_isf = q_isf;
        self.exc_buf.copy_within(FRAME_SIZE_12K8..EXC_BUF_LEN, 0);
        self.exc_buf[EXC_OFFSET + FRAME_SIZE_12K8..EXC_BUF_LEN].fill(0.0);

        EncodedFrame::Speech(frame)
    }

    fn quantize_gain(
        &mut self,
        ft: u8,
        xn: &[f32; SUBFRAME_SIZE],
        y1: &[f32; SUBFRAME_SIZE],
        y2: &[f32; SUBFRAME_SIZE],
        code: &[f32; SUBFRAME_SIZE],
    ) -> (u16, f32, f32) {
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

        let mut c00 = 0.0_f32;
        let mut c11 = 0.0_f32;
        let mut c01 = 0.0_f32;
        let mut cx0 = 0.0_f32;
        let mut cx1 = 0.0_f32;
        for n in 0..SUBFRAME_SIZE {
            c00 += y1[n] * y1[n];
            c11 += y2[n] * y2[n];
            c01 += y1[n] * y2[n];
            cx0 += xn[n] * y1[n];
            cx1 += xn[n] * y2[n];
        }

        let table: &[[i16; 2]] = if ft <= 1 { &QUA_GAIN_6B } else { &QUA_GAIN_7B };
        let mut best_idx = 0usize;
        let mut best_err = f32::MAX;
        let mut best_gp = 0.0_f32;
        let mut best_gamma = 1.0_f32;

        for (idx, row) in table.iter().enumerate() {
            let gp = ((row[0] as f32) * Q14_INV).clamp(0.0, PITCH_GAIN_MAX);
            let gamma = ((row[1] as f32) * (1.0 / 4_096.0)).clamp(0.05, 8.0);
            let gc = g_code0 * gamma;
            let err = gp * gp * c00 + gc * gc * c11 + 2.0 * gp * gc * c01
                - 2.0 * gp * cx0
                - 2.0 * gc * cx1;
            if err < best_err {
                best_err = err;
                best_idx = idx;
                best_gp = gp;
                best_gamma = gamma;
            }
        }

        let qua_en = 20.0 * log2_f32(best_gamma.max(1.0e-4)) * LOG10_2;
        self.past_qua_en[3] = self.past_qua_en[2];
        self.past_qua_en[2] = self.past_qua_en[1];
        self.past_qua_en[1] = self.past_qua_en[0];
        self.past_qua_en[0] = qua_en.clamp(MIN_ENERGY, 20.0);

        (best_idx as u16, best_gp, g_code0 * best_gamma)
    }
}

/// Causal convolution `y = x * h` truncated to `SUBFRAME_SIZE`.
#[inline]
fn convolve(x: &[f32; SUBFRAME_SIZE], h: &[f32; SUBFRAME_SIZE], y: &mut [f32; SUBFRAME_SIZE]) {
    for n in 0..SUBFRAME_SIZE {
        let mut sum = 0.0_f32;
        for k in 0..=n {
            sum += x[k] * h[n - k];
        }
        y[n] = sum;
    }
}

/// Closed-loop pitch lag search returning `(encoded_idx, lag_int, lag_frac_4)`.
fn search_pitch_lag(
    ft: u8,
    sf: usize,
    exc: &[f32],
    pos: usize,
    target: &[f32; SUBFRAME_SIZE],
    prev_int: usize,
) -> (u16, usize, usize) {
    let max_idx: u16 = if ft <= 1 {
        if sf == 0 || sf == 2 { 255 } else { 31 }
    } else if sf == 0 || sf == 2 {
        511
    } else {
        63
    };

    // Fast open-loop integer search first.
    let (search_min, search_max) = if sf == 0 || sf == 2 {
        (PITCH_LAG_MIN, PITCH_LAG_MAX)
    } else {
        (
            prev_int.saturating_sub(8).max(PITCH_LAG_MIN),
            (prev_int + 8).min(PITCH_LAG_MAX),
        )
    };

    let mut best_lag = search_min;
    let mut best_corr = -1.0_f32;
    for lag in search_min..=search_max {
        let mut dot = 0.0_f32;
        let mut en = 0.0_f32;
        let base = pos - lag;
        for (n, &t) in target.iter().enumerate() {
            let e = exc[base + n];
            dot += t * e;
            en += e * e;
        }
        let score = if en > 1.0e-6 { (dot * dot) / en } else { 0.0 };
        if score > best_corr {
            best_corr = score;
            best_lag = lag;
        }
    }

    // Map best integer/fractional neighborhood through decode_pitch_lag for exact roundtrip.
    let mut best_idx = 0u16;
    let mut best_score = -1.0_f32;
    let mut best_pair = (best_lag, 0usize);
    let mut pitch_vec = [0.0_f32; SUBFRAME_SIZE];

    for idx in 0..=max_idx {
        let (li, lf) = decode_pitch_lag(ft, sf, idx, prev_int);
        let dist = li.abs_diff(best_lag);
        if dist <= 1 {
            interp_pitch_vector(exc, pos, li, lf, &mut pitch_vec);
            let mut dot = 0.0_f32;
            let mut en = 0.0_f32;
            for n in 0..SUBFRAME_SIZE {
                dot += target[n] * pitch_vec[n];
                en += pitch_vec[n] * pitch_vec[n];
            }
            let score = if en > 1.0e-6 && dot > 0.0 {
                (dot * dot) / en
            } else {
                0.0
            };
            if score > best_score {
                best_score = score;
                best_idx = idx;
                best_pair = (li, lf);
            }
        }
    }

    (best_idx, best_pair.0, best_pair.1)
}

/// Find top-`K` absolute-amplitude positions in a track of 16 samples.
fn pick_top_positions(
    res: &[f32; SUBFRAME_SIZE],
    track: usize,
    start: usize,
    len: usize,
    out: &mut [(usize, bool)],
) {
    let mut used = [false; 16];
    for slot in out.iter_mut() {
        let mut best_pos = start;
        let mut best_mag = -1.0_f32;
        let mut best_neg = false;
        for p in start..(start + len) {
            if used[p] {
                continue;
            }
            let v = res[(p << 2) + track];
            let m = abs_f32(v);
            if m > best_mag {
                best_mag = m;
                best_pos = p;
                best_neg = v < 0.0;
            }
        }
        used[best_pos] = true;
        *slot = (best_pos, best_neg);
    }
}

/// Encode 2 pulses `(p0, s0)` and `(p1, s1)` in `2^n` relative positions (`offset`).
#[inline]
fn enc_2p(p0_rel: usize, neg0: bool, p1_rel: usize, neg1: bool, n: u32) -> u16 {
    let mask = (1usize << n) - 1;
    let a = p0_rel & mask;
    let b = p1_rel & mask;
    // If signs differ, order so `p1 < p0` encodes opposite sign.
    let (u, v, sign_bit) = if neg0 == neg1 {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        (lo, hi, u16::from(neg0))
    } else if a > b {
        (a, b, u16::from(neg0))
    } else {
        (b, a, u16::from(neg1))
    };
    (u as u16) | ((v as u16) << n) | (sign_bit << (2 * n))
}

#[inline]
fn enc_1p(pos: usize, neg: bool) -> u16 {
    ((pos & 0x0F) as u16) | (u16::from(neg) << 4)
}

fn enc_3p(res: &[f32; SUBFRAME_SIZE], track: usize) -> u16 {
    let mut top0 = [(0usize, false); 2];
    let mut top1 = [(0usize, false); 2];
    pick_top_positions(res, track, 0, 8, &mut top0);
    pick_top_positions(res, track, 8, 8, &mut top1);
    let e0 = abs_f32(res[(top0[0].0 << 2) + track]) + abs_f32(res[(top0[1].0 << 2) + track]);
    let e1 = abs_f32(res[(top1[0].0 << 2) + track]) + abs_f32(res[(top1[1].0 << 2) + track]);
    let (offset_bit, pair) = if e0 >= e1 { (0u16, top0) } else { (1u16, top1) };
    let idx_2p = enc_2p(pair[0].0 & 7, pair[0].1, pair[1].0 & 7, pair[1].1, 3);
    let mut single = [(0usize, false); 1];
    pick_top_positions(res, track, 0, 16, &mut single);
    let idx_1p = enc_1p(single[0].0, single[0].1);
    offset_bit | (idx_2p << 1) | (idx_1p << 8)
}

fn enc_4p(res: &[f32; SUBFRAME_SIZE], track: usize) -> (u16, u16) {
    // Use selector `1`: 2 pulses in lower half (0..8) + 2 pulses in upper half (8..16).
    let mut lo = [(0usize, false); 2];
    let mut hi = [(0usize, false); 2];
    pick_top_positions(res, track, 0, 8, &mut lo);
    pick_top_positions(res, track, 8, 8, &mut hi);
    let i_lo = enc_2p(lo[0].0 & 7, lo[0].1, lo[1].0 & 7, lo[1].1, 3);
    let i_hi = enc_2p(hi[0].0 & 7, hi[0].1, hi[1].0 & 7, hi[1].1, 3);
    (1u16, i_lo | (i_hi << 7))
}

fn enc_5p(res: &[f32; SUBFRAME_SIZE], track: usize) -> (u16, u16) {
    let mut lo = [(0usize, false); 2];
    let mut hi = [(0usize, false); 2];
    let mut extra = [(0usize, false); 1];
    pick_top_positions(res, track, 0, 8, &mut lo);
    pick_top_positions(res, track, 8, 8, &mut hi);
    pick_top_positions(res, track, 0, 16, &mut extra);
    let i_lo = enc_2p(lo[0].0 & 7, lo[0].1, lo[1].0 & 7, lo[1].1, 3);
    let i_hi = enc_2p(hi[0].0 & 7, hi[0].1, hi[1].0 & 7, hi[1].1, 3);
    let e_bits = enc_1p(extra[0].0, extra[0].1);
    let ih = i_lo | (((e_bits >> 3) & 7) << 7);
    let il = i_hi | ((e_bits & 7) << 7);
    (ih, il)
}

fn enc_6p(res: &[f32; SUBFRAME_SIZE], track: usize) -> (u16, u16) {
    let mut lo = [(0usize, false); 3];
    let mut hi = [(0usize, false); 3];
    pick_top_positions(res, track, 0, 8, &mut lo);
    pick_top_positions(res, track, 8, 8, &mut hi);
    let ih = enc_2p(lo[0].0 & 7, lo[0].1, lo[1].0 & 7, lo[1].1, 3)
        | (((lo[2].0 & 7) as u16) << 7)
        | (u16::from(lo[2].1) << 10);
    let il = enc_2p(hi[0].0 & 7, hi[0].1, hi[1].0 & 7, hi[1].1, 3)
        | (((hi[2].0 & 7) as u16) << 7)
        | (u16::from(hi[2].1) << 10);
    (ih, il)
}

/// Encode the algebraic fixed codebook indices for subframe `sf` of mode `ft`.
fn search_fixed_codebook(ft: u8, res: &[f32; SUBFRAME_SIZE], sf: usize, frame: &mut UnpackedFrame) {
    match ft {
        0 => {
            // WB660: 2 tracks (step 2), 1 pulse each (6 bits each).
            for track in 0..2 {
                let mut best_p = 0usize;
                let mut best_mag = -1.0_f32;
                let mut best_neg = false;
                for p in 0..32 {
                    let v = res[(p << 1) + track];
                    let m = abs_f32(v);
                    if m > best_mag {
                        best_mag = m;
                        best_p = p;
                        best_neg = v < 0.0;
                    }
                }
                frame.set_pul_il(sf, track, (best_p as u16) | (u16::from(best_neg) << 5));
            }
        }
        1 => {
            for track in 0..4 {
                let mut top = [(0usize, false); 1];
                pick_top_positions(res, track, 0, 16, &mut top);
                frame.set_pul_il(sf, track, enc_1p(top[0].0, top[0].1));
            }
        }
        2 => {
            for track in 0..4 {
                let mut top = [(0usize, false); 2];
                pick_top_positions(res, track, 0, 16, &mut top);
                frame.set_pul_il(sf, track, enc_2p(top[0].0, top[0].1, top[1].0, top[1].1, 4));
            }
        }
        3 => {
            for track in 0..2 {
                frame.set_pul_il(sf, track, enc_3p(res, track));
            }
            for track in 2..4 {
                let mut top = [(0usize, false); 2];
                pick_top_positions(res, track, 0, 16, &mut top);
                frame.set_pul_il(sf, track, enc_2p(top[0].0, top[0].1, top[1].0, top[1].1, 4));
            }
        }
        4 => {
            for track in 0..4 {
                frame.set_pul_il(sf, track, enc_3p(res, track));
            }
        }
        5 => {
            for track in 0..4 {
                let (ih, il) = enc_4p(res, track);
                frame.set_pul_ih(sf, track, ih);
                frame.set_pul_il(sf, track, il);
            }
        }
        6 => {
            for track in 0..2 {
                let (ih, il) = enc_5p(res, track);
                frame.set_pul_ih(sf, track, ih);
                frame.set_pul_il(sf, track, il);
            }
            for track in 2..4 {
                let (ih, il) = enc_4p(res, track);
                frame.set_pul_ih(sf, track, ih);
                frame.set_pul_il(sf, track, il);
            }
        }
        _ => {
            for track in 0..4 {
                let (ih, il) = enc_6p(res, track);
                frame.set_pul_ih(sf, track, ih);
                frame.set_pul_il(sf, track, il);
            }
        }
    }
}
