//! Core ITU-T G.729A/AB CS-ACELP encoder with Annex B VAD/DTX/SID generation.

use crate::fixed_ops::{
    add, extract_h, l_add, l_mac, l_mult, l_shl, log2, pow2, round_s, shl, shr,
};
use crate::g729::bitstream::{G729FrameParams, G729SidParams};
use crate::g729::lpc::{L_WINDOW, PreProcessFilter, az_to_lsp, compute_lpc, lsp_quant, lsp_to_lsf};
use crate::g729::lsp::{int_lpc, lsf_to_lsp};
use crate::g729::tables::{
    FREQ_PREV_RESET, GBK1, GBK2, INTER_3, INTER_3L, L_FRAME, L_INTER10, L_SUBFR, M, MA_NP, MAP1,
    MAP2, MEAN_ENER_Q10, PIT_MAX, PIT_MIN, PRED, UP_SAMP,
};

const EXC_BUF_LEN: usize = PIT_MAX as usize + L_INTER10 + L_FRAME;
const EXC_BASE: usize = PIT_MAX as usize + L_INTER10;
const WSP_BUF_LEN: usize = PIT_MAX as usize + L_FRAME;
const WSP_BASE: usize = PIT_MAX as usize;
const SPEECH_CUR: usize = 120; // 120 past + 80 current + 40 lookahead = 240
const SHARP_MIN: i16 = 3277; // 0.2 in Q14
const SHARP_MAX: i16 = 13017; // 0.7945 in Q14
const INITIAL_PAST_QUA_EN: i16 = -2381; // -14.0 dB in log2 Q10 units
const HANGOVER_FRAMES: u8 = 5;
const SID_UPDATE_INTERVAL: u8 = 8;
/// Minimum per-sample mean energy (in `log2` Q10) considered eligible as active speech.
const MIN_SPEECH_EN_Q10: i32 = 4096; // mean sample^2 > 16 (~-66 dBov)

/// Powers of perceptual weighting factor `gamma1 = 0.75` for orders `0..=M`.
const GAMMA1_POW: [f64; M + 1] = {
    let mut p = [1.0_f64; M + 1];
    let mut i = 1usize;
    while i <= M {
        p[i] = p[i - 1] * 0.75;
        i += 1;
    }
    p
};

/// Result of encoding a single 10 ms (80-sample) G.729 frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodedFrame {
    /// Active 80-bit (10-byte) speech frame.
    Speech([u8; 10]),
    /// Annex B 15-bit (2-byte padded) SID update frame.
    Sid([u8; 2]),
    /// Annex B untransmitted DTX frame (0 bytes).
    Untransmitted,
}

/// Internal fixed-point / `no_std` state for one ITU-T G.729A/AB encoder.
pub struct G729EncCore {
    pre_hpf: PreProcessFilter,
    speech_buf: [i16; L_WINDOW],
    old_exc: [i16; EXC_BUF_LEN],
    old_wsp: [f64; WSP_BUF_LEN],
    mem_wsp: [f64; M],
    mem_w0: [f64; M],
    lsp_old: [i16; M],
    freq_prev: [[i16; M]; MA_NP],
    past_qua_en: [i16; 4],
    sharp: i16,
    old_t0: i16,
    // Annex B VAD / DTX state
    hangover: u8,
    dtx_frames: u8,
    noise_en_q10: i32,
    bg_lsf: [i16; M],
    last_sid_gain: u8,
    seed: u32,
}

impl Default for G729EncCore {
    fn default() -> Self {
        Self::new()
    }
}

impl G729EncCore {
    /// Create a freshly initialized G.729A/AB encoder core.
    #[must_use]
    pub fn new() -> Self {
        let mut core = Self {
            pre_hpf: PreProcessFilter::new(),
            speech_buf: [0; L_WINDOW],
            old_exc: [0; EXC_BUF_LEN],
            old_wsp: [0.0; WSP_BUF_LEN],
            mem_wsp: [0.0; M],
            mem_w0: [0.0; M],
            lsp_old: [0; M],
            freq_prev: [FREQ_PREV_RESET; MA_NP],
            past_qua_en: [INITIAL_PAST_QUA_EN; 4],
            sharp: SHARP_MIN,
            old_t0: 60,
            hangover: HANGOVER_FRAMES,
            dtx_frames: 0,
            noise_en_q10: 0,
            bg_lsf: FREQ_PREV_RESET,
            last_sid_gain: 0,
            seed: 21_845,
        };
        lsf_to_lsp(&FREQ_PREV_RESET, &mut core.lsp_old);
        core
    }

    /// Reset all encoder analysis buffers, filter memories, and VAD/DTX state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Encode one 10 ms (`80`-sample) frame of 8 kHz `i16` PCM.
    pub fn encode_frame(&mut self, pcm: &[i16; L_FRAME], annexb: bool) -> EncodedFrame {
        let mut pre = [0i16; L_FRAME];
        self.pre_hpf.process(pcm, &mut pre);

        // Shift analysis window left by one frame and append newly preprocessed samples.
        self.speech_buf.copy_within(L_FRAME..L_WINDOW, 0);
        self.speech_buf[L_WINDOW - L_FRAME..].copy_from_slice(&pre);

        // LPC analysis over the 240-sample asymmetric window (120 past + 80 cur + 40 lookahead).
        let mut az = [0i16; M + 1];
        compute_lpc(&self.speech_buf, &mut az);

        let mut lsp_new = [0i16; M];
        az_to_lsp(&az, &self.lsp_old, &mut lsp_new);

        let mut lsf_new = [0i16; M];
        lsp_to_lsf(&lsp_new, &mut lsf_new);

        // Annex B VAD decision (computed before speech/DTX branching).
        let frame_en_q10 = compute_frame_energy_q10(&pre);
        let is_speech = if annexb {
            self.update_vad(frame_en_q10, &lsf_new)
        } else {
            true
        };

        if !is_speech {
            self.lsp_old = lsp_new;
            let emit_sid = self.dtx_frames == 0 || self.dtx_frames >= SID_UPDATE_INTERVAL;
            let sid_gain = quant_sid_gain(self.noise_en_q10);
            let gain_changed = sid_gain.abs_diff(self.last_sid_gain) >= 3;

            // Keep excitation history drifting with low-level comfort noise.
            let mut exc_cng = [0i16; L_FRAME];
            let amp = sid_gain_amp(sid_gain);
            for s in &mut exc_cng {
                let n = self.next_rand() as i32;
                *s = ((n * amp as i32) >> 15) as i16;
            }
            self.old_exc.copy_within(L_FRAME..EXC_BUF_LEN, 0);
            self.old_exc[EXC_BUF_LEN - L_FRAME..].copy_from_slice(&exc_cng);
            self.old_wsp.copy_within(L_FRAME..WSP_BUF_LEN, 0);
            for s in &mut self.old_wsp[WSP_BASE..] {
                *s = 0.0;
            }
            self.mem_w0.fill(0.0);
            self.mem_wsp.fill(0.0);

            if emit_sid || gain_changed {
                self.dtx_frames = 1;
                self.last_sid_gain = sid_gain;
                let sid = build_sid_params(&self.bg_lsf, sid_gain);
                return EncodedFrame::Sid(sid.pack());
            }
            self.dtx_frames = self.dtx_frames.saturating_add(1);
            return EncodedFrame::Untransmitted;
        }

        self.dtx_frames = 0;

        // Quantize LSPs using 2-stage MA predictive VQ matching `lsp_dequant`.
        let mut lsf_q = [0i16; M];
        let mut lsp_q = [0i16; M];
        let (l0, l1, l2, l3) = lsp_quant(&lsf_new, &mut self.freq_prev, &mut lsf_q, &mut lsp_q);

        // Interpolate quantized LP coefficients for subframes 1 and 2.
        let mut a_t = [0i16; 2 * (M + 1)];
        int_lpc(&self.lsp_old, &lsp_q, &mut a_t);
        self.lsp_old = lsp_q;

        // Compute perceptually weighted speech wsp = (Aq(z) / Aq(z / 0.75)) * speech.
        self.old_wsp.copy_within(L_FRAME..WSP_BUF_LEN, 0);
        for sf in 0..2 {
            let aq = &a_t[sf * (M + 1)..(sf + 1) * (M + 1)];
            let mut ap = [0.0_f64; M + 1];
            compute_weighted_lp(aq, &mut ap);
            let s_start = SPEECH_CUR + sf * L_SUBFR;
            for i in 0..L_SUBFR {
                let mut res = self.speech_buf[s_start + i] as f64;
                for (k, &ak) in aq[1..].iter().enumerate() {
                    res += (ak as f64)
                        * (1.0 / 4096.0)
                        * (self.speech_buf[s_start + i - (k + 1)] as f64);
                }
                let mut y = res;
                for k in 0..M {
                    y -= ap[k + 1] * self.mem_wsp[k];
                }
                for k in (1..M).rev() {
                    self.mem_wsp[k] = self.mem_wsp[k - 1];
                }
                self.mem_wsp[0] = y;
                self.old_wsp[WSP_BASE + sf * L_SUBFR + i] = y;
            }
        }

        // Open-loop pitch estimation over weighted speech.
        let t_op = pitch_ol(&self.old_wsp);

        let mut params = G729FrameParams {
            l0,
            l1,
            l2,
            l3,
            ..G729FrameParams::default()
        };

        let mut t0_sf1 = self.old_t0;
        for sf in 0..2 {
            let exc_offset = EXC_BASE + sf * L_SUBFR;
            let s_start = SPEECH_CUR + sf * L_SUBFR;
            let aq = &a_t[sf * (M + 1)..(sf + 1) * (M + 1)];
            let mut ap = [0.0_f64; M + 1];
            compute_weighted_lp(aq, &mut ap);

            // LP residual for the current subframe.
            let mut res = [0.0_f64; L_SUBFR];
            for (i, r) in res.iter_mut().enumerate() {
                let mut acc = self.speech_buf[s_start + i] as f64;
                for (k, &ak) in aq[1..].iter().enumerate() {
                    acc += (ak as f64)
                        * (1.0 / 4096.0)
                        * (self.speech_buf[s_start + i - (k + 1)] as f64);
                }
                *r = acc;
            }

            // Impulse response h[0..40] of 1 / Aq(z / 0.75).
            let mut h = [0.0_f64; L_SUBFR];
            compute_impulse_response(&ap, &mut h);

            // Target signal xn[0..40]: filter LP residual through 1 / Aq(z / 0.75) with mem_w0.
            let mut xn = [0.0_f64; L_SUBFR];
            filter_all_pole(&ap, &res, &self.mem_w0, &mut xn);

            // Closed-loop fractional pitch search.
            let (t0, t0_frac) = if sf == 0 {
                let (lag, frac) = pitch_fr3_sf1(&self.old_exc, exc_offset, &xn, &h, t_op);
                let p1 = encode_pitch_sf1(lag, frac);
                params.p1 = p1;
                params.p0 = G729FrameParams::expected_p0(p1);
                t0_sf1 = lag;
                self.old_t0 = lag;
                (lag, frac)
            } else {
                let (lag, frac) = pitch_fr3_sf2(&self.old_exc, exc_offset, &xn, &h, t0_sf1);
                params.p2 = encode_pitch_sf2(lag, frac, t0_sf1);
                self.old_t0 = lag;
                (lag, frac)
            };

            // Exact adaptive codebook vector matching decoder's `pred_lt_3`.
            pred_lt_3(&mut self.old_exc, exc_offset, t0, t0_frac);

            // Filtered adaptive codebook vector y1 = exc_adapt * h.
            let mut y1 = [0.0_f64; L_SUBFR];
            convolve_exc(&self.old_exc[exc_offset..exc_offset + L_SUBFR], &h, &mut y1);

            // Optimal pitch gain for fixed-codebook target.
            let mut xy1 = 0.0_f64;
            let mut yy1 = 0.0_f64;
            for i in 0..L_SUBFR {
                xy1 += xn[i] * y1[i];
                yy1 += y1[i] * y1[i];
            }
            let gp_opt = if yy1 > 1e-6 {
                (xy1 / yy1).clamp(0.0, 1.2)
            } else {
                0.0
            };

            // Fixed-codebook target signal xn2 = xn - gp_opt * y1.
            let mut xn2 = [0.0_f64; L_SUBFR];
            for i in 0..L_SUBFR {
                xn2[i] = xn[i] - gp_opt * y1[i];
            }

            // Sharpen impulse response for pitch-period enhancement matching decoder.
            let mut h_sharp = h;
            let sharp_f = (self.sharp as f64) * (1.0 / 16_384.0);
            let lag_u = t0.max(1) as usize;
            if lag_u < L_SUBFR {
                for i in lag_u..L_SUBFR {
                    h_sharp[i] += sharp_f * h_sharp[i - lag_u];
                }
            }

            // Annex A fast 4-pulse algebraic codebook search.
            let (c_idx, s_idx) = acelp_search(&xn2, &h_sharp);

            // Reconstruct exact fixed codebook vector matching decoder.
            let mut code = [0i16; L_SUBFR];
            decod_acep(c_idx, s_idx, &mut code);
            pitch_sharp(&mut code, t0, self.sharp);

            // Filtered fixed codebook vector y2 = (code / 8192) * h.
            let mut code_f = [0.0_f64; L_SUBFR];
            for (dst, &c) in code_f.iter_mut().zip(&code) {
                *dst = (c as f64) * (1.0 / 8192.0);
            }
            let mut y2 = [0.0_f64; L_SUBFR];
            convolve_exc(&code_f, &h, &mut y2);

            // 2-stage gain VQ minimizing ||xn - gp * y1 - gc * y2||^2.
            let (ga, gb, gp_q14, gc_q0) = quant_gain(&xn, &y1, &y2, &code, &mut self.past_qua_en);
            if sf == 0 {
                params.c1 = c_idx;
                params.s1 = s_idx;
                params.ga1 = ga;
                params.gb1 = gb;
            } else {
                params.c2 = c_idx;
                params.s2 = s_idx;
                params.ga2 = ga;
                params.gb2 = gb;
            }

            self.sharp = gp_q14.clamp(SHARP_MIN, SHARP_MAX);

            // Form exact quantized excitation matching decoder.
            let mut err_exc = [0.0_f64; L_SUBFR];
            for i in 0..L_SUBFR {
                let adapt = l_mult(self.old_exc[exc_offset + i], gp_q14);
                let fixed = l_mult(code[i], gc_q0);
                let total = l_add(l_shl(adapt, 1), l_shl(fixed, 2));
                let q_exc = round_s(total);
                self.old_exc[exc_offset + i] = q_exc;
                err_exc[i] = res[i] - (q_exc as f64);
            }

            // Update weighting filter error memory mem_w0 via 1 / Aq(z / 0.75).
            let mut w_err = [0.0_f64; L_SUBFR];
            filter_all_pole(&ap, &err_exc, &self.mem_w0, &mut w_err);
            for k in 0..M {
                self.mem_w0[k] = w_err[L_SUBFR - 1 - k];
            }
        }

        // Shift excitation history left by one frame.
        self.old_exc.copy_within(L_FRAME..EXC_BUF_LEN, 0);

        EncodedFrame::Speech(params.pack())
    }

    fn update_vad(&mut self, frame_en_q10: i32, lsf: &[i16; M]) -> bool {
        // Initialize background floor on the first quiet frame.
        if self.noise_en_q10 == 0 && frame_en_q10 > 0 {
            self.noise_en_q10 = frame_en_q10;
            self.bg_lsf = *lsf;
        }

        let mut spec_diff = 0i32;
        for (&cur, &bg) in lsf.iter().zip(&self.bg_lsf) {
            let d = (cur as i32) - (bg as i32);
            spec_diff += d.abs();
        }

        let loud_enough = frame_en_q10 > MIN_SPEECH_EN_Q10;
        let above_floor = frame_en_q10 > self.noise_en_q10 + 1024; // ~3 dB margin
        let spectral_change = spec_diff > 2800 && frame_en_q10 > self.noise_en_q10 + 340;
        let raw_active = loud_enough && (above_floor || spectral_change);

        if raw_active {
            self.hangover = HANGOVER_FRAMES;
            true
        } else {
            // Adapt noise floor and background LSF slowly during inactive frames.
            if self.noise_en_q10 == 0 || frame_en_q10 < self.noise_en_q10 {
                self.noise_en_q10 = (self.noise_en_q10 * 3 + frame_en_q10) / 4;
            } else {
                self.noise_en_q10 = (self.noise_en_q10 * 15 + frame_en_q10) / 16;
            }
            for (bg, &cur) in self.bg_lsf.iter_mut().zip(lsf) {
                *bg = (((*bg as i32) * 7 + (cur as i32)) >> 3) as i16;
            }

            if self.hangover > 0 {
                self.hangover -= 1;
                true
            } else {
                false
            }
        }
    }

    #[inline]
    fn next_rand(&mut self) -> i16 {
        self.seed = self.seed.wrapping_mul(31_821).wrapping_add(13_849);
        (self.seed >> 16) as i16
    }
}

#[inline]
fn compute_weighted_lp(aq: &[i16], ap: &mut [f64; M + 1]) {
    ap[0] = 1.0;
    for i in 1..=M {
        ap[i] = (aq[i] as f64) * (1.0 / 4096.0) * GAMMA1_POW[i];
    }
}

#[inline]
fn compute_impulse_response(ap: &[f64; M + 1], h: &mut [f64; L_SUBFR]) {
    h[0] = 1.0;
    for i in 1..L_SUBFR {
        let mut s = 0.0_f64;
        let limit = i.min(M);
        for k in 1..=limit {
            s -= ap[k] * h[i - k];
        }
        h[i] = s;
    }
}

#[inline]
fn filter_all_pole(ap: &[f64; M + 1], inp: &[f64], mem: &[f64; M], out: &mut [f64; L_SUBFR]) {
    let mut state = *mem;
    for (&x, dst) in inp.iter().zip(out.iter_mut()) {
        let mut y = x;
        for (k, &s) in state.iter().enumerate() {
            y -= ap[k + 1] * s;
        }
        for k in (1..M).rev() {
            state[k] = state[k - 1];
        }
        state[0] = y;
        *dst = y;
    }
}

#[inline]
fn convolve_exc(exc: &[impl Copy + Into<f64>], h: &[f64; L_SUBFR], out: &mut [f64; L_SUBFR]) {
    for (n, dst) in out.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for (k, &ek) in exc[..=n].iter().enumerate() {
            s += ek.into() * h[n - k];
        }
        *dst = s;
    }
}

/// Fast `no_std` inverse square root using 4 Newton-Raphson iterations.
#[inline]
fn inv_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let mut y = 1.0 / x;
    // Scale initial guess via integer exponent adjustment.
    let bits = x.to_bits();
    let half_bits = 0x5FE6_EB50_C7B5_37A9_u64.wrapping_sub(bits >> 1);
    let est = f64::from_bits(half_bits);
    if est.is_finite() && est > 0.0 {
        y = est;
    }
    for _ in 0..4 {
        y = 0.5 * y * (3.0 - x * y * y);
    }
    y
}

fn pitch_ol(wsp: &[f64; WSP_BUF_LEN]) -> i16 {
    let cur = &wsp[WSP_BASE..WSP_BASE + L_FRAME];
    let search_range = |lo: usize, hi: usize| -> (i16, f64) {
        let mut best_lag = lo as i16;
        let mut best_score = -1.0_f64;
        for lag in lo..=hi {
            let mut corr = 0.0_f64;
            let mut ener = 1e-6_f64;
            let mut i = 0usize;
            while i < L_FRAME {
                let p = wsp[WSP_BASE + i - lag];
                corr += cur[i] * p;
                ener += p * p;
                i += 2;
            }
            let score = if corr > 0.0 {
                corr * inv_sqrt_f64(ener)
            } else {
                0.0
            };
            if score > best_score {
                best_score = score;
                best_lag = lag as i16;
            }
        }
        (best_lag, best_score)
    };

    let (t1, max1) = search_range(PIT_MIN as usize, 39);
    let (t2, max2) = search_range(40, 79);
    let (t3, max3) = search_range(80, PIT_MAX as usize);

    let mut t_opt = t3;
    let mut max_opt = max3;
    if max2 >= 0.85 * max_opt {
        t_opt = t2;
        max_opt = max2;
    }
    if max1 >= 0.85 * max_opt {
        t_opt = t1;
    }
    t_opt
}

/// Interpolate the excitation buffer at `offset - lag + frac / 3` using `INTER_3`.
#[inline]
fn interp_exc_3(exc: &[i16; EXC_BUF_LEN], pos: usize, frac: i16) -> f64 {
    let mut p = pos;
    let mut f = -frac;
    if f < 0 {
        f += UP_SAMP as i16;
        p = p.saturating_add(1);
    }
    let f_u = (f as usize) % UP_SAMP;
    let mut s = 0.0_f64;
    for k in 0..4usize {
        let idx_f = f_u + k * UP_SAMP;
        let idx_r = (UP_SAMP - f_u) + k * UP_SAMP;
        if idx_f < INTER_3.len() && p >= k {
            s += (exc[p - k] as f64) * (INTER_3[idx_f] as f64);
        }
        if idx_r < INTER_3.len() && p + 1 + k < exc.len() {
            s += (exc[p + 1 + k] as f64) * (INTER_3[idx_r] as f64);
        }
    }
    s * (1.0 / 32_768.0)
}

fn search_pitch_range(
    exc: &[i16; EXC_BUF_LEN],
    offset: usize,
    xn: &[f64; L_SUBFR],
    h: &[f64; L_SUBFR],
    t_min: i16,
    t_max: i16,
    allow_frac_above_85: bool,
) -> (i16, i16) {
    // Backward-filtered target dn[j] = sum_{n=j..L_SUBFR} xn[n] * h[n - j].
    let mut dn = [0.0_f64; L_SUBFR];
    for (j, d) in dn.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for n in j..L_SUBFR {
            s += xn[n] * h[n - j];
        }
        *d = s;
    }

    let mut best_lag = t_min;
    let mut best_score = -1.0_f64;
    for lag in t_min..=t_max {
        let lag_u = lag as usize;
        let mut corr = 0.0_f64;
        let mut ener = 1e-6_f64;
        for j in 0..L_SUBFR {
            let e = exc[offset + j - lag_u] as f64;
            corr += dn[j] * e;
            ener += e * e;
        }
        let score = if corr > 0.0 { corr * corr / ener } else { 0.0 };
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }

    if !allow_frac_above_85 && best_lag > 85 {
        return (best_lag, 0);
    }

    // Refine with 1/3-sample fractional offsets around `best_lag`.
    let mut best_frac = 0i16;
    let mut best_f_score = -1.0_f64;
    let lag_u = best_lag as usize;
    let fracs: [i16; 3] = if best_lag == 85 && !allow_frac_above_85 {
        [-1, 0, 0]
    } else {
        [-1, 0, 1]
    };

    for &frac in &fracs {
        let mut corr = 0.0_f64;
        let mut ener = 1e-6_f64;
        for (j, &dn_j) in dn.iter().enumerate().take(L_SUBFR) {
            let e = interp_exc_3(exc, (offset + j).saturating_sub(lag_u), frac);
            corr += dn_j * e;
            ener += e * e;
        }
        let score = if corr > 0.0 { corr * corr / ener } else { 0.0 };
        if score > best_f_score {
            best_f_score = score;
            best_frac = frac;
        }
    }

    (best_lag, best_frac)
}

fn pitch_fr3_sf1(
    exc: &[i16; EXC_BUF_LEN],
    offset: usize,
    xn: &[f64; L_SUBFR],
    h: &[f64; L_SUBFR],
    t_op: i16,
) -> (i16, i16) {
    let t_min = (t_op - 3).clamp(PIT_MIN, PIT_MAX);
    let t_max = (t_op + 3).clamp(PIT_MIN, PIT_MAX);
    search_pitch_range(exc, offset, xn, h, t_min, t_max, false)
}

fn pitch_fr3_sf2(
    exc: &[i16; EXC_BUF_LEN],
    offset: usize,
    xn: &[f64; L_SUBFR],
    h: &[f64; L_SUBFR],
    t0_sf1: i16,
) -> (i16, i16) {
    let t0_min = (t0_sf1 - 5).clamp(PIT_MIN, PIT_MAX - 9);
    let t0_max = (t0_min + 9).min(PIT_MAX);
    let (lag, frac) = search_pitch_range(exc, offset, xn, h, t0_min, t0_max, true);
    (lag, frac)
}

#[inline]
fn encode_pitch_sf1(t0: i16, frac: i16) -> u8 {
    let lag = t0.clamp(PIT_MIN, PIT_MAX);
    if lag > 85 {
        (lag + 112) as u8
    } else {
        let f = frac.clamp(-1, 1);
        let idx = (lag * 3 - 58 + f).clamp(0, 197);
        idx as u8
    }
}

#[inline]
fn encode_pitch_sf2(t0: i16, frac: i16, t0_sf1: i16) -> u8 {
    let t0_min = (t0_sf1 - 5).clamp(PIT_MIN, PIT_MAX - 9);
    let idx = ((t0 - t0_min) * 3 + frac + 2).clamp(0, 31);
    idx as u8
}

/// Adaptive codebook prediction matching the decoder's `INTER_3L` filter.
fn pred_lt_3(exc: &mut [i16; EXC_BUF_LEN], offset: usize, t0: i16, frac: i16) {
    let mut t = t0 as usize;
    let mut f = -frac;
    if f < 0 {
        f += UP_SAMP as i16;
        t = t.saturating_add(1);
    }
    let f_u = (f as usize) % UP_SAMP;

    for j in 0..L_SUBFR {
        let pos = (offset + j).saturating_sub(t);
        let mut s = 0i32;
        for k in 0..L_INTER10 {
            let idx_f = f_u + k * UP_SAMP;
            let idx_r = (UP_SAMP - f_u) + k * UP_SAMP;
            if idx_f < INTER_3L.len() && pos >= k {
                s = l_mac(s, exc[pos - k], INTER_3L[idx_f]);
            }
            if idx_r < INTER_3L.len() && pos + 1 + k < offset + j {
                s = l_mac(s, exc[pos + 1 + k], INTER_3L[idx_r]);
            }
        }
        exc[offset + j] = round_s(s);
    }
}

/// Annex A fast 4-pulse algebraic codebook search matching `decod_acep`.
fn acelp_search(xn2: &[f64; L_SUBFR], h: &[f64; L_SUBFR]) -> (u16, u8) {
    // Backward-filtered target dn[i] = sum_{n=i..L_SUBFR} xn2[n] * h[n - i].
    let mut dn = [0.0_f64; L_SUBFR];
    for (i, d) in dn.iter_mut().enumerate() {
        let mut s = 0.0_f64;
        for n in i..L_SUBFR {
            s += xn2[n] * h[n - i];
        }
        *d = s;
    }

    // Correlation matrix rr[i][j] = sum_{n=max(i,j)..L_SUBFR} h[n - i] * h[n - j].
    let mut rr = [[0.0_f64; L_SUBFR]; L_SUBFR];
    for i in 0..L_SUBFR {
        for j in i..L_SUBFR {
            let mut s = 0.0_f64;
            for n in j..L_SUBFR {
                s += h[n - i] * h[n - j];
            }
            rr[i][j] = s;
            rr[j][i] = s;
        }
    }

    // Pre-assign signs from backward-filtered target and fold into dn/rr.
    let mut sign = [1.0_f64; L_SUBFR];
    let mut dn_s = [0.0_f64; L_SUBFR];
    for i in 0..L_SUBFR {
        if dn[i] < 0.0 {
            sign[i] = -1.0;
            dn_s[i] = -dn[i];
        } else {
            sign[i] = 1.0;
            dn_s[i] = dn[i];
        }
    }

    let mut rr_s = [[0.0_f64; L_SUBFR]; L_SUBFR];
    for i in 0..L_SUBFR {
        for j in 0..L_SUBFR {
            rr_s[i][j] = rr[i][j] * sign[i] * sign[j];
        }
    }

    // Track 0: 5k, Track 1: 5k+1, Track 2: 5k+2, Track 3: 5k+3 and 5k+4.
    let mut best_num = -1.0_f64;
    let mut best_den = 1.0_f64;
    let mut best_m = [0usize, 1, 2, 3];

    // Precompute average threshold for fast pruning of Track 0/1 pairs.
    let mut max_t0 = 0.0_f64;
    let mut avg_t0 = 0.0_f64;
    for i0 in 0..8usize {
        let v = dn_s[i0 * 5];
        avg_t0 += v;
        if v > max_t0 {
            max_t0 = v;
        }
    }
    avg_t0 *= 0.125;
    let thresh = avg_t0 + 0.4 * (max_t0 - avg_t0);

    for i0 in 0..8usize {
        let m0 = i0 * 5;
        let d0 = dn_s[m0];
        let e0 = rr_s[m0][m0];
        if d0 < thresh * 0.5 && best_num >= 0.0 {
            continue;
        }
        for i1 in 0..8usize {
            let m1 = i1 * 5 + 1;
            let c01 = d0 + dn_s[m1];
            let e01 = e0 + rr_s[m1][m1] + 2.0 * rr_s[m0][m1];

            for i2 in 0..8usize {
                let m2 = i2 * 5 + 2;
                let c012 = c01 + dn_s[m2];
                let e012 = e01 + rr_s[m2][m2] + 2.0 * (rr_s[m0][m2] + rr_s[m1][m2]);

                for i3 in 0..8usize {
                    for t3 in 0..2usize {
                        let m3 = i3 * 5 + 3 + t3;
                        let c = c012 + dn_s[m3];
                        let e = (e012
                            + rr_s[m3][m3]
                            + 2.0 * (rr_s[m0][m3] + rr_s[m1][m3] + rr_s[m2][m3]))
                            .max(1e-9);
                        let num = c * c;
                        if num * best_den > best_num * e {
                            best_num = num;
                            best_den = e;
                            best_m = [m0, m1, m2, m3];
                        }
                    }
                }
            }
        }
    }

    let i0 = (best_m[0] / 5) as u16;
    let i1 = (best_m[1] / 5) as u16;
    let i2 = (best_m[2] / 5) as u16;
    let i3 = (best_m[3] / 5) as u16;
    let t3 = ((best_m[3] % 5) - 3) as u16;

    let index = i0 | (i1 << 3) | (i2 << 6) | (t3 << 9) | (i3 << 10);
    let mut signs = 0u8;
    for (p, &slot) in best_m.iter().enumerate() {
        if sign[slot] > 0.0 {
            signs |= 1u8 << p;
        }
    }

    (index, signs)
}

fn decod_acep(index: u16, signs: u8, cod: &mut [i16; L_SUBFR]) {
    cod.fill(0);
    let m0 = ((index & 7) * 5) as usize;
    let m1 = (((index >> 3) & 7) * 5 + 1) as usize;
    let m2 = (((index >> 6) & 7) * 5 + 2) as usize;
    let t3 = ((index >> 9) & 1) as usize;
    let m3 = (((index >> 10) & 7) * 5 + 3) as usize + t3;

    let pos = [m0, m1, m2, m3];
    for (p, &slot) in pos.iter().enumerate() {
        let amp = if ((signs >> p) & 1) != 0 {
            8191i16
        } else {
            -8192i16
        };
        if slot < L_SUBFR {
            cod[slot] = add(cod[slot], amp);
        }
    }
}

fn pitch_sharp(code: &mut [i16; L_SUBFR], t0: i16, sharp: i16) {
    let lag = t0.max(1) as usize;
    if lag < L_SUBFR {
        for i in lag..L_SUBFR {
            let tmp = crate::fixed_ops::mult(code[i - lag], sharp);
            code[i] = add(code[i], shl(tmp, 1));
        }
    }
}

/// 2-stage gain VQ matching `dec_gain` in the decoder bit-for-bit.
fn quant_gain(
    xn: &[f64; L_SUBFR],
    y1: &[f64; L_SUBFR],
    y2: &[f64; L_SUBFR],
    code: &[i16; L_SUBFR],
    past_qua_en: &mut [i16; 4],
) -> (u8, u8, i16, i16) {
    // Predict mean innovation energy in log2 Q10 units via 4th-order MA filter.
    let mut ener_pred = 0i32;
    for i in 0..4 {
        ener_pred = l_mac(ener_pred, past_qua_en[i], PRED[i]);
    }
    let pred_log2_q10 = extract_h(l_shl(ener_pred, 1)) as i32;

    let mut code_ener = 1i32;
    for &c in code {
        code_ener = l_mac(code_ener, shr(c, 3), shr(c, 3));
    }
    let (exp_c, frac_c) = log2(code_ener);
    let log_code_en_q10 = (((exp_c as i32) - 21) << 10) + ((frac_c as i32) >> 5) - 5450;

    let log2_gcode0_q10 = (MEAN_ENER_Q10 as i32) + pred_log2_q10 - (log_code_en_q10 >> 1);
    let exp_part = (log2_gcode0_q10 >> 10).clamp(-14, 15) as i16;
    let frac_g = ((log2_gcode0_q10 & 0x3FF) << 5) as i16;
    let gcode0_q14 = pow2(add(exp_part, 14), frac_g) as i64;

    // Precompute the 5 inner products once per subframe.
    let mut yy1 = 0.0_f64;
    let mut yy2 = 0.0_f64;
    let mut y1y2 = 0.0_f64;
    let mut xy1 = 0.0_f64;
    let mut xy2 = 0.0_f64;
    for i in 0..L_SUBFR {
        yy1 += y1[i] * y1[i];
        yy2 += y2[i] * y2[i];
        y1y2 += y1[i] * y2[i];
        xy1 += xn[i] * y1[i];
        xy2 += xn[i] * y2[i];
    }

    let mut best_ga = 0u8;
    let mut best_gb = 0u8;
    let mut best_gp = 0i16;
    let mut best_gc = 0i16;
    let mut best_corr = 256i32;
    let mut best_err = f64::MAX;

    for (idx1, g1) in GBK1.iter().enumerate() {
        for (idx2, g2) in GBK2.iter().enumerate() {
            let gp_q14 = ((g1[0] as i32) + (g2[0] as i32)).clamp(0, 19_661) as i16;
            // Tame pitch gain strictly below 1.0 to avoid adaptive-codebook
            // clipping/runaway on strongly periodic narrowband tones.
            if gp_q14 > 16_000 {
                continue;
            }
            let gc_corr_q13 = ((g1[1] as i32) + (g2[1] as i32)).max(256);
            let gc_q0 =
                ((gcode0_q14 * (gc_corr_q13 as i64)) >> 27).clamp(0, i16::MAX as i64) as i16;

            let gp_f = (gp_q14 as f64) * (1.0 / 16_384.0);
            let gc_f = gc_q0 as f64;

            let err = gp_f * gp_f * yy1 + gc_f * gc_f * yy2 + 2.0 * gp_f * gc_f * y1y2
                - 2.0 * gp_f * xy1
                - 2.0 * gc_f * xy2;

            if err < best_err {
                best_err = err;
                best_ga = MAP1[idx1];
                best_gb = MAP2[idx2];
                best_gp = gp_q14;
                best_gc = gc_q0;
                best_corr = gc_corr_q13;
            }
        }
    }

    // Update MA energy history using the exact same formula as `dec_gain`.
    let (exp_q, frac_q) = log2(best_corr);
    let qua_en = ((((exp_q as i32) - 13) << 10) + ((frac_q as i32) >> 5))
        .clamp(INITIAL_PAST_QUA_EN as i32, 4096) as i16;
    past_qua_en.rotate_right(1);
    past_qua_en[0] = qua_en;

    (best_ga, best_gb, best_gp, best_gc)
}

#[inline]
fn compute_frame_energy_q10(frame: &[i16; L_FRAME]) -> i32 {
    let mut sum_sq = 1i64;
    for &s in frame {
        let v = s as i64;
        sum_sq += v * v;
    }
    let mean_sq = (sum_sq / (L_FRAME as i64)).clamp(1, i32::MAX as i64) as i32;
    let (exp_e, frac_e) = log2(mean_sq);
    ((exp_e as i32) << 10) + ((frac_e as i32) >> 5)
}

#[inline]
fn quant_sid_gain(noise_en_q10: i32) -> u8 {
    // Map mean noise energy (log2 Q10) to 5-bit SID gain index (~-60 to -18 dBov).
    let idx = (noise_en_q10 - 3072) / 512;
    idx.clamp(0, 31) as u8
}

#[inline]
const fn sid_gain_amp(gain_idx: u8) -> i16 {
    let idx = (gain_idx & 0x1F) as i32;
    let amp = 8 + (idx * idx * 4) / 3;
    if amp > 4096 { 4096 } else { amp as i16 }
}

fn build_sid_params(bg_lsf: &[i16; M], gain: u8) -> G729SidParams {
    let mut avg_delta = 0i32;
    for (&cur, &base) in bg_lsf.iter().zip(&FREQ_PREV_RESET) {
        avg_delta += (cur as i32) - (base as i32);
    }
    avg_delta /= M as i32;
    let l1 = ((avg_delta / 18) + 16).clamp(0, 31) as u8;
    let rem = avg_delta - ((l1 as i32 - 16) * 18);
    let l2 = ((rem / 12) + 8).clamp(0, 15) as u8;
    let l0 = u8::from(avg_delta > 0);
    G729SidParams { l0, l1, l2, gain }
}
