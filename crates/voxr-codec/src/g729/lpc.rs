//! Preprocessing high-pass filter, LPC analysis, Chebyshev LSP root finding,
//! and 2-stage moving-average LSP vector quantization for ITU-T G.729A / Annex B.

use core::f64::consts::PI;

use crate::fixed_ops::{add, l_mac, l_mult, l_shr, round_s, saturate};
use crate::g729::lsp::{lsf_to_lsp, lsp_expand_1_2, lsp_stability};
use crate::g729::tables::{
    A140, B140, FG, FG_SUM, FG_SUM_INV, GAP1, GAP2, GRID, LSPCB1, LSPCB2, M, MA_NP, MODE,
};

/// Analysis window length (120 past + 80 current + 40 lookahead samples).
pub const L_WINDOW: usize = 240;
/// Number of points in the fine cosine search grid used by `az_to_lsp`.
const LSP_GRID_STEPS: usize = 120;
/// Minimum LSF value used for conversion scaling (`pi` in Q13).
const PI_Q13: i32 = 25_736;
/// White-noise correction factor applied to `r[0]`.
const NOISE_FLOOR_FACTOR: f64 = 1.0001;
/// Bandwidth expansion frequency for lag windowing (Hz).
const LAG_WIN_HZ: f64 = 60.0;

/// Compile-time cosine on `[0, pi / 2]` using a 12-term Taylor series.
const fn cos_half(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut k = 1usize;
    while k <= 12 {
        let d = (2 * k - 1) as f64 * (2 * k) as f64;
        term = -term * x2 / d;
        sum += term;
        k += 1;
    }
    sum
}

/// Compile-time cosine on `[0, pi]`.
const fn cos_f64(x: f64) -> f64 {
    let half_pi = PI * 0.5;
    if x > half_pi {
        -cos_half(PI - x)
    } else {
        cos_half(x)
    }
}

/// Compile-time exponential for small non-positive arguments.
const fn exp_f64(x: f64) -> f64 {
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut k = 1usize;
    while k <= 16 {
        term = term * x / (k as f64);
        sum += term;
        k += 1;
    }
    sum
}

/// Asymmetric ITU-T G.729 Hamming-cosine LPC analysis window (240 samples).
const LPC_WINDOW: [f64; L_WINDOW] = {
    let mut w = [0.0_f64; L_WINDOW];
    let mut n = 0usize;
    while n < 200 {
        let angle = (2.0 * PI * (n as f64)) / 399.0;
        w[n] = 0.54 - 0.46 * cos_f64(angle);
        n += 1;
    }
    while n < L_WINDOW {
        let angle = (2.0 * PI * ((n - 200) as f64)) / 159.0;
        w[n] = cos_f64(angle);
        n += 1;
    }
    w
};

/// 60 Hz Gaussian lag window coefficients for autocorrelation lags `0..=M`.
const LAG_WINDOW: [f64; M + 1] = {
    let mut w = [0.0_f64; M + 1];
    w[0] = NOISE_FLOOR_FACTOR;
    let alpha = (2.0 * PI * LAG_WIN_HZ) / 8_000.0;
    let mut k = 1usize;
    while k <= M {
        let arg = alpha * (k as f64);
        w[k] = exp_f64(-0.5 * arg * arg);
        k += 1;
    }
    w
};

/// Cosine grid `cos(i * pi / 120)` for Chebyshev polynomial root finding.
const LSP_GRID: [f64; LSP_GRID_STEPS + 1] = {
    let mut g = [0.0_f64; LSP_GRID_STEPS + 1];
    let mut i = 0usize;
    while i <= LSP_GRID_STEPS {
        g[i] = cos_f64((PI * (i as f64)) / (LSP_GRID_STEPS as f64));
        i += 1;
    }
    g
};

/// Round a finite `f64` to the nearest `i32` without calling `std`.
#[inline]
fn round_f64_to_i32(x: f64) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

/// 2nd-order 140 Hz Butterworth preprocessing high-pass filter (`A140`, `B140`).
pub struct PreProcessFilter {
    x: [i16; 2],
    y: [i32; 2],
}

impl Default for PreProcessFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl PreProcessFilter {
    /// Create a zero-initialized 140 Hz preprocessing filter.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            x: [0; 2],
            y: [0; 2],
        }
    }

    /// Filter `input` in-place into `output` using Q12 Direct Form I arithmetic.
    pub fn process(&mut self, input: &[i16], output: &mut [i16]) {
        for (&x0, dst) in input.iter().zip(output.iter_mut()) {
            let x1 = self.x[0];
            let x2 = self.x[1];
            let y1 = self.y[0];
            let y2 = self.y[1];

            let mut acc = l_mult(x0, B140[0]);
            acc = l_mac(acc, x1, B140[1]);
            acc = l_mac(acc, x2, B140[2]);
            let fb1 = ((y1 as i64) * (A140[1] as i64)) >> 12;
            let fb2 = ((y2 as i64) * (A140[2] as i64)) >> 12;
            let total = (acc as i64) + fb1 + fb2;
            let y0 = total.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

            self.x[1] = x1;
            self.x[0] = x0;
            self.y[1] = y1;
            self.y[0] = y0;

            *dst = saturate(l_shr(y0.saturating_add(1 << 12), 13));
        }
    }
}

/// Apply the 240-sample asymmetric LPC window, compute lag-windowed
/// autocorrelation `r[0..=M]`, and solve for Q12 LP coefficients `az[0..=M]`
/// via Levinson-Durbin recursion.
pub fn compute_lpc(window_buf: &[i16; L_WINDOW], az: &mut [i16; M + 1]) {
    let mut windowed = [0.0_f64; L_WINDOW];
    for ((dst, &s), &w) in windowed.iter_mut().zip(window_buf).zip(&LPC_WINDOW) {
        *dst = (s as f64) * w;
    }

    let mut r = [0.0_f64; M + 1];
    for (k, r_k) in r.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for i in k..L_WINDOW {
            sum += windowed[i] * windowed[i - k];
        }
        *r_k = sum * LAG_WINDOW[k];
    }

    // Degenerate zero-energy frame -> flat spectrum (A(z) = 1).
    if r[0] < 1.0 {
        az.fill(0);
        az[0] = 4096;
        return;
    }

    let mut a = [0.0_f64; M + 1];
    let mut a_prev = [0.0_f64; M + 1];
    a[0] = 1.0;
    let mut err = r[0];

    for i in 1..=M {
        let mut sum = 0.0_f64;
        for j in 1..i {
            sum += a[j] * r[i - j];
        }
        let mut rc = -(r[i] + sum) / err;
        // Clamp reflection coefficient strictly inside unit circle for stability.
        rc = rc.clamp(-0.999, 0.999);

        a_prev[..=i].copy_from_slice(&a[..=i]);
        a[i] = rc;
        for j in 1..i {
            a[j] = a_prev[j] + rc * a_prev[i - j];
        }
        err *= 1.0 - rc * rc;
        if err <= 1e-12 {
            break;
        }
    }

    az[0] = 4096;
    for (dst, &coeff) in az[1..].iter_mut().zip(&a[1..]) {
        let q12 = round_f64_to_i32(coeff * 4096.0);
        *dst = q12.clamp(-16_384, 16_384) as i16;
    }
}

/// Evaluate a 5th-order Chebyshev polynomial `f[0..=5]` at `x = cos(omega)`.
#[inline]
fn chebps(x: f64, f: &[f64; 6]) -> f64 {
    let mut b2 = 1.0_f64;
    let mut b1 = 2.0 * x + f[1];
    for &fi in &f[2..5] {
        let b0 = 2.0 * x * b1 - b2 + fi;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + 0.5 * f[5]
}

/// Convert Q12 LPC coefficients `az[0..=10]` to 10 ordered Q15 cosine LSP roots.
///
/// Falls back to `lsp_old` when fewer than 10 sign changes are found.
pub fn az_to_lsp(az: &[i16; M + 1], lsp_old: &[i16; M], lsp_out: &mut [i16; M]) {
    let mut a = [0.0_f64; M + 1];
    a[0] = 1.0;
    for (dst, &src) in a[1..].iter_mut().zip(&az[1..]) {
        *dst = (src as f64) * (1.0 / 4096.0);
    }

    let mut f1 = [0.0_f64; 6];
    let mut f2 = [0.0_f64; 6];
    f1[0] = 1.0;
    f2[0] = 1.0;
    for i in 1..=5 {
        let sym = a[i] + a[M + 1 - i];
        let asym = a[i] - a[M + 1 - i];
        f1[i] = sym - f1[i - 1];
        f2[i] = asym + f2[i - 1];
    }

    let mut found = 0usize;
    let mut use_f1 = true;
    let mut f = &f1;
    let mut x_low = LSP_GRID[0];
    let mut y_low = chebps(x_low, f);

    for &x_high in &LSP_GRID[1..] {
        if found == M {
            break;
        }
        let y_high = chebps(x_high, f);
        if y_low * y_high <= 0.0 {
            let mut xl = x_low;
            let mut xh = x_high;
            let mut yl = y_low;
            for _ in 0..6 {
                let xm = 0.5 * (xl + xh);
                let ym = chebps(xm, f);
                if ym == 0.0 {
                    xl = xm;
                    xh = xm;
                    break;
                } else if yl * ym <= 0.0 {
                    xh = xm;
                } else {
                    xl = xm;
                    yl = ym;
                }
            }
            let root = 0.5 * (xl + xh);
            let q15 = round_f64_to_i32(root * 32_768.0).clamp(i16::MIN as i32, i16::MAX as i32);
            lsp_out[found] = q15 as i16;
            found += 1;

            if found == M {
                break;
            }
            use_f1 = !use_f1;
            f = if use_f1 { &f1 } else { &f2 };
            x_low = x_high;
            y_low = chebps(x_low, f);
        } else {
            x_low = x_high;
            y_low = y_high;
        }
    }

    if found < M {
        *lsp_out = *lsp_old;
    }
}

/// Convert cosine LSP values in Q15 to LSF frequencies in Q13 by inverting `GRID`.
pub fn lsp_to_lsf(lsp: &[i16; M], lsf: &mut [i16; M]) {
    for (dst, &val) in lsf.iter_mut().zip(lsp) {
        let mut idx = 0usize;
        while idx + 1 < GRID.len() - 1 && val < GRID[idx + 1] {
            idx += 1;
        }
        let c0 = GRID[idx] as i32;
        let c1 = GRID[idx + 1] as i32;
        let span = (c0 - c1).max(1);
        let num = (c0 - val as i32).clamp(0, span);
        let pos_q13 = ((idx as i64 * span as i64 + num as i64) * PI_Q13 as i64)
            / ((GRID.len() - 1) as i64 * span as i64);
        *dst = pos_q13.clamp(0, i64::from(PI_Q13 - 1)) as i16;
    }
}

/// Quantize Q13 LSF frequencies using ITU-T G.729's 2-stage MA predictive VQ.
///
/// Updates `freq_prev` with the winning quantized LSF residual, writes the
/// reconstructed Q13 LSF vector to `lsf_q_out` and its Q15 cosine equivalent to
/// `lsp_q_out`, and returns `(l0, l1, l2, l3)`.
pub fn lsp_quant(
    lsf: &[i16; M],
    freq_prev: &mut [[i16; M]; MA_NP],
    lsf_q_out: &mut [i16; M],
    lsp_q_out: &mut [i16; M],
) -> (u8, u8, u8, u8) {
    // Perceptual LSF weighting: emphasize closely spaced formant pairs.
    let mut wf = [0.0_f64; M];
    for i in 0..M {
        let d_left = if i == 0 {
            lsf[0] as f64
        } else {
            (lsf[i] as f64) - (lsf[i - 1] as f64)
        };
        let d_right = if i == M - 1 {
            (PI_Q13 as f64) - (lsf[i] as f64)
        } else {
            (lsf[i + 1] as f64) - (lsf[i] as f64)
        };
        let d_min = if d_left < d_right { d_left } else { d_right };
        let w = if d_min < 1158.0 {
            10.0 - 0.008 * d_min
        } else {
            1.0
        };
        wf[i] = if w < 1.0 { 1.0 } else { w };
    }

    let mut best_mode = 0usize;
    let mut best_l1 = 0usize;
    let mut best_l2 = 0usize;
    let mut best_l3 = 0usize;
    let mut best_dist = f64::MAX;
    let mut best_lsf_q_res = [0i16; M];
    let mut best_lsf_out = [0i16; M];

    for mode in 0..MODE {
        let fg = &FG[mode];
        let fg_sum = &FG_SUM[mode];
        let fg_sum_inv = &FG_SUM_INV[mode];

        // Compute target residual in Q13 by inverting the MA predictor.
        let mut pred_sum = [0i32; M];
        let mut target = [0.0_f64; M];
        for i in 0..M {
            let mut acc = 0i32;
            for k in 0..MA_NP {
                acc = l_mac(acc, freq_prev[k][i], fg[k][i]);
            }
            pred_sum[i] = acc;
            let pred_q13 = round_s(acc) as f64;
            let diff = (lsf[i] as f64) - pred_q13;
            target[i] = diff * (fg_sum_inv[i] as f64) * (1.0 / 4096.0);
        }

        // Stage 1: exhaustive search over 128 codevectors.
        let mut l1 = 0usize;
        let mut min_s1 = f64::MAX;
        for (idx, cb1) in LSPCB1.iter().enumerate() {
            let mut err = 0.0_f64;
            for i in 0..M {
                let d = target[i] - (cb1[i] as f64);
                err += wf[i] * d * d;
            }
            if err < min_s1 {
                min_s1 = err;
                l1 = idx;
            }
        }

        // Stage 2 lower half (indices 0..5).
        let mut l2 = 0usize;
        let mut min_lo = f64::MAX;
        for (idx, cb2) in LSPCB2.iter().enumerate() {
            let mut err = 0.0_f64;
            for i in 0..5 {
                let d = target[i] - (LSPCB1[l1][i] as f64) - (cb2[i] as f64);
                err += wf[i] * d * d;
            }
            if err < min_lo {
                min_lo = err;
                l2 = idx;
            }
        }

        // Stage 2 upper half (indices 5..10).
        let mut l3 = 0usize;
        let mut min_hi = f64::MAX;
        for (idx, cb2) in LSPCB2.iter().enumerate() {
            let mut err = 0.0_f64;
            for i in 5..M {
                let d = target[i] - (LSPCB1[l1][i] as f64) - (cb2[i] as f64);
                err += wf[i] * d * d;
            }
            if err < min_hi {
                min_hi = err;
                l3 = idx;
            }
        }

        // Reconstruct candidate exactly as `lsp_dequant` does.
        let mut lsf_q_res = [0i16; M];
        for i in 0..5 {
            lsf_q_res[i] = add(LSPCB1[l1][i], LSPCB2[l2][i]);
        }
        for i in 5..M {
            lsf_q_res[i] = add(LSPCB1[l1][i], LSPCB2[l3][i]);
        }
        lsp_expand_1_2(&mut lsf_q_res, GAP1);
        lsp_expand_1_2(&mut lsf_q_res, GAP2);

        let mut cand_lsf = [0i16; M];
        for i in 0..M {
            let acc = l_mac(pred_sum[i], lsf_q_res[i], fg_sum[i]);
            cand_lsf[i] = round_s(acc);
        }
        lsp_stability(&mut cand_lsf);

        let mut dist = 0.0_f64;
        for i in 0..M {
            let d = (lsf[i] as f64) - (cand_lsf[i] as f64);
            dist += wf[i] * d * d;
        }
        if dist < best_dist {
            best_dist = dist;
            best_mode = mode;
            best_l1 = l1;
            best_l2 = l2;
            best_l3 = l3;
            best_lsf_q_res = lsf_q_res;
            best_lsf_out = cand_lsf;
        }
    }

    for k in (1..MA_NP).rev() {
        freq_prev[k] = freq_prev[k - 1];
    }
    freq_prev[0] = best_lsf_q_res;
    *lsf_q_out = best_lsf_out;
    lsf_to_lsp(&best_lsf_out, lsp_q_out);

    (best_mode as u8, best_l1 as u8, best_l2 as u8, best_l3 as u8)
}
