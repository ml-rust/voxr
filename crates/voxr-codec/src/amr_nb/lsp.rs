//! Pure `#![no_std]` math primitives, Chebyshev LSP/LPC conversion, MA
//! prediction, 3-split (`MR475..MR102`) and 5-split (`MR122`) LSF vector
//! quantization, stability enforcement, and subframe interpolation for AMR-NB.

use core::f32::consts::PI;

use crate::amr_nb::tables::{
    LP_ORDER, LSF_3_1, LSF_3_1_MR795, LSF_3_2, LSF_3_3, LSF_3_3_MR515, LSF_3_MEAN, LSF_5_1,
    LSF_5_2, LSF_5_3, LSF_5_4, LSF_5_5, LSF_5_MEAN, LSF_GAP_HZ, LSF_MAX_HZ, LSF_MIN_HZ, PRED_FAC,
    SID_LSF_REF,
};

/// Scale factor converting 3GPP Q15 LSF codebook entries to Hz (`8000 / 32768`).
pub(crate) const LSF_R_FACTOR: f32 = 8000.0 / 32_768.0;
/// `PI / 4000.0` converting Hz in `[0, 4000]` to radians in `[0, PI]`.
pub(crate) const HZ_TO_RAD: f32 = PI / 4000.0;
/// `4000.0 / PI` converting radians in `[0, PI]` to Hz in `[0, 4000]`.
pub(crate) const RAD_TO_HZ: f32 = 4000.0 / PI;
/// Prediction factor for `MR122` 5-split dual-LSP VQ (3GPP TS 26.090 §5.2.5).
pub(crate) const MR122_PRED_FAC: f32 = 0.65;
/// Minimum cosine-domain separation helper for stability check.
const MIN_LSF_SPACING_HZ: f32 = LSF_GAP_HZ;
/// Grid resolution for Chebyshev polynomial root finding in `az_to_lsp`.
const LSP_GRID_STEPS: usize = 128;

// ---------------------------------------------------------------------------
// `#![no_std]` scalar math helpers (IEEE-754 bit/polynomial approximations).
// ---------------------------------------------------------------------------

/// Accurate `#![no_std]` square root using Newton-Raphson seeded by IEEE-754 bits.
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let mut y = f32::from_bits(0x1fbd_1df5 + (x.to_bits() >> 1));
    for _ in 0..4 {
        y = 0.5 * (y + x / y);
    }
    y
}

/// Accurate `#![no_std]` absolute value.
#[inline]
pub(crate) fn abs_f32(x: f32) -> f32 {
    if x < 0.0 { -x } else { x }
}

/// Accurate `#![no_std]` cosine on `(-inf, +inf)`.
#[inline]
pub(crate) fn cos_f32(x: f32) -> f32 {
    // Range-reduce to [-PI, PI].
    const TWO_PI: f32 = 2.0 * PI;
    let q = (x * (1.0 / TWO_PI)) as i32;
    let mut r = x - (q as f32) * TWO_PI;
    if r > PI {
        r -= TWO_PI;
    } else if r < -PI {
        r += TWO_PI;
    }
    let mut sign = 1.0_f32;
    if r < 0.0 {
        r = -r;
    }
    if r > PI * 0.5 {
        r = PI - r;
        sign = -1.0;
    }
    let r2 = r * r;
    // Minimax-style degree-10 Taylor polynomial on [0, pi/2].
    let poly = 1.0
        + r2 * (-0.5
            + r2 * (1.0 / 24.0
                + r2 * (-1.0 / 720.0 + r2 * (1.0 / 40_320.0 - r2 * (1.0 / 3_628_800.0)))));
    sign * poly
}

/// Accurate `#![no_std]` arccosine on `[-1, 1]`.
#[inline]
pub(crate) fn acos_f32(x: f32) -> f32 {
    let xc = x.clamp(-1.0, 1.0);
    let neg = xc < 0.0;
    let a = if neg { -xc } else { xc };
    // Abramowitz & Stegun 4.4.45 approximation, max error < 6.7e-5 rad.
    let s = sqrt_f32(1.0 - a);
    let poly = core::f32::consts::FRAC_PI_2
        + a * (-0.214_598_8
            + a * (0.088_978_98 + a * (-0.050_174_3 + a * (0.030_891_88 - a * 0.017_088_125))));
    let res = s * poly;
    if neg { PI - res } else { res }
}

/// Accurate `#![no_std]` base-2 logarithm for `x > 0`.
#[inline]
pub(crate) fn log2_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return -126.0;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) as i32) - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // Remez-like polynomial for log2(m) on [1, 2].
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0))));
    (exp as f32) + ln_m * core::f32::consts::LOG2_E
}

/// Accurate `#![no_std]` base-2 exponential.
#[inline]
pub(crate) fn exp2_f32(x: f32) -> f32 {
    if !x.is_finite() {
        return if x > 0.0 { f32::MAX } else { 0.0 };
    }
    let xc = x.clamp(-126.0, 126.0);
    let mut k = xc as i32;
    if xc < (k as f32) {
        k -= 1;
    }
    let f = xc - (k as f32);
    // Degree-5 polynomial for 2^f on [0, 1].
    let pow_f = 1.0
        + f * (core::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    scale * pow_f
}

// ---------------------------------------------------------------------------
// LSF / LSP conversion, stability enforcement, and Chebyshev polynomial ops.
// ---------------------------------------------------------------------------

/// Enforce ascending order and minimum 50 Hz spacing on an LSF vector (Hz).
pub(crate) fn stabilize_lsf(lsf: &mut [f32; LP_ORDER]) {
    // Insertion sort (10 elements).
    for i in 1..LP_ORDER {
        let key = lsf[i];
        let mut j = i;
        while j > 0 && lsf[j - 1] > key {
            lsf[j] = lsf[j - 1];
            j -= 1;
        }
        lsf[j] = key;
    }
    if lsf[0] < LSF_MIN_HZ + MIN_LSF_SPACING_HZ {
        lsf[0] = LSF_MIN_HZ + MIN_LSF_SPACING_HZ;
    }
    for i in 1..LP_ORDER {
        let min_val = lsf[i - 1] + MIN_LSF_SPACING_HZ;
        if lsf[i] < min_val {
            lsf[i] = min_val;
        }
    }
    let upper = LSF_MAX_HZ - MIN_LSF_SPACING_HZ;
    if lsf[LP_ORDER - 1] > upper {
        lsf[LP_ORDER - 1] = upper;
        for i in (0..(LP_ORDER - 1)).rev() {
            let max_val = lsf[i + 1] - MIN_LSF_SPACING_HZ;
            if lsf[i] > max_val {
                lsf[i] = max_val;
            }
        }
    }
    for v in lsf.iter_mut() {
        *v = v.clamp(LSF_MIN_HZ + 10.0, LSF_MAX_HZ - 10.0);
    }
}

/// Convert LSF frequencies in Hz (`[0, 4000]`) to cosine LSPs in `[-1, 1]`.
pub(crate) fn lsf_to_lsp(lsf: &[f32; LP_ORDER], lsp: &mut [f32; LP_ORDER]) {
    for (dst, &src) in lsp.iter_mut().zip(lsf.iter()) {
        *dst = cos_f32(src * HZ_TO_RAD);
    }
}

/// Convert cosine LSPs in `[-1, 1]` to LSF frequencies in Hz (`[0, 4000]`).
pub(crate) fn lsp_to_lsf(lsp: &[f32; LP_ORDER], lsf: &mut [f32; LP_ORDER]) {
    for (dst, &src) in lsf.iter_mut().zip(lsp.iter()) {
        *dst = acos_f32(src) * RAD_TO_HZ;
    }
}

/// Multiply polynomial `f` by `(1 - 2 * lsp_k * z^-1 + z^-2)`.
fn get_lsp_poly(lsp: &[f32; LP_ORDER], offset: usize, f: &mut [f32; 6]) {
    f[0] = 1.0;
    f[1] = -2.0 * lsp[offset];
    for i in 2..=5 {
        let b = -2.0 * lsp[offset + 2 * (i - 1)];
        f[i] = b * f[i - 1] + 2.0 * f[i - 2];
        for j in (2..i).rev() {
            f[j] += b * f[j - 1] + f[j - 2];
        }
        f[1] += b;
    }
}

/// Convert cosine LSP vector `lsp[0..10]` to monic LP filter coefficients
/// `a[0..11]` (`a[0] = 1.0`).
pub(crate) fn lsp_to_az(lsp: &[f32; LP_ORDER], a: &mut [f32; LP_ORDER + 1]) {
    let mut f1 = [0.0_f32; 6];
    let mut f2 = [0.0_f32; 6];
    get_lsp_poly(lsp, 0, &mut f1);
    get_lsp_poly(lsp, 1, &mut f2);

    for i in (1..=5).rev() {
        f1[i] += f1[i - 1];
        f2[i] -= f2[i - 1];
    }

    a[0] = 1.0;
    for i in 1..=5 {
        a[i] = 0.5 * (f1[i] + f2[i]);
        a[LP_ORDER + 1 - i] = 0.5 * (f1[i] - f2[i]);
    }
}

/// Evaluate Chebyshev polynomial `f[0..=5]` at cosine `x`.
#[inline]
fn chebyshev_eval(x: f32, f: &[f32; 6]) -> f32 {
    let mut b2 = 1.0_f32;
    let mut b1 = 2.0 * x + f[1];
    for &coef in f.iter().take(5).skip(2) {
        let b0 = 2.0 * x * b1 - b2 + coef;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + 0.5 * f[5]
}

/// Convert LP coefficients `a[0..11]` to 10 cosine LSP roots using Chebyshev
/// polynomial sign-change search and bisection. Falls back to `prev_lsp` if
/// fewer than 10 roots are found.
pub(crate) fn az_to_lsp(
    a: &[f32; LP_ORDER + 1],
    prev_lsp: &[f32; LP_ORDER],
    lsp: &mut [f32; LP_ORDER],
) {
    let mut f1 = [0.0_f32; 6];
    let mut f2 = [0.0_f32; 6];
    f1[0] = 1.0;
    f2[0] = 1.0;
    for i in 1..=5 {
        f1[i] = a[i] + a[LP_ORDER + 1 - i] - f1[i - 1];
        f2[i] = a[i] - a[LP_ORDER + 1 - i] + f2[i - 1];
    }

    let mut nf = 0usize;
    let mut ip = 0usize;
    let mut x_low = 1.0_f32;
    let mut y_low = chebyshev_eval(x_low, &f1);

    for step in 1..=LSP_GRID_STEPS {
        if nf >= LP_ORDER {
            break;
        }
        let x_high = cos_f32(PI * (step as f32) / (LSP_GRID_STEPS as f32));
        let poly = if ip == 0 { &f1 } else { &f2 };
        let y_high = chebyshev_eval(x_high, poly);

        if y_low * y_high <= 0.0 {
            let mut xl = x_low;
            let mut xh = x_high;
            let mut yl = y_low;
            for _ in 0..8 {
                let xm = 0.5 * (xl + xh);
                let ym = chebyshev_eval(xm, poly);
                if yl * ym <= 0.0 {
                    xh = xm;
                } else {
                    xl = xm;
                    yl = ym;
                }
            }
            lsp[nf] = 0.5 * (xl + xh);
            nf += 1;
            ip ^= 1;
            let next_poly = if ip == 0 { &f1 } else { &f2 };
            y_low = chebyshev_eval(x_high, next_poly);
            x_low = x_high;
        } else {
            x_low = x_high;
            y_low = y_high;
        }
    }

    if nf < LP_ORDER {
        *lsp = *prev_lsp;
    }
}

/// Linearly interpolate `prev_lsp` and `curr_lsp` into 4 subframe LSP vectors.
///
/// Follows 3GPP TS 26.090 §5.2.6 weights `(0.75, 0.25)`, `(0.5, 0.5)`,
/// `(0.25, 0.75)`, `(0.0, 1.0)`.
pub(crate) fn interpolate_lsp(
    prev_lsp: &[f32; LP_ORDER],
    curr_lsp: &[f32; LP_ORDER],
    out: &mut [[f32; LP_ORDER]; 4],
) {
    const WEIGHTS: [f32; 4] = [0.25, 0.50, 0.75, 1.00];
    for (sf, &w) in WEIGHTS.iter().enumerate() {
        let one_minus_w = 1.0 - w;
        for i in 0..LP_ORDER {
            out[sf][i] = one_minus_w * prev_lsp[i] + w * curr_lsp[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 3-split LSF VQ (`MR475..MR102`) & 5-split dual-LSP VQ (`MR122`).
// ---------------------------------------------------------------------------

/// Decode 3-split LSF residual from codebook indices for modes `0..=6`.
pub(crate) fn decode_lsf_3_residual(
    ft: u8,
    idx0: usize,
    idx1: usize,
    idx2: usize,
    out_hz: &mut [f32; LP_ORDER],
) {
    let sub0 = if ft == 5 {
        LSF_3_1_MR795[idx0 & 0x1FF]
    } else {
        LSF_3_1[idx0 & 0xFF]
    };
    // MR475 / MR515 send 8 bits, for every second row.
    let sub1 = if ft <= 1 {
        LSF_3_2[(idx1 & 0xFF) * 2]
    } else {
        LSF_3_2[idx1 & 0x1FF]
    };
    let sub2 = if ft <= 1 {
        LSF_3_3_MR515[idx2 & 0x7F]
    } else {
        LSF_3_3[idx2 & 0x1FF]
    };
    for i in 0..3 {
        out_hz[i] = (sub0[i] as f32) * LSF_R_FACTOR;
    }
    for i in 0..3 {
        out_hz[3 + i] = (sub1[i] as f32) * LSF_R_FACTOR;
    }
    for i in 0..4 {
        out_hz[6 + i] = (sub2[i] as f32) * LSF_R_FACTOR;
    }
}

/// Reconstruct 3-split LSF frequencies (Hz) and update MA prediction history.
pub(crate) fn decode_lsf_3(
    ft: u8,
    idx0: usize,
    idx1: usize,
    idx2: usize,
    prev_res: &mut [f32; LP_ORDER],
    lsf_out: &mut [f32; LP_ORDER],
) {
    let mut res = [0.0_f32; LP_ORDER];
    decode_lsf_3_residual(ft, idx0, idx1, idx2, &mut res);
    for i in 0..LP_ORDER {
        lsf_out[i] = LSF_3_MEAN[i] + PRED_FAC[i] * prev_res[i] + res[i];
        prev_res[i] = res[i];
    }
    stabilize_lsf(lsf_out);
}

/// Quantize a target LSF vector (Hz) using 3-split MA-predicted VQ (`MR475..MR102`).
pub(crate) fn encode_lsf_3(
    ft: u8,
    target_lsf: &[f32; LP_ORDER],
    prev_res: &mut [f32; LP_ORDER],
    lsf_q: &mut [f32; LP_ORDER],
) -> (u16, u16, u16) {
    let mut target_res = [0.0_f32; LP_ORDER];
    for i in 0..LP_ORDER {
        target_res[i] = target_lsf[i] - LSF_3_MEAN[i] - PRED_FAC[i] * prev_res[i];
    }
    let (idx0, idx1, idx2, _) = search_lsf_3(ft, &target_res);
    decode_lsf_3(
        ft,
        idx0 as usize,
        idx1 as usize,
        idx2 as usize,
        prev_res,
        lsf_q,
    );
    (idx0, idx1, idx2)
}

/// Closest 3-split codebook rows to an LSF residual (Hz), with the squared error.
fn search_lsf_3(ft: u8, target_res: &[f32; LP_ORDER]) -> (u16, u16, u16, f32) {
    // Subvector 0 (dims 0..3).
    let cb0: &[[i16; 3]] = if ft == 5 { &LSF_3_1_MR795 } else { &LSF_3_1 };
    let mut best0 = 0usize;
    let mut best_err = f32::MAX;
    for (idx, row) in cb0.iter().enumerate() {
        let d0 = target_res[0] - (row[0] as f32) * LSF_R_FACTOR;
        let d1 = target_res[1] - (row[1] as f32) * LSF_R_FACTOR;
        let d2 = target_res[2] - (row[2] as f32) * LSF_R_FACTOR;
        let err = d0 * d0 + d1 * d1 + d2 * d2;
        if err < best_err {
            best_err = err;
            best0 = idx;
        }
    }

    // Subvector 1 (dims 3..6).
    let mut total_err = best_err;
    let mut best1 = 0usize;
    best_err = f32::MAX;
    let step = if ft <= 1 { 2 } else { 1 };
    for (idx, row) in LSF_3_2.iter().step_by(step).enumerate() {
        let d0 = target_res[3] - (row[0] as f32) * LSF_R_FACTOR;
        let d1 = target_res[4] - (row[1] as f32) * LSF_R_FACTOR;
        let d2 = target_res[5] - (row[2] as f32) * LSF_R_FACTOR;
        let err = d0 * d0 + d1 * d1 + d2 * d2;
        if err < best_err {
            best_err = err;
            best1 = idx;
        }
    }

    // Subvector 2 (dims 6..10).
    total_err += best_err;
    let cb2: &[[i16; 4]] = if ft <= 1 { &LSF_3_3_MR515 } else { &LSF_3_3 };
    let mut best2 = 0usize;
    best_err = f32::MAX;
    for (idx, row) in cb2.iter().enumerate() {
        let d0 = target_res[6] - (row[0] as f32) * LSF_R_FACTOR;
        let d1 = target_res[7] - (row[1] as f32) * LSF_R_FACTOR;
        let d2 = target_res[8] - (row[2] as f32) * LSF_R_FACTOR;
        let d3 = target_res[9] - (row[3] as f32) * LSF_R_FACTOR;
        let err = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        if err < best_err {
            best_err = err;
            best2 = idx;
        }
    }

    (
        best0 as u16,
        best1 as u16,
        best2 as u16,
        total_err + best_err,
    )
}

/// Codebook mode of the LSFs in a SID frame: the tables of MR59 to MR102.
const SID_FT: u8 = 8;

/// Reconstruct the LSFs (Hz) of a SID frame and update MA prediction history.
pub(crate) fn decode_lsf_sid(
    reference: u8,
    indices: [u16; 3],
    prev_res: &mut [f32; LP_ORDER],
    lsf_out: &mut [f32; LP_ORDER],
) {
    let [idx0, idx1, idx2] = indices.map(usize::from);
    decode_lsf_3_residual(SID_FT, idx0, idx1, idx2, prev_res);
    let reference = &SID_LSF_REF[usize::from(reference & 7)];
    for i in 0..LP_ORDER {
        lsf_out[i] = LSF_3_MEAN[i] + f32::from(reference[i]) * LSF_R_FACTOR + prev_res[i];
    }
    stabilize_lsf(lsf_out);
}

/// Quantize an LSF vector (Hz) for a SID frame as `(reference, indices)`.
pub(crate) fn encode_lsf_sid(target_lsf: &[f32; LP_ORDER]) -> (u8, [u16; 3]) {
    let mut best = (0u8, [0u16; 3]);
    let mut best_err = f32::MAX;
    for (k, reference) in SID_LSF_REF.iter().enumerate() {
        let mut target_res = [0.0_f32; LP_ORDER];
        for i in 0..LP_ORDER {
            target_res[i] = target_lsf[i] - LSF_3_MEAN[i] - f32::from(reference[i]) * LSF_R_FACTOR;
        }
        let (idx0, idx1, idx2, err) = search_lsf_3(SID_FT, &target_res);
        if err < best_err {
            best_err = err;
            best = (k as u8, [idx0, idx1, idx2]);
        }
    }
    best
}

/// Reconstruct 5-split dual-LSP vectors for `MR122` (subframes 1 and 3).
pub(crate) fn decode_lsf_5(
    indices: [u16; 5],
    prev_res: &mut [f32; LP_ORDER],
    lsf_sf1: &mut [f32; LP_ORDER],
    lsf_sf3: &mut [f32; LP_ORDER],
) {
    let sign = (indices[2] & 1) != 0;
    let i0 = (indices[0] as usize) & 0x7F;
    let i1 = (indices[1] as usize) & 0xFF;
    let i2 = ((indices[2] >> 1) as usize) & 0xFF;
    let i3 = (indices[3] as usize) & 0xFF;
    let i4 = (indices[4] as usize) & 0x3F;

    let mut r1 = [0.0_f32; LP_ORDER];
    let mut r3 = [0.0_f32; LP_ORDER];

    let row0 = LSF_5_1[i0];
    let row1 = LSF_5_2[i1];
    let row2 = LSF_5_3[i2];
    let row3 = LSF_5_4[i3];
    let row4 = LSF_5_5[i4];

    for k in 0..2 {
        r1[k] = (row0[k] as f32) * LSF_R_FACTOR;
        r3[k] = (row0[k + 2] as f32) * LSF_R_FACTOR;

        r1[2 + k] = (row1[k] as f32) * LSF_R_FACTOR;
        r3[2 + k] = (row1[k + 2] as f32) * LSF_R_FACTOR;

        let s = if sign { -1.0_f32 } else { 1.0_f32 };
        r1[4 + k] = s * (row2[k] as f32) * LSF_R_FACTOR;
        r3[4 + k] = s * (row2[k + 2] as f32) * LSF_R_FACTOR;

        r1[6 + k] = (row3[k] as f32) * LSF_R_FACTOR;
        r3[6 + k] = (row3[k + 2] as f32) * LSF_R_FACTOR;

        r1[8 + k] = (row4[k] as f32) * LSF_R_FACTOR;
        r3[8 + k] = (row4[k + 2] as f32) * LSF_R_FACTOR;
    }

    for i in 0..LP_ORDER {
        let pred = LSF_5_MEAN[i] + MR122_PRED_FAC * prev_res[i];
        lsf_sf1[i] = pred + r1[i];
        lsf_sf3[i] = pred + r3[i];
        prev_res[i] = r3[i];
    }

    stabilize_lsf(lsf_sf1);
    stabilize_lsf(lsf_sf3);
}

/// Quantize a pair of LSF vectors (Hz) using 5-split dual-LSP VQ (`MR122`).
pub(crate) fn encode_lsf_5(
    target_sf1: &[f32; LP_ORDER],
    target_sf3: &[f32; LP_ORDER],
    prev_res: &mut [f32; LP_ORDER],
    lsf_sf1_q: &mut [f32; LP_ORDER],
    lsf_sf3_q: &mut [f32; LP_ORDER],
) -> [u16; 5] {
    let mut t1 = [0.0_f32; LP_ORDER];
    let mut t3 = [0.0_f32; LP_ORDER];
    for i in 0..LP_ORDER {
        let pred = LSF_5_MEAN[i] + MR122_PRED_FAC * prev_res[i];
        t1[i] = target_sf1[i] - pred;
        t3[i] = target_sf3[i] - pred;
    }

    let search_pair = |cb: &[[i16; 4]], dim: usize| -> usize {
        let mut best = 0usize;
        let mut best_err = f32::MAX;
        for (idx, row) in cb.iter().enumerate() {
            let e0 = t1[dim] - (row[0] as f32) * LSF_R_FACTOR;
            let e1 = t1[dim + 1] - (row[1] as f32) * LSF_R_FACTOR;
            let e2 = t3[dim] - (row[2] as f32) * LSF_R_FACTOR;
            let e3 = t3[dim + 1] - (row[3] as f32) * LSF_R_FACTOR;
            let err = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            if err < best_err {
                best_err = err;
                best = idx;
            }
        }
        best
    };

    let i0 = search_pair(&LSF_5_1, 0) as u16;
    let i1 = search_pair(&LSF_5_2, 2) as u16;
    let i3 = search_pair(&LSF_5_4, 6) as u16;
    let i4 = search_pair(&LSF_5_5, 8) as u16;

    // Subvector 2 includes a 1-bit sign flag in the LSB of index 2.
    let mut best_i2 = 0usize;
    let mut best_sign = 0u16;
    let mut best_err = f32::MAX;
    for (idx, row) in LSF_5_3.iter().enumerate() {
        for s_bit in 0..=1u16 {
            let s = if s_bit != 0 { -1.0_f32 } else { 1.0_f32 };
            let e0 = t1[4] - s * (row[0] as f32) * LSF_R_FACTOR;
            let e1 = t1[5] - s * (row[1] as f32) * LSF_R_FACTOR;
            let e2 = t3[4] - s * (row[2] as f32) * LSF_R_FACTOR;
            let e3 = t3[5] - s * (row[3] as f32) * LSF_R_FACTOR;
            let err = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
            if err < best_err {
                best_err = err;
                best_i2 = idx;
                best_sign = s_bit;
            }
        }
    }
    let i2 = ((best_i2 as u16) << 1) | best_sign;

    let indices = [i0, i1, i2, i3, i4];
    decode_lsf_5(indices, prev_res, lsf_sf1_q, lsf_sf3_q);
    indices
}
