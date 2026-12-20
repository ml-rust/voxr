//! Pure `#![no_std]` math primitives, 16th-order Chebyshev ISP/LPC
//! conversion, MA prediction, 5-split (36-bit, `WB660`) and 7-split (46-bit,
//! `WB885..WB2385`) ISF vector quantization, stability spacing, and SID noise
//! ISF quantization for AMR-WB.

use core::f32::consts::{FRAC_PI_2, LN_2, LOG2_E, PI};

use crate::amr_wb::tables::{
    DICO1_ISF, DICO1_ISF_NOISE, DICO2_ISF, DICO2_ISF_NOISE, DICO3_ISF_NOISE, DICO4_ISF_NOISE,
    DICO5_ISF_NOISE, DICO21_ISF, DICO21_ISF_36B, DICO22_ISF, DICO22_ISF_36B, DICO23_ISF,
    DICO23_ISF_36B, DICO24_ISF, DICO25_ISF, ISF_MEAN, ISF_Q15_SCALE, ISFP_INTER, LP_ORDER,
    MEAN_ISF_NOISE, MIN_ISF_SPACING, PRED_FACTOR,
};

/// Grid steps for 16th-order Chebyshev root finding in [`az_to_isp`].
const ISP_GRID_STEPS: usize = 128;

// ---------------------------------------------------------------------------
// `#![no_std]` scalar math helpers.
// ---------------------------------------------------------------------------

/// Accurate `#![no_std]` square root seeded from IEEE-754 exponent bits.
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
    if r > FRAC_PI_2 {
        r = PI - r;
        sign = -1.0;
    }
    let r2 = r * r;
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
    let s = sqrt_f32(1.0 - a);
    let poly = FRAC_PI_2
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
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let ln_m = 2.0 * u * (1.0 + u2 * (1.0 / 3.0 + u2 * (1.0 / 5.0 + u2 * (1.0 / 7.0))));
    (exp as f32) + ln_m * LOG2_E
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
    let pow_f = 1.0
        + f * (LN_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    scale * pow_f
}

// ---------------------------------------------------------------------------
// ISF / ISP conversion, stability spacing, and 16th-order Chebyshev ops.
// ---------------------------------------------------------------------------

/// Enforce ascending order and minimum spacing on normalized ISFs in `(0, 0.5)`.
///
/// The 16th entry (`isf[15]`) is stored independently of the ordered
/// `isf[0..15]` frequencies.
pub(crate) fn stabilize_isf(isf: &mut [f32; LP_ORDER], min_gap: f32) {
    // Sort the first 15 ISF frequencies.
    for i in 1..(LP_ORDER - 1) {
        let key = isf[i];
        let mut j = i;
        while j > 0 && isf[j - 1] > key {
            isf[j] = isf[j - 1];
            j -= 1;
        }
        isf[j] = key;
    }
    if isf[0] < min_gap {
        isf[0] = min_gap;
    }
    for i in 1..(LP_ORDER - 1) {
        let floor = isf[i - 1] + min_gap;
        if isf[i] < floor {
            isf[i] = floor;
        }
    }
    let upper = 0.5 - min_gap;
    if isf[LP_ORDER - 2] > upper {
        isf[LP_ORDER - 2] = upper;
        for i in (0..(LP_ORDER - 2)).rev() {
            let ceil = isf[i + 1] - min_gap;
            if isf[i] > ceil {
                isf[i] = ceil;
            }
        }
    }
    for v in isf[..LP_ORDER - 1].iter_mut() {
        *v = v.clamp(0.002, 0.498);
    }
    isf[LP_ORDER - 1] = isf[LP_ORDER - 1].clamp(0.002, 0.498);
}

/// Convert normalized ISF frequencies in `[0, 0.5]` to cosine ISPs in `[-1, 1]`.
pub(crate) fn isf_to_isp(isf: &[f32; LP_ORDER], isp: &mut [f32; LP_ORDER]) {
    const TWO_PI: f32 = 2.0 * PI;
    for (dst, &src) in isp.iter_mut().zip(isf.iter()) {
        *dst = cos_f32(TWO_PI * src);
    }
}

/// Convert cosine ISPs in `[-1, 1]` to normalized ISF frequencies in `[0, 0.5]`.
pub(crate) fn isp_to_isf(isp: &[f32; LP_ORDER], isf: &mut [f32; LP_ORDER]) {
    const INV_TWO_PI: f32 = 0.5 / PI;
    for (dst, &src) in isf.iter_mut().zip(isp.iter()) {
        *dst = acos_f32(src) * INV_TWO_PI;
    }
}

/// Compute symmetric polynomial coefficients `f[0..=deg]` from cosine ISPs.
fn get_isp_poly(isp: &[f32; LP_ORDER], offset: usize, deg: usize, f: &mut [f32; 9]) {
    f[0] = 1.0;
    f[1] = -2.0 * isp[offset];
    for i in 2..=deg {
        let b = -2.0 * isp[offset + 2 * (i - 1)];
        f[i] = b * f[i - 1] + 2.0 * f[i - 2];
        for j in (2..i).rev() {
            f[j] += b * f[j - 1] + f[j - 2];
        }
        f[1] += b;
    }
}

/// Convert 16 cosine ISPs to monic 16th-order LP filter coefficients `a[0..17]`.
pub(crate) fn isp_to_az(isp: &[f32; LP_ORDER], a: &mut [f32; LP_ORDER + 1]) {
    let mut f1 = [0.0_f32; 9];
    let mut f2 = [0.0_f32; 9];
    // F1(z) has 8 roots (indices 0,2,...,14); F2(z) has 7 roots (indices 1,3,...,13).
    get_isp_poly(isp, 0, 8, &mut f1);
    get_isp_poly(isp, 1, 7, &mut f2);

    // Multiply F2(z) by (1 - z^-2).
    f2[8] = -f2[6];
    for i in (2..=7).rev() {
        f2[i] -= f2[i - 2];
    }

    // Recombine with final ISP q15 = isp[15]:
    //   a[16] = -q15, f1_scale = 1 - q15, f2_scale = 1 + q15.
    let q15 = isp[LP_ORDER - 1].clamp(-0.999, 0.999);
    let f1_scale = 1.0 - q15;
    let f2_scale = 1.0 + q15;
    a[0] = 1.0;
    for i in 1..8 {
        let p = f1_scale * f1[i];
        let q = f2_scale * f2[i];
        a[i] = 0.5 * (p + q);
        a[LP_ORDER - i] = 0.5 * (p - q);
    }
    a[8] = 0.5 * f1_scale * f1[8];
    a[LP_ORDER] = -q15;
}

/// Evaluate Chebyshev polynomial `f[0..=deg]` at cosine `x`.
#[inline]
fn chebyshev_eval(x: f32, f: &[f32], deg: usize) -> f32 {
    let mut b2 = 1.0_f32;
    let mut b1 = 2.0 * x + f[1];
    for &coef in f.iter().take(deg).skip(2) {
        let b0 = 2.0 * x * b1 - b2 + coef;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + 0.5 * f[deg]
}

/// Convert 16th-order LP filter coefficients `a[0..17]` to 16 cosine ISPs
/// using Chebyshev polynomial root finding. Falls back to `prev_isp` if fewer
/// than 15 roots are located.
pub(crate) fn az_to_isp(
    a: &[f32; LP_ORDER + 1],
    prev_isp: &[f32; LP_ORDER],
    isp: &mut [f32; LP_ORDER],
) {
    let a16 = a[LP_ORDER].clamp(-0.999, 0.999);
    let inv_p = 1.0 / (1.0 + a16);
    let inv_q = 1.0 / (1.0 - a16);

    let mut f1 = [0.0_f32; 9];
    let mut f2 = [0.0_f32; 8];
    f1[0] = 1.0;
    f2[0] = 1.0;
    f1[1] = (a[1] + a[LP_ORDER - 1]) * inv_p;
    f2[1] = (a[1] - a[LP_ORDER - 1]) * inv_q;
    for i in 2..8 {
        f1[i] = (a[i] + a[LP_ORDER - i]) * inv_p;
        f2[i] = (a[i] - a[LP_ORDER - i]) * inv_q + f2[i - 2];
    }
    f1[8] = 2.0 * a[8] * inv_p;

    let mut nf = 0usize;
    let mut ip = 0usize;
    let mut x_low = 1.0_f32;
    let mut y_low = chebyshev_eval(x_low, &f1, 8);

    for step in 1..=ISP_GRID_STEPS {
        if nf >= LP_ORDER - 1 {
            break;
        }
        let x_high = cos_f32(PI * (step as f32) / (ISP_GRID_STEPS as f32));
        let (poly, deg): (&[f32], usize) = if ip == 0 { (&f1, 8) } else { (&f2, 7) };
        let y_high = chebyshev_eval(x_high, poly, deg);

        if y_low * y_high <= 0.0 {
            let mut xl = x_low;
            let mut xh = x_high;
            let mut yl = y_low;
            for _ in 0..8 {
                let xm = 0.5 * (xl + xh);
                let ym = chebyshev_eval(xm, poly, deg);
                if yl * ym <= 0.0 {
                    xh = xm;
                } else {
                    xl = xm;
                    yl = ym;
                }
            }
            isp[nf] = 0.5 * (xl + xh);
            nf += 1;
            ip ^= 1;
            let (next_poly, next_deg): (&[f32], usize) = if ip == 0 { (&f1, 8) } else { (&f2, 7) };
            y_low = chebyshev_eval(x_high, next_poly, next_deg);
            x_low = x_high;
        } else {
            x_low = x_high;
            y_low = y_high;
        }
    }

    if nf < LP_ORDER - 1 {
        *isp = *prev_isp;
    } else {
        isp[LP_ORDER - 1] = -a16;
    }
}

/// Linearly interpolate `prev_isp` and `curr_isp` into 4 subframe ISP vectors
/// using the 3GPP TS 26.190 weights `[0.45, 0.80, 0.96, 1.00]`.
pub(crate) fn interpolate_isp(
    prev_isp: &[f32; LP_ORDER],
    curr_isp: &[f32; LP_ORDER],
    out: &mut [[f32; LP_ORDER]; 4],
) {
    for (sf, &w) in ISFP_INTER.iter().enumerate() {
        let one_minus_w = 1.0 - w;
        for i in 0..LP_ORDER {
            out[sf][i] = one_minus_w * prev_isp[i] + w * curr_isp[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 5-split (36-bit, WB660) and 7-split (46-bit, WB885..WB2385) ISF VQ.
// ---------------------------------------------------------------------------

/// Decode a 36-bit 5-split ISF vector (`WB660`) and update MA prediction history.
pub(crate) fn decode_isf_36b(
    indices: [u16; 5],
    prev_res: &mut [f32; LP_ORDER],
    isf_out: &mut [f32; LP_ORDER],
) {
    let mut res = [0.0_f32; LP_ORDER];
    let r0 = DICO1_ISF[(indices[0] as usize) & 0xFF];
    let r1 = DICO2_ISF[(indices[1] as usize) & 0xFF];
    let r21 = DICO21_ISF_36B[(indices[2] as usize) & 0x7F];
    let r22 = DICO22_ISF_36B[(indices[3] as usize) & 0x7F];
    let r23 = DICO23_ISF_36B[(indices[4] as usize) & 0x3F];

    for i in 0..9 {
        res[i] = r0[i] as f32;
    }
    for i in 0..7 {
        res[9 + i] = r1[i] as f32;
    }
    for i in 0..5 {
        res[i] += r21[i] as f32;
    }
    for i in 0..4 {
        res[5 + i] += r22[i] as f32;
    }
    for i in 0..7 {
        res[9 + i] += r23[i] as f32;
    }

    for i in 0..LP_ORDER {
        let q = res[i] * ISF_Q15_SCALE;
        isf_out[i] = (ISF_MEAN[i] as f32) * ISF_Q15_SCALE + PRED_FACTOR * prev_res[i] + q;
        prev_res[i] = q;
    }
    stabilize_isf(isf_out, MIN_ISF_SPACING);
}

/// Decode a 46-bit 7-split ISF vector (`WB885..WB2385`) and update MA history.
pub(crate) fn decode_isf_46b(
    indices: [u16; 7],
    prev_res: &mut [f32; LP_ORDER],
    isf_out: &mut [f32; LP_ORDER],
) {
    let mut res = [0.0_f32; LP_ORDER];
    let r0 = DICO1_ISF[(indices[0] as usize) & 0xFF];
    let r1 = DICO2_ISF[(indices[1] as usize) & 0xFF];
    let r21 = DICO21_ISF[(indices[2] as usize) & 0x3F];
    let r22 = DICO22_ISF[(indices[3] as usize) & 0x7F];
    let r23 = DICO23_ISF[(indices[4] as usize) & 0x7F];
    let r24 = DICO24_ISF[(indices[5] as usize) & 0x1F];
    let r25 = DICO25_ISF[(indices[6] as usize) & 0x1F];

    for i in 0..9 {
        res[i] = r0[i] as f32;
    }
    for i in 0..7 {
        res[9 + i] = r1[i] as f32;
    }
    for i in 0..3 {
        res[i] += r21[i] as f32;
        res[3 + i] += r22[i] as f32;
        res[6 + i] += r23[i] as f32;
        res[9 + i] += r24[i] as f32;
    }
    for i in 0..4 {
        res[12 + i] += r25[i] as f32;
    }

    for i in 0..LP_ORDER {
        let q = res[i] * ISF_Q15_SCALE;
        isf_out[i] = (ISF_MEAN[i] as f32) * ISF_Q15_SCALE + PRED_FACTOR * prev_res[i] + q;
        prev_res[i] = q;
    }
    stabilize_isf(isf_out, MIN_ISF_SPACING);
}

/// Helper: find nearest codebook row in squared Euclidean distance.
#[inline]
fn nearest_row<const N: usize>(target: &[f32], cb: &[[i16; N]]) -> usize {
    let mut best_idx = 0usize;
    let mut best_err = f32::MAX;
    for (idx, row) in cb.iter().enumerate() {
        let mut err = 0.0_f32;
        for (k, &c) in row.iter().enumerate() {
            let d = target[k] - (c as f32);
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_idx = idx;
        }
    }
    best_idx
}

/// Quantize a normalized ISF vector using 36-bit 5-split VQ (`WB660`).
pub(crate) fn encode_isf_36b(
    target_isf: &[f32; LP_ORDER],
    prev_res: &mut [f32; LP_ORDER],
    isf_q: &mut [f32; LP_ORDER],
) -> [u16; 5] {
    let mut t = [0.0_f32; LP_ORDER];
    for i in 0..LP_ORDER {
        let pred = (ISF_MEAN[i] as f32) * ISF_Q15_SCALE + PRED_FACTOR * prev_res[i];
        t[i] = (target_isf[i] - pred) * 32_768.0;
    }

    let i0 = nearest_row(&t[0..9], &DICO1_ISF);
    let i1 = nearest_row(&t[9..16], &DICO2_ISF);
    for k in 0..9 {
        t[k] -= DICO1_ISF[i0][k] as f32;
    }
    for k in 0..7 {
        t[9 + k] -= DICO2_ISF[i1][k] as f32;
    }

    let i2 = nearest_row(&t[0..5], &DICO21_ISF_36B);
    let i3 = nearest_row(&t[5..9], &DICO22_ISF_36B);
    let i4 = nearest_row(&t[9..16], &DICO23_ISF_36B);
    let indices = [i0 as u16, i1 as u16, i2 as u16, i3 as u16, i4 as u16];
    decode_isf_36b(indices, prev_res, isf_q);
    indices
}

/// Quantize a normalized ISF vector using 46-bit 7-split VQ (`WB885..WB2385`).
pub(crate) fn encode_isf_46b(
    target_isf: &[f32; LP_ORDER],
    prev_res: &mut [f32; LP_ORDER],
    isf_q: &mut [f32; LP_ORDER],
) -> [u16; 7] {
    let mut t = [0.0_f32; LP_ORDER];
    for i in 0..LP_ORDER {
        let pred = (ISF_MEAN[i] as f32) * ISF_Q15_SCALE + PRED_FACTOR * prev_res[i];
        t[i] = (target_isf[i] - pred) * 32_768.0;
    }

    let i0 = nearest_row(&t[0..9], &DICO1_ISF);
    let i1 = nearest_row(&t[9..16], &DICO2_ISF);
    for k in 0..9 {
        t[k] -= DICO1_ISF[i0][k] as f32;
    }
    for k in 0..7 {
        t[9 + k] -= DICO2_ISF[i1][k] as f32;
    }

    let i2 = nearest_row(&t[0..3], &DICO21_ISF);
    let i3 = nearest_row(&t[3..6], &DICO22_ISF);
    let i4 = nearest_row(&t[6..9], &DICO23_ISF);
    let i5 = nearest_row(&t[9..12], &DICO24_ISF);
    let i6 = nearest_row(&t[12..16], &DICO25_ISF);
    let indices = [
        i0 as u16, i1 as u16, i2 as u16, i3 as u16, i4 as u16, i5 as u16, i6 as u16,
    ];
    decode_isf_46b(indices, prev_res, isf_q);
    indices
}

/// Decode a 28-bit 5-split comfort-noise ISF vector from a Mode 9 SID frame.
pub(crate) fn decode_isf_noise(indices: [u8; 5], isf_out: &mut [f32; LP_ORDER]) {
    let r0 = DICO1_ISF_NOISE[(indices[0] as usize) & 0x3F];
    let r1 = DICO2_ISF_NOISE[(indices[1] as usize) & 0x3F];
    let r2 = DICO3_ISF_NOISE[(indices[2] as usize) & 0x3F];
    let r3 = DICO4_ISF_NOISE[(indices[3] as usize) & 0x1F];
    let r4 = DICO5_ISF_NOISE[(indices[4] as usize) & 0x1F];

    for i in 0..2 {
        isf_out[i] = ((MEAN_ISF_NOISE[i] + r0[i]) as f32) * ISF_Q15_SCALE;
    }
    for i in 0..3 {
        isf_out[2 + i] = ((MEAN_ISF_NOISE[2 + i] + r1[i]) as f32) * ISF_Q15_SCALE;
        isf_out[5 + i] = ((MEAN_ISF_NOISE[5 + i] + r2[i]) as f32) * ISF_Q15_SCALE;
    }
    for i in 0..4 {
        isf_out[8 + i] = ((MEAN_ISF_NOISE[8 + i] + r3[i]) as f32) * ISF_Q15_SCALE;
        isf_out[12 + i] = ((MEAN_ISF_NOISE[12 + i] + r4[i]) as f32) * ISF_Q15_SCALE;
    }
    stabilize_isf(isf_out, MIN_ISF_SPACING);
}

/// Quantize a comfort-noise ISF vector using the 28-bit 5-split SID codebook.
pub(crate) fn encode_isf_noise(target_isf: &[f32; LP_ORDER]) -> [u8; 5] {
    let mut t = [0.0_f32; LP_ORDER];
    for i in 0..LP_ORDER {
        t[i] = target_isf[i] * 32_768.0 - (MEAN_ISF_NOISE[i] as f32);
    }
    [
        nearest_row(&t[0..2], &DICO1_ISF_NOISE) as u8,
        nearest_row(&t[2..5], &DICO2_ISF_NOISE) as u8,
        nearest_row(&t[5..8], &DICO3_ISF_NOISE) as u8,
        nearest_row(&t[8..12], &DICO4_ISF_NOISE) as u8,
        nearest_row(&t[12..16], &DICO5_ISF_NOISE) as u8,
    ]
}
