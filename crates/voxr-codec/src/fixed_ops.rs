//! Saturating 16-bit and 32-bit fixed-point arithmetic primitives following
//! ITU-T G.191 / G.729 / 3GPP basic operator semantics.
//!
//! All functions are `#![no_std]`, branch-minimal, and free of heap allocation.

/// Saturate a 32-bit accumulator into the signed 16-bit range `[-32768, 32767]`.
#[inline]
#[must_use]
pub const fn saturate(x: i32) -> i16 {
    if x > i16::MAX as i32 {
        i16::MAX
    } else if x < i16::MIN as i32 {
        i16::MIN
    } else {
        x as i16
    }
}

/// Saturating 16-bit addition.
#[inline]
#[must_use]
pub const fn add(a: i16, b: i16) -> i16 {
    a.saturating_add(b)
}

/// Saturating 16-bit subtraction.
#[inline]
#[must_use]
pub const fn sub(a: i16, b: i16) -> i16 {
    a.saturating_sub(b)
}

/// Saturating 16-bit absolute value (`abs_s(i16::MIN) == i16::MAX`).
#[inline]
#[must_use]
pub const fn abs_s(x: i16) -> i16 {
    if x == i16::MIN {
        i16::MAX
    } else if x < 0 {
        -x
    } else {
        x
    }
}

/// Saturating 16-bit negation (`negate(i16::MIN) == i16::MAX`).
#[inline]
#[must_use]
pub const fn negate(x: i16) -> i16 {
    if x == i16::MIN { i16::MAX } else { -x }
}

/// Saturating 16-bit arithmetic left shift (negative shift shifts right).
#[inline]
#[must_use]
pub const fn shl(x: i16, shift: i16) -> i16 {
    if shift < 0 {
        if shift <= -15 {
            shr(x, 15)
        } else {
            shr(x, -shift)
        }
    } else if shift == 0 || x == 0 {
        x
    } else if shift >= 15 {
        if x > 0 { i16::MAX } else { i16::MIN }
    } else {
        saturate((x as i32) << shift)
    }
}

/// 16-bit arithmetic right shift (negative shift shifts left with saturation).
#[inline]
#[must_use]
pub const fn shr(x: i16, shift: i16) -> i16 {
    if shift < 0 {
        if shift <= -15 {
            shl(x, 15)
        } else {
            shl(x, -shift)
        }
    } else if shift >= 15 {
        if x < 0 { -1 } else { 0 }
    } else {
        x >> shift
    }
}

/// 16-bit arithmetic right shift with rounding.
#[inline]
#[must_use]
pub const fn shr_r(x: i16, shift: i16) -> i16 {
    if shift > 15 {
        0
    } else if shift <= 0 {
        shr(x, shift)
    } else {
        let shifted = shr(x, shift);
        if (x & (1i16 << (shift - 1))) != 0 {
            add(shifted, 1)
        } else {
            shifted
        }
    }
}

/// Fractional Q15 multiplication (`(a * b) >> 15`), saturating `i16::MIN * i16::MIN`.
#[inline]
#[must_use]
pub const fn mult(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        i16::MAX
    } else {
        (((a as i32) * (b as i32)) >> 15) as i16
    }
}

/// Fractional Q15 multiplication with rounding.
#[inline]
#[must_use]
pub const fn mult_r(a: i16, b: i16) -> i16 {
    if a == i16::MIN && b == i16::MIN {
        i16::MAX
    } else {
        (((a as i32) * (b as i32) + 0x4000) >> 15) as i16
    }
}

/// Saturating 32-bit addition.
#[inline]
#[must_use]
pub const fn l_add(a: i32, b: i32) -> i32 {
    a.saturating_add(b)
}

/// Saturating 32-bit subtraction.
#[inline]
#[must_use]
pub const fn l_sub(a: i32, b: i32) -> i32 {
    a.saturating_sub(b)
}

/// Saturating 32-bit absolute value (`l_abs(i32::MIN) == i32::MAX`).
#[inline]
#[must_use]
pub const fn l_abs(x: i32) -> i32 {
    if x == i32::MIN {
        i32::MAX
    } else if x < 0 {
        -x
    } else {
        x
    }
}

/// Saturating 32-bit negation (`l_negate(i32::MIN) == i32::MAX`).
#[inline]
#[must_use]
pub const fn l_negate(x: i32) -> i32 {
    if x == i32::MIN { i32::MAX } else { -x }
}

/// Fractional 16x16->32 multiplication (`2 * a * b`), saturating
/// `l_mult(i16::MIN, i16::MIN)` to `i32::MAX`.
#[inline]
#[must_use]
pub const fn l_mult(a: i16, b: i16) -> i32 {
    if a == i16::MIN && b == i16::MIN {
        i32::MAX
    } else {
        ((a as i32) * (b as i32)) << 1
    }
}

/// Saturating multiply-accumulate: `acc + l_mult(a, b)`.
#[inline]
#[must_use]
pub const fn l_mac(acc: i32, a: i16, b: i16) -> i32 {
    l_add(acc, l_mult(a, b))
}

/// Saturating multiply-subtract: `acc - l_mult(a, b)`.
#[inline]
#[must_use]
pub const fn l_msu(acc: i32, a: i16, b: i16) -> i32 {
    l_sub(acc, l_mult(a, b))
}

/// Saturating 32-bit arithmetic left shift (negative shift shifts right).
#[inline]
#[must_use]
pub const fn l_shl(x: i32, shift: i16) -> i32 {
    if shift < 0 {
        if shift <= -31 {
            l_shr(x, 31)
        } else {
            l_shr(x, -shift)
        }
    } else if shift == 0 || x == 0 {
        x
    } else if shift >= 31 {
        if x > 0 { i32::MAX } else { i32::MIN }
    } else {
        let wide = (x as i64) << shift;
        if wide > i32::MAX as i64 {
            i32::MAX
        } else if wide < i32::MIN as i64 {
            i32::MIN
        } else {
            wide as i32
        }
    }
}

/// 32-bit arithmetic right shift (negative shift shifts left with saturation).
#[inline]
#[must_use]
pub const fn l_shr(x: i32, shift: i16) -> i32 {
    if shift < 0 {
        if shift <= -31 {
            l_shl(x, 31)
        } else {
            l_shl(x, -shift)
        }
    } else if shift >= 31 {
        if x < 0 { -1 } else { 0 }
    } else {
        x >> shift
    }
}

/// 32-bit arithmetic right shift with rounding.
#[inline]
#[must_use]
pub const fn l_shr_r(x: i32, shift: i16) -> i32 {
    if shift > 31 {
        0
    } else if shift <= 0 {
        l_shr(x, shift)
    } else {
        let shifted = l_shr(x, shift);
        if (x & (1i32 << (shift - 1))) != 0 {
            l_add(shifted, 1)
        } else {
            shifted
        }
    }
}

/// Round the upper 16 bits of a 32-bit word (`extract_h(l_add(x, 0x8000))`).
#[inline]
#[must_use]
pub const fn round_s(x: i32) -> i16 {
    extract_h(l_add(x, 0x0000_8000))
}

/// Number of left shifts needed to normalize a 16-bit signed value.
#[inline]
#[must_use]
pub const fn norm_s(x: i16) -> i16 {
    if x == 0 {
        0
    } else if x == -1 {
        15
    } else {
        let mag = if x < 0 { !x } else { x };
        (mag as u16).leading_zeros() as i16 - 1
    }
}

/// Number of left shifts needed to normalize a 32-bit signed value.
#[inline]
#[must_use]
pub const fn norm_l(x: i32) -> i16 {
    if x == 0 {
        0
    } else if x == -1 {
        31
    } else {
        let mag = if x < 0 { !x } else { x };
        (mag as u32).leading_zeros() as i16 - 1
    }
}

/// Fractional unsigned division returning Q15 result for `0 <= num <= den`, `den > 0`.
#[inline]
#[must_use]
pub const fn div_s(num: i16, den: i16) -> i16 {
    if num <= 0 || den <= 0 {
        return 0;
    }
    if num >= den {
        return i16::MAX;
    }
    let mut l_num = num as i32;
    let l_denom = den as i32;
    let mut result = 0i16;
    let mut i = 0;
    while i < 15 {
        result <<= 1;
        l_num <<= 1;
        if l_num >= l_denom {
            l_num -= l_denom;
            result += 1;
        }
        i += 1;
    }
    result
}

/// Deposit a 16-bit word into the high half of a 32-bit word (zero low half).
#[inline]
#[must_use]
pub const fn l_deposit_h(x: i16) -> i32 {
    (x as i32) << 16
}

/// Sign-extend a 16-bit word into a 32-bit word.
#[inline]
#[must_use]
pub const fn l_deposit_l(x: i16) -> i32 {
    x as i32
}

/// Extract the upper 16 bits of a 32-bit word.
#[inline]
#[must_use]
pub const fn extract_h(x: i32) -> i16 {
    (x >> 16) as i16
}

/// Extract the lower 16 bits of a 32-bit word.
#[inline]
#[must_use]
pub const fn extract_l(x: i32) -> i16 {
    x as i16
}

/// Split a 32-bit double-precision word into `(hi, lo)` where `x = hi * 2^16 + lo * 2`.
#[inline]
#[must_use]
pub const fn l_extract(x: i32) -> (i16, i16) {
    let hi = extract_h(x);
    let lo = extract_l(l_shr(l_sub(x, l_deposit_h(hi)), 1));
    (hi, lo)
}

/// Double-precision 32x32 fractional multiply returning the upper 32 bits.
#[inline]
#[must_use]
pub const fn mpy_32(hi1: i16, lo1: i16, hi2: i16, lo2: i16) -> i32 {
    let mut acc = l_mult(hi1, hi2);
    acc = l_mac(acc, mult(hi1, lo2), 1);
    acc = l_mac(acc, mult(lo1, hi2), 1);
    acc
}

/// Double-precision 32x16 fractional multiply returning a 32-bit result.
#[inline]
#[must_use]
pub const fn mpy_32_16(hi: i16, lo: i16, n: i16) -> i32 {
    let mut acc = l_mult(hi, n);
    acc = l_mac(acc, mult(lo, n), 1);
    acc
}

/// Piecewise-linear lookup table for `1 / sqrt(x)` on `[0.25, 1.0]` in Q15.
/// Index `k` corresponds to `x = 0.25 + k / 64`.
const TAB_INV_SQRT: [i16; 49] = [
    32767, 31790, 30894, 30070, 29309, 28602, 27945, 27330, 26755, 26214, 25705, 25225, 24770,
    24339, 23930, 23541, 23170, 22817, 22479, 22155, 21845, 21548, 21263, 20988, 20724, 20470,
    20225, 19988, 19760, 19539, 19326, 19119, 18919, 18725, 18536, 18354, 18176, 18004, 17837,
    17674, 17515, 17361, 17211, 17064, 16921, 16782, 16646, 16514, 16384,
];

/// Piecewise-linear lookup table for `log2(x)` on `[1.0, 2.0]` in Q15.
/// Index `k` corresponds to `x = 1.0 + k / 32`.
const TAB_LOG2: [i16; 33] = [
    0, 1455, 2866, 4236, 5568, 6863, 8124, 9352, 10549, 11716, 12855, 13967, 15054, 16117, 17156,
    18172, 19167, 20142, 21097, 22033, 22951, 23852, 24735, 25603, 26455, 27291, 28113, 28922,
    29716, 30497, 31266, 32023, 32767,
];

/// Piecewise-linear lookup table for `2^f` on `[0.0, 1.0]` in Q15.
/// Index `k` corresponds to `f = k / 32`.
const TAB_POW2: [i16; 33] = [
    16384, 16743, 17109, 17484, 17867, 18258, 18658, 19066, 19484, 19911, 20347, 20792, 21247,
    21713, 22188, 22674, 23170, 23678, 24196, 24726, 25268, 25821, 26386, 26964, 27554, 28158,
    28774, 29405, 30048, 30706, 31379, 32066, 32767,
];

/// Approximate `1 / sqrt(x)` for positive Q31 input using G.729 table interpolation.
#[must_use]
pub fn inv_sqrt(x: i32) -> i32 {
    if x <= 0 {
        return 0x3FFF_FFFF;
    }
    let mut exp = norm_l(x);
    let mut mant = l_shl(x, exp);
    exp = sub(30, exp);
    if (exp & 1) == 0 {
        mant = l_shr(mant, 1);
    }
    exp = shr(exp, 1);

    // mant is in [0x2000_0000, 0x7FFF_FFFF] representing [0.25, 1.0) in Q31.
    let idx = sub(extract_l(l_shr(mant, 25)), 16);
    let frac = extract_l(l_shr(mant, 10) & 0x7FFF);
    let idx_u = idx.clamp(0, 47) as usize;

    let mut y = l_deposit_h(TAB_INV_SQRT[idx_u]);
    let diff = sub(TAB_INV_SQRT[idx_u], TAB_INV_SQRT[idx_u + 1]);
    y = l_msu(y, diff, frac);
    l_shr(y, exp)
}

/// Approximate `log2(x)` for positive `i32` input as `(exponent, fraction_q15)`.
#[must_use]
pub fn log2(x: i32) -> (i16, i16) {
    if x <= 0 {
        return (0, 0);
    }
    let exp = norm_l(x);
    let mant = l_shl(x, exp);
    let exponent = sub(30, exp);

    // mant is in [0x4000_0000, 0x7FFF_FFFF] representing [1.0, 2.0) in Q30.
    let idx = sub(extract_l(l_shr(mant, 25)), 32);
    let frac = extract_l(l_shr(mant, 10) & 0x7FFF);
    let idx_u = idx.clamp(0, 31) as usize;

    let mut y = l_deposit_h(TAB_LOG2[idx_u]);
    let diff = sub(TAB_LOG2[idx_u + 1], TAB_LOG2[idx_u]);
    y = l_mac(y, diff, frac);
    (exponent, extract_h(y))
}

/// Approximate `2^(exponent + fraction / 32768)` as a 32-bit integer.
#[must_use]
pub fn pow2(exponent: i16, fraction: i16) -> i32 {
    let frac_u = fraction & 0x7FFF;
    let idx = shr(frac_u, 10).clamp(0, 31) as usize;
    let a = shl(frac_u & 0x03FF, 5);

    let mut y = l_deposit_h(TAB_POW2[idx]);
    let diff = sub(TAB_POW2[idx + 1], TAB_POW2[idx]);
    y = l_mac(y, diff, a);
    let shift = sub(30, exponent);
    if exponent >= 31 {
        i32::MAX
    } else {
        l_shr(y, shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saturation_edges_16bit() {
        assert_eq!(saturate(i32::MAX), i16::MAX);
        assert_eq!(saturate(i32::MIN), i16::MIN);
        assert_eq!(add(i16::MAX, 1), i16::MAX);
        assert_eq!(add(i16::MIN, -1), i16::MIN);
        assert_eq!(sub(i16::MIN, 1), i16::MIN);
        assert_eq!(sub(i16::MAX, -1), i16::MAX);
        assert_eq!(abs_s(i16::MIN), i16::MAX);
        assert_eq!(abs_s(-123), 123);
        assert_eq!(negate(i16::MIN), i16::MAX);
        assert_eq!(negate(123), -123);
    }

    #[test]
    fn saturation_edges_32bit_and_mult() {
        assert_eq!(l_add(i32::MAX, 1), i32::MAX);
        assert_eq!(l_add(i32::MIN, -1), i32::MIN);
        assert_eq!(l_sub(i32::MIN, 1), i32::MIN);
        assert_eq!(l_sub(i32::MAX, -1), i32::MAX);
        assert_eq!(l_abs(i32::MIN), i32::MAX);
        assert_eq!(l_negate(i32::MIN), i32::MAX);
        assert_eq!(l_mult(i16::MIN, i16::MIN), i32::MAX);
        assert_eq!(mult(i16::MIN, i16::MIN), i16::MAX);
        assert_eq!(mult_r(i16::MIN, i16::MIN), i16::MAX);
        assert_eq!(l_mac(i32::MAX - 1, 10, 10), i32::MAX);
        assert_eq!(l_msu(i32::MIN + 1, 10, 10), i32::MIN);
        assert_eq!(round_s(0x7FFF_8000), i16::MAX);
        assert_eq!(round_s(0x0001_8000), 2);
        assert_eq!(round_s(0x0001_7FFF), 1);
    }

    #[test]
    fn shifts_norms_and_div() {
        assert_eq!(shl(1, 15), i16::MAX);
        assert_eq!(shl(-1, 15), i16::MIN);
        assert_eq!(shr(-1, 15), -1);
        assert_eq!(shr(1, 15), 0);
        assert_eq!(shr_r(3, 1), 2);
        assert_eq!(shr_r(-3, 1), -1);
        assert_eq!(l_shl(1, 31), i32::MAX);
        assert_eq!(l_shl(-1, 31), i32::MIN);
        assert_eq!(l_shr(-1, 31), -1);
        assert_eq!(l_shr_r(3, 1), 2);
        assert_eq!(norm_s(0), 0);
        assert_eq!(norm_s(1), 14);
        assert_eq!(norm_s(-1), 15);
        assert_eq!(norm_s(0x4000), 0);
        assert_eq!(norm_s(i16::MIN), 0);
        assert_eq!(norm_l(0), 0);
        assert_eq!(norm_l(1), 30);
        assert_eq!(norm_l(-1), 31);
        assert_eq!(norm_l(0x4000_0000), 0);
        assert_eq!(norm_l(i32::MIN), 0);
        assert_eq!(div_s(0, 100), 0);
        assert_eq!(div_s(100, 100), i16::MAX);
        assert_eq!(div_s(1, 2), 16384);
        assert_eq!(div_s(1, 4), 8192);
        assert_eq!(div_s(3, 4), 24576);
    }

    #[test]
    fn double_precision_and_transcendentals() {
        let (hi, lo) = l_extract(0x1234_5678);
        assert_eq!(hi, 0x1234);
        assert_eq!(lo, 0x2B3C);
        assert_eq!(l_deposit_h(0x1234), 0x1234_0000);
        assert_eq!(l_deposit_l(-5), -5);
        assert_eq!(extract_h(0x1234_5678), 0x1234);
        assert_eq!(extract_l(0x1234_5678), 0x5678);
        let p = mpy_32(0x4000, 0, 0x4000, 0);
        assert_eq!(p, 0x2000_0000);
        assert_eq!(mpy_32_16(0x4000, 0, 0x4000), 0x2000_0000);

        let (exp, frac) = log2(1 << 20);
        assert_eq!(exp, 20);
        assert_eq!(frac, 0);
        let p2 = pow2(10, 0);
        assert_eq!(p2, 1 << 10);
        let inv = inv_sqrt(0x4000_0000);
        assert!(inv > 0);
    }
}
