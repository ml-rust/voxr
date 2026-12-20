//! `no_std`-compatible PCM sample conversions between `f32` and `i16`.

use crate::Error;

/// Convert a normalized `f32` sample in `[-1.0, 1.0]` to `i16`.
///
/// Contract:
/// - Non-finite inputs (`NaN`, `+Inf`, `-Inf`) map to `0`.
/// - Finite values are scaled by `32_768.0`, clamped to
///   `[-32_768.0, 32_767.0]`, and rounded with ties away from zero without
///   calling `f32::round()`.
#[inline]
#[must_use]
pub fn f32_to_i16(x: f32) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let scaled = (x * 32_768.0).clamp(-32_768.0, 32_767.0);
    let rounded = if scaled >= 0.0 {
        scaled + 0.5
    } else {
        scaled - 0.5
    };
    rounded as i16
}

/// Clamp an unscaled `f32` PCM sample to `[-32_768.0, 32_767.0]` and round with
/// ties away from zero to `i16`. Non-finite inputs map to `0`.
#[cfg(any(feature = "g711", feature = "g722"))]
#[inline]
pub(crate) fn clamp_to_i16(v: f32) -> i16 {
    if !v.is_finite() {
        return 0;
    }
    let clamped = v.clamp(-32_768.0, 32_767.0);
    let rounded = if clamped >= 0.0 {
        clamped + 0.5
    } else {
        clamped - 0.5
    };
    rounded as i16
}

/// Convert a signed 16-bit PCM sample to normalized `f32` in `[-1.0, 0.9999695]`.
#[inline]
#[must_use]
pub fn i16_to_f32(s: i16) -> f32 {
    s as f32 * (1.0 / 32_768.0)
}

/// Convert a slice of `f32` samples into `output` using [`f32_to_i16`].
///
/// Returns [`Error::BufferTooSmall`] and leaves `output` unchanged when
/// `output.len() < input.len()`.
pub fn f32_slice_to_i16(input: &[f32], output: &mut [i16]) -> Result<usize, Error> {
    if output.len() < input.len() {
        return Err(Error::BufferTooSmall {
            needed: input.len(),
            provided: output.len(),
        });
    }
    for (dst, &src) in output.iter_mut().zip(input.iter()) {
        *dst = f32_to_i16(src);
    }
    Ok(input.len())
}

/// Convert a slice of `i16` samples into `output` using [`i16_to_f32`].
///
/// Returns [`Error::BufferTooSmall`] and leaves `output` unchanged when
/// `output.len() < input.len()`.
pub fn i16_slice_to_f32(input: &[i16], output: &mut [f32]) -> Result<usize, Error> {
    if output.len() < input.len() {
        return Err(Error::BufferTooSmall {
            needed: input.len(),
            provided: output.len(),
        });
    }
    for (dst, &src) in output.iter_mut().zip(input.iter()) {
        *dst = i16_to_f32(src);
    }
    Ok(input.len())
}
