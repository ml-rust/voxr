//! RFC 3389 comfort noise analyzer extracting `-dBov` energy and optional
//! Levinson-Durbin reflection coefficients from inactive speech frames.

use crate::cng::generator::{DBOV_TO_RMS, sqrt_f32};
use crate::cng::payload::{CnPayload, MAX_CN_ORDER, MAX_RC};
use crate::i16_to_f32;

const MIN_ENERGY: f32 = 1e-12;

/// Allocation-free RFC 3389 comfort noise parameter analyzer.
#[derive(Debug, Clone, Copy)]
pub struct CngAnalyzer {
    order: usize,
}

impl Default for CngAnalyzer {
    fn default() -> Self {
        Self::new(0)
    }
}

impl CngAnalyzer {
    /// Create a new analyzer producing up to `order` reflection coefficients.
    ///
    /// Values above [`MAX_CN_ORDER`] are clamped to `12`.
    #[must_use]
    pub const fn new(order: usize) -> Self {
        let clamped = if order > MAX_CN_ORDER {
            MAX_CN_ORDER
        } else {
            order
        };
        Self { order: clamped }
    }

    /// Analyze an inactive 16-bit PCM frame into a [`CnPayload`].
    #[must_use]
    pub fn analyze_i16(&self, pcm: &[i16]) -> CnPayload {
        if pcm.is_empty() {
            return CnPayload::default();
        }
        let mut energy = 0.0_f32;
        for &s in pcm {
            let x = i16_to_f32(s);
            energy += x * x;
        }
        let rms = sqrt_f32(energy / pcm.len() as f32);
        let noise_level_dbov = rms_to_dbov(rms);

        let mut autocorr = [0.0_f32; MAX_CN_ORDER + 1];
        let max_lag = self.order.min(pcm.len().saturating_sub(1));
        for (lag, r_slot) in autocorr[..=max_lag].iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for n in lag..pcm.len() {
                sum += i16_to_f32(pcm[n]) * i16_to_f32(pcm[n - lag]);
            }
            *r_slot = sum;
        }

        let (reflection_coeffs, order) = levinson_durbin(&autocorr, max_lag);
        CnPayload {
            noise_level_dbov,
            reflection_coeffs,
            order,
        }
    }

    /// Analyze an inactive normalized `f32` frame into a [`CnPayload`].
    #[must_use]
    pub fn analyze_f32(&self, pcm: &[f32]) -> CnPayload {
        if pcm.is_empty() {
            return CnPayload::default();
        }
        let mut energy = 0.0_f32;
        for &s in pcm {
            let x = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            energy += x * x;
        }
        let rms = sqrt_f32(energy / pcm.len() as f32);
        let noise_level_dbov = rms_to_dbov(rms);

        let mut autocorr = [0.0_f32; MAX_CN_ORDER + 1];
        let max_lag = self.order.min(pcm.len().saturating_sub(1));
        for (lag, r_slot) in autocorr[..=max_lag].iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for n in lag..pcm.len() {
                let a = if pcm[n].is_finite() {
                    pcm[n].clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let b = if pcm[n - lag].is_finite() {
                    pcm[n - lag].clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                sum += a * b;
            }
            *r_slot = sum;
        }

        let (reflection_coeffs, order) = levinson_durbin(&autocorr, max_lag);
        CnPayload {
            noise_level_dbov,
            reflection_coeffs,
            order,
        }
    }
}

/// Map linear RMS amplitude in `[0.0, 1.0]` to the nearest RFC 3389 `-dBov`
/// integer in `0..=127` using the precomputed `DBOV_TO_RMS` table.
fn rms_to_dbov(rms: f32) -> u8 {
    if !rms.is_finite() || rms <= DBOV_TO_RMS[127] {
        return 127;
    }
    if rms >= DBOV_TO_RMS[0] {
        return 0;
    }
    let mut lo = 0usize;
    let mut hi = 127usize;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if rms >= DBOV_TO_RMS[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let d_lo = DBOV_TO_RMS[lo] - rms;
    let d_hi = rms - DBOV_TO_RMS[hi];
    if d_lo <= d_hi { lo as u8 } else { hi as u8 }
}

/// Compute Levinson-Durbin reflection coefficients from autocorrelation lags.
fn levinson_durbin(r: &[f32; MAX_CN_ORDER + 1], max_order: usize) -> ([f32; MAX_CN_ORDER], usize) {
    let mut k = [0.0_f32; MAX_CN_ORDER];
    if max_order == 0 || r[0] <= MIN_ENERGY {
        return (k, 0);
    }

    let mut a = [0.0_f32; MAX_CN_ORDER];
    let mut tmp = [0.0_f32; MAX_CN_ORDER];
    let mut err = r[0];
    let mut actual_order = 0usize;

    for m in 0..max_order {
        if err <= MIN_ENERGY {
            break;
        }
        let mut acc = r[m + 1];
        for i in 0..m {
            acc -= a[i] * r[m - i];
        }
        let km = (acc / err).clamp(-MAX_RC, MAX_RC);
        k[m] = km;
        a[m] = km;
        for i in 0..m {
            tmp[i] = a[i] - km * a[m - 1 - i];
        }
        a[..m].copy_from_slice(&tmp[..m]);
        err *= 1.0 - km * km;
        actual_order = m + 1;
    }

    (k, actual_order)
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CngAnalyzer>();
};
