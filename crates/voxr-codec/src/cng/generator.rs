//! RFC 3389 comfort noise generator with Levinson-Durbin step-up,
//! 12th-order all-pole synthesis, and smooth RMS energy interpolation.

use crate::cng::payload::{CnPayload, MAX_CN_ORDER, MAX_RC};
use crate::f32_to_i16;

const DEFAULT_SEED: u64 = 0x1234_5678_9ABC_DEF0;
const SMOOTH_ALPHA: f32 = 0.02;
const LN_10: f64 = core::f64::consts::LN_10;
const LN_2: f64 = core::f64::consts::LN_2;

/// Compute `exp(-x)` for `x >= 0.0` using range reduction and a 20-term Taylor
/// series, staying purely in `core`.
const fn exp_neg(x: f64) -> f64 {
    let k = (x / LN_2 + 0.5) as u64;
    let r = -(x - (k as f64) * LN_2);
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut n = 1u32;
    while n <= 20 {
        term *= r / (n as f64);
        sum += term;
        n += 1;
    }
    if k >= 63 {
        0.0
    } else {
        sum / ((1u64 << k) as f64)
    }
}

/// Exact `10^(-level / 20)` RMS lookup table for all 128 `-dBov` values.
pub(crate) const DBOV_TO_RMS: [f32; 128] = {
    let mut table = [0.0_f32; 128];
    let mut level = 0usize;
    while level < 128 {
        let exponent = (level as f64) * (LN_10 / 20.0);
        table[level] = exp_neg(exponent) as f32;
        level += 1;
    }
    table
};

/// Pure-`core` square root using Newton-Raphson iterations in `f64`.
#[inline]
pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    let xf = x as f64;
    let mut y = f64::from_bits((xf.to_bits() >> 1) + 0x1ff7_a3dc_c000_0000);
    y = 0.5 * (y + xf / y);
    y = 0.5 * (y + xf / y);
    y = 0.5 * (y + xf / y);
    y = 0.5 * (y + xf / y);
    y as f32
}

/// Stateful, allocation-free RFC 3389 comfort noise generator.
pub struct CngGenerator {
    seed: u64,
    rng_state: u64,
    target_rms: f32,
    current_rms: f32,
    filter_gain: f32,
    lpc_coeffs: [f32; MAX_CN_ORDER],
    order: usize,
    history: [f32; MAX_CN_ORDER],
}

impl Default for CngGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl CngGenerator {
    /// Create a generator with a deterministic default seed and silence state.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_seed(DEFAULT_SEED)
    }

    /// Create a generator with an explicit PRNG seed.
    ///
    /// A zero seed is replaced with a fixed non-zero constant because
    /// xorshift64 requires a non-zero state.
    #[must_use]
    pub const fn with_seed(seed: u64) -> Self {
        let state = if seed == 0 { DEFAULT_SEED } else { seed };
        Self {
            seed: state,
            rng_state: state,
            target_rms: 0.0,
            current_rms: 0.0,
            filter_gain: 1.0,
            lpc_coeffs: [0.0; MAX_CN_ORDER],
            order: 0,
            history: [0.0; MAX_CN_ORDER],
        }
    }

    /// Update synthesis energy and spectral envelope from a [`CnPayload`].
    pub fn update(&mut self, payload: &CnPayload) {
        let level = (payload.noise_level_dbov & 0x7F) as usize;
        self.target_rms = DBOV_TO_RMS[level];

        let order = payload.order.min(MAX_CN_ORDER);
        let mut a = [0.0_f32; MAX_CN_ORDER];
        let mut tmp = [0.0_f32; MAX_CN_ORDER];
        let mut gain_sq = 1.0_f32;

        for m in 0..order {
            let raw = payload.reflection_coeffs[m];
            let km = if raw.is_finite() {
                raw.clamp(-MAX_RC, MAX_RC)
            } else {
                0.0
            };
            a[m] = km;
            for i in 0..m {
                tmp[i] = a[i] - km * a[m - 1 - i];
            }
            a[..m].copy_from_slice(&tmp[..m]);
            gain_sq *= 1.0 - km * km;
        }

        self.lpc_coeffs = a;
        self.order = order;
        self.filter_gain = sqrt_f32(gain_sq.max(1e-6));
    }

    /// Synthesize comfort noise samples into `out` as normalized `f32`.
    pub fn generate_f32(&mut self, out: &mut [f32]) {
        for sample in out.iter_mut() {
            *sample = self.next_sample();
        }
    }

    /// Synthesize comfort noise samples into `out` as 16-bit PCM.
    pub fn generate_i16(&mut self, out: &mut [i16]) {
        for sample in out.iter_mut() {
            *sample = f32_to_i16(self.next_sample());
        }
    }

    /// Reset generator energy, filter history, and PRNG state.
    pub fn reset(&mut self) {
        self.rng_state = self.seed;
        self.target_rms = 0.0;
        self.current_rms = 0.0;
        self.filter_gain = 1.0;
        self.lpc_coeffs.fill(0.0);
        self.order = 0;
        self.history.fill(0.0);
    }

    #[inline]
    fn next_sample(&mut self) -> f32 {
        self.current_rms += (self.target_rms - self.current_rms) * SMOOTH_ALPHA;

        // Sum three uniform [-0.5, 0.5] draws scaled by 2.0: zero-mean,
        // unit-variance, bounded excitation.
        let excite = (self.next_uniform() + self.next_uniform() + self.next_uniform())
            * 2.0
            * self.filter_gain;

        let mut y = excite;
        for i in 0..self.order {
            y += self.lpc_coeffs[i] * self.history[i];
        }
        if !y.is_finite() {
            y = 0.0;
            self.history.fill(0.0);
        }

        if self.order > 0 {
            self.history.copy_within(0..self.order - 1, 1);
            self.history[0] = y;
        }

        (y * self.current_rms).clamp(-1.0, 1.0)
    }

    #[inline]
    fn next_uniform(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        // Map top 24 bits to [-0.5, 0.5].
        let norm = (x >> 40) as f32 * (1.0 / 16_777_216.0);
        norm - 0.5
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<CngGenerator>();
};
