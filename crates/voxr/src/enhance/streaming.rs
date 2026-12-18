//! Causal streaming speech denoiser using IMCRA noise tracking and OM-LSA gain.
//!
//! Selects a power-of-2 STFT size (`256` at <=12 kHz, `512` at <=24 kHz, `1024`
//! at <=48 kHz, `2048` above 48 kHz) with a 50% hop and a Princen-Bradley
//! square-root Hann window pair. Input and output FIFOs align arbitrary caller
//! chunk sizes to the hop with zero heap allocation in
//! [`StreamingDenoiser::process_chunk_into`].

use std::f64::consts::{EULER_GAMMA, TAU};

use crate::enhance::highpass::HighpassFilter;
use crate::error::{Error, Result};

const EPS: f64 = 1e-16;
const GAMMA_MAX: f64 = 1e4;
const XI_MIN: f64 = 1e-4;
const XI_MAX: f64 = 1e4;

const ALPHA_S: f64 = 0.85;
const ALPHA_P: f64 = 0.20;
const ALPHA_D: f64 = 0.85;
const B_MIN: f64 = 1.6;
const SUB_WINDOW_COUNT: usize = 8;

fn stft_geometry(sample_rate: u32) -> (usize, usize) {
    let fft_size = if sample_rate <= 12_000 {
        256
    } else if sample_rate <= 24_000 {
        512
    } else if sample_rate <= 48_000 {
        1024
    } else {
        2048
    };
    (fft_size, fft_size / 2)
}

/// Config for [`StreamingDenoiser`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamingDenoiserOptions {
    /// Optional 2nd-order Butterworth high-pass corner in Hz before STFT.
    ///
    /// Removes DC offset, desk rumble, and mains hum below the voice band.
    /// Set to `None` to bypass high-pass filtering.
    pub highpass_hz: Option<f64>,
    /// Minimum spectral gain floor in dB (finite, `<= 0.0`).
    ///
    /// Bounds attenuation during pauses to limit musical noise.
    pub gain_floor_db: f32,
    /// Decision-directed a priori SNR smoothing factor in `(0.0, 1.0)`.
    pub alpha_dd: f32,
    /// Sliding minimum-statistics window length in 16 ms reference frames (`>= 4`).
    ///
    /// Default `64` spans 1.024 s at 16 kHz (256-sample hop) and is scaled
    /// proportionally by hop duration at other sample rates.
    pub noise_window_frames: usize,
}

impl Default for StreamingDenoiserOptions {
    fn default() -> Self {
        Self {
            highpass_hz: Some(75.0),
            gain_floor_db: -20.0,
            alpha_dd: 0.96,
            noise_window_frames: 64,
        }
    }
}

fn validate_options(
    sample_rate: u32,
    opts: &StreamingDenoiserOptions,
) -> Result<Option<HighpassFilter>> {
    if sample_rate == 0 {
        return Err(Error::InvalidArgument {
            arg: "sample_rate",
            reason: "sample_rate must be greater than 0".to_string(),
        });
    }
    let highpass = match opts.highpass_hz {
        Some(hz) => Some(HighpassFilter::new(sample_rate, hz)?),
        None => None,
    };
    if !opts.gain_floor_db.is_finite() || opts.gain_floor_db > 0.0 {
        return Err(Error::InvalidArgument {
            arg: "gain_floor_db",
            reason: format!(
                "gain_floor_db must be finite and <= 0.0, got {}",
                opts.gain_floor_db
            ),
        });
    }
    if !opts.alpha_dd.is_finite() || opts.alpha_dd <= 0.0 || opts.alpha_dd >= 1.0 {
        return Err(Error::InvalidArgument {
            arg: "alpha_dd",
            reason: format!("alpha_dd must be in (0.0, 1.0), got {}", opts.alpha_dd),
        });
    }
    if opts.noise_window_frames < 4 {
        return Err(Error::InvalidArgument {
            arg: "noise_window_frames",
            reason: format!(
                "noise_window_frames must be >= 4, got {}",
                opts.noise_window_frames
            ),
        });
    }
    Ok(highpass)
}

/// Pre-allocated radix-2 Cooley-Tukey FFT for power-of-2 real frames.
struct Radix2Fft {
    fft_size: usize,
    num_bins: usize,
    bit_rev: Vec<usize>,
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
    scratch_re: Vec<f64>,
    scratch_im: Vec<f64>,
}

impl Radix2Fft {
    fn new(fft_size: usize) -> Self {
        debug_assert!(fft_size.is_power_of_two() && fft_size >= 4);
        let log2 = fft_size.trailing_zeros();
        let shift = usize::BITS - log2;
        let bit_rev = (0..fft_size).map(|i| i.reverse_bits() >> shift).collect();
        let half = fft_size / 2;
        let mut twiddle_re = Vec::with_capacity(half);
        let mut twiddle_im = Vec::with_capacity(half);
        for k in 0..half {
            let angle = -TAU * (k as f64) / (fft_size as f64);
            twiddle_re.push(angle.cos());
            twiddle_im.push(angle.sin());
        }
        Self {
            fft_size,
            num_bins: half + 1,
            bit_rev,
            twiddle_re,
            twiddle_im,
            scratch_re: vec![0.0; fft_size],
            scratch_im: vec![0.0; fft_size],
        }
    }

    fn run_in_place(&mut self) {
        let n = self.fft_size;
        let mut half = 1;
        while half < n {
            let len = half * 2;
            let stride = n / len;
            let mut start = 0;
            while start < n {
                for j in 0..half {
                    let tw_idx = j * stride;
                    let w_re = self.twiddle_re[tw_idx];
                    let w_im = self.twiddle_im[tw_idx];
                    let even = start + j;
                    let odd = even + half;
                    let o_re = self.scratch_re[odd];
                    let o_im = self.scratch_im[odd];
                    let t_re = w_re * o_re - w_im * o_im;
                    let t_im = w_re * o_im + w_im * o_re;
                    let u_re = self.scratch_re[even];
                    let u_im = self.scratch_im[even];
                    self.scratch_re[even] = u_re + t_re;
                    self.scratch_im[even] = u_im + t_im;
                    self.scratch_re[odd] = u_re - t_re;
                    self.scratch_im[odd] = u_im - t_im;
                }
                start += len;
            }
            half = len;
        }
    }

    fn rfft(&mut self, time_frame: &[f64], out_re: &mut [f64], out_im: &mut [f64]) {
        for i in 0..self.fft_size {
            self.scratch_re[i] = time_frame[self.bit_rev[i]];
            self.scratch_im[i] = 0.0;
        }
        self.run_in_place();
        out_re[..self.num_bins].copy_from_slice(&self.scratch_re[..self.num_bins]);
        out_im[..self.num_bins].copy_from_slice(&self.scratch_im[..self.num_bins]);
    }

    fn irfft(&mut self, in_re: &[f64], in_im: &[f64], time_out: &mut [f64]) {
        let n = self.fft_size;
        let nyquist = n / 2;
        for i in 0..n {
            let k = self.bit_rev[i];
            let (re, im) = if k == 0 || k == nyquist {
                (in_re[k], 0.0)
            } else if k < nyquist {
                (in_re[k], -in_im[k])
            } else {
                let m = n - k;
                (in_re[m], in_im[m])
            };
            self.scratch_re[i] = re;
            self.scratch_im[i] = im;
        }
        self.run_in_place();
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            time_out[i] = self.scratch_re[i] * inv_n;
        }
    }
}

/// Causal sub-window sliding minimum tracker across frequency bins.
struct SubWindowMinTracker {
    num_bins: usize,
    sub_count_max: usize,
    sub_len: usize,
    sub_mins: Vec<f64>,
    completed_min: Vec<f64>,
    cur_min: Vec<f64>,
    s_min: Vec<f64>,
    sub_idx: usize,
    sub_pos: usize,
    filled_subs: usize,
    seeded: bool,
}

impl SubWindowMinTracker {
    fn new(num_bins: usize, window_frames: usize) -> Self {
        let sub_count_max = window_frames.min(SUB_WINDOW_COUNT);
        let sub_len = window_frames.div_ceil(sub_count_max).max(1);
        Self {
            num_bins,
            sub_count_max,
            sub_len,
            sub_mins: vec![0.0; sub_count_max * num_bins],
            completed_min: vec![f64::INFINITY; num_bins],
            cur_min: vec![0.0; num_bins],
            s_min: vec![0.0; num_bins],
            sub_idx: 0,
            sub_pos: 0,
            filled_subs: 0,
            seeded: false,
        }
    }

    fn reset(&mut self) {
        self.sub_mins.fill(0.0);
        self.completed_min.fill(f64::INFINITY);
        self.cur_min.fill(0.0);
        self.s_min.fill(0.0);
        self.sub_idx = 0;
        self.sub_pos = 0;
        self.filled_subs = 0;
        self.seeded = false;
    }

    fn recompute_completed_min(&mut self) {
        self.completed_min.fill(f64::INFINITY);
        for m in 0..self.filled_subs {
            if self.filled_subs == self.sub_count_max && m == self.sub_idx {
                continue;
            }
            let row = &self.sub_mins[m * self.num_bins..(m + 1) * self.num_bins];
            for k in 0..self.num_bins {
                self.completed_min[k] = self.completed_min[k].min(row[k]);
            }
        }
    }

    fn update(&mut self, s: &[f64]) {
        if !self.seeded {
            self.cur_min.copy_from_slice(s);
            self.s_min.copy_from_slice(s);
            self.completed_min.fill(f64::INFINITY);
            self.sub_idx = 0;
            self.sub_pos = 1;
            self.filled_subs = 0;
            self.seeded = true;
            return;
        }

        if self.sub_pos >= self.sub_len {
            let offset = self.sub_idx * self.num_bins;
            self.sub_mins[offset..offset + self.num_bins].copy_from_slice(&self.cur_min);
            self.sub_idx = (self.sub_idx + 1) % self.sub_count_max;
            self.filled_subs = (self.filled_subs + 1).min(self.sub_count_max);
            self.cur_min.copy_from_slice(s);
            self.sub_pos = 1;
            self.recompute_completed_min();
        } else {
            for k in 0..self.num_bins {
                self.cur_min[k] = self.cur_min[k].min(s[k]);
            }
            self.sub_pos += 1;
        }

        for k in 0..self.num_bins {
            self.s_min[k] = self.completed_min[k].min(self.cur_min[k]);
        }
    }
}

/// Rational/polynomial approximation of exponential integral E_1(v) for v > 0.
fn expint_e1(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    if v > 50.0 {
        return 0.0;
    }
    let v = v.max(1e-12);
    if v <= 1.0 {
        let poly = ((((0.001_078_57 * v - 0.009_760_04) * v + 0.055_199_68) * v - 0.249_910_55)
            * v
            + 0.999_991_93)
            * v
            - EULER_GAMMA;
        (-v.ln() + poly).max(0.0)
    } else {
        let num = (((v + 8.573_328_740_1) * v + 18.059_016_973_0) * v + 8.634_760_892_5) * v
            + 0.267_773_734_3;
        let den = (((v + 9.573_322_345_4) * v + 25.632_956_148_6) * v + 21.099_653_082_7) * v
            + 3.958_496_922_8;
        ((num / den) * (-v).exp() / v).max(0.0)
    }
}

/// Causal streaming speech denoiser.
///
/// Combines an optional 2nd-order Butterworth high-pass filter, IMCRA causal
/// minimum-statistics noise PSD tracking, and Ephraim-Malah OM-LSA spectral
/// gain estimation over sample-rate-scaled STFT frames with a 50% hop.
///
/// Accepts arbitrary input chunk lengths (including empty and single-sample
/// chunks) and emits the exact same sample count per call with zero heap
/// allocation in [`StreamingDenoiser::process_chunk_into`].
pub struct StreamingDenoiser {
    sample_rate: u32,
    fft_size: usize,
    hop_length: usize,
    num_bins: usize,
    out_ring_mask: usize,
    highpass: Option<HighpassFilter>,
    gain_floor: f64,
    ln_gain_floor: f64,
    alpha_dd: f64,

    fft: Radix2Fft,
    window: Vec<f64>,

    input_fifo: Vec<f32>,
    input_len: usize,
    input_prev: Vec<f32>,

    out_ring: Vec<f32>,
    out_head: usize,
    out_len: usize,

    frame_buf: Vec<f64>,
    spec_re: Vec<f64>,
    spec_im: Vec<f64>,
    power: Vec<f64>,
    sf: Vec<f64>,
    s: Vec<f64>,
    p_hat: Vec<f64>,
    lambda_d: Vec<f64>,
    xi: Vec<f64>,
    gamma_curr: Vec<f64>,
    gamma_prev: Vec<f64>,
    gain_prev: Vec<f64>,
    ola_tail: Vec<f64>,

    min_tracker: SubWindowMinTracker,
    frame_count: u64,
}

impl std::fmt::Debug for StreamingDenoiser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamingDenoiser")
            .field("sample_rate", &self.sample_rate)
            .field("fft_size", &self.fft_size)
            .field("hop_length", &self.hop_length)
            .field("gain_floor", &self.gain_floor)
            .field("alpha_dd", &self.alpha_dd)
            .field("frame_count", &self.frame_count)
            .finish_non_exhaustive()
    }
}

impl StreamingDenoiser {
    /// Create a streaming denoiser for `sample_rate` Hz audio with `opts`.
    ///
    /// Returns [`Error::InvalidArgument`] when `sample_rate` is 0 or any field
    /// in `opts` fails validation.
    pub fn new(sample_rate: u32, opts: StreamingDenoiserOptions) -> Result<Self> {
        let highpass = validate_options(sample_rate, &opts)?;
        let (fft_size, hop_length) = stft_geometry(sample_rate);
        let num_bins = fft_size / 2 + 1;
        let out_ring_mask = fft_size - 1;
        let gain_floor = 10.0_f64
            .powf((opts.gain_floor_db as f64) / 20.0)
            .clamp(1e-12, 1.0);
        let ln_gain_floor = gain_floor.ln();
        let alpha_dd = opts.alpha_dd as f64;
        let effective_window_frames = ((opts.noise_window_frames as f64)
            * (sample_rate as f64 / hop_length as f64)
            / (16_000.0 / 256.0))
            .round()
            .max(4.0) as usize;

        let window: Vec<f64> = (0..fft_size)
            .map(|n| (0.5 - 0.5 * (TAU * (n as f64) / (fft_size as f64)).cos()).sqrt())
            .collect();

        Ok(Self {
            sample_rate,
            fft_size,
            hop_length,
            num_bins,
            out_ring_mask,
            highpass,
            gain_floor,
            ln_gain_floor,
            alpha_dd,
            fft: Radix2Fft::new(fft_size),
            window,
            input_fifo: vec![0.0; hop_length],
            input_len: 0,
            input_prev: vec![0.0; hop_length],
            out_ring: vec![0.0; fft_size],
            out_head: 0,
            out_len: hop_length,
            frame_buf: vec![0.0; fft_size],
            spec_re: vec![0.0; num_bins],
            spec_im: vec![0.0; num_bins],
            power: vec![0.0; num_bins],
            sf: vec![0.0; num_bins],
            s: vec![0.0; num_bins],
            p_hat: vec![0.0; num_bins],
            lambda_d: vec![0.0; num_bins],
            xi: vec![0.0; num_bins],
            gamma_curr: vec![0.0; num_bins],
            gamma_prev: vec![0.0; num_bins],
            gain_prev: vec![0.0; num_bins],
            ola_tail: vec![0.0; hop_length],
            min_tracker: SubWindowMinTracker::new(num_bins, effective_window_frames),
            frame_count: 0,
        })
    }

    /// Create a streaming denoiser configured for 16 kHz speech with default options.
    pub fn new_16k() -> Result<Self> {
        Self::new(16_000, StreamingDenoiserOptions::default())
    }

    /// Configured sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// End-to-end algorithmic delay in samples (`fft_size`, e.g. `512` at 16 kHz or `1024` at 48 kHz).
    ///
    /// Sum of the `hop_length` input FIFO latency and the `hop_length`
    /// 50%-overlap synthesis alignment.
    pub fn algorithmic_delay_samples(&self) -> usize {
        self.fft_size
    }

    /// Denoise `samples` and return a newly allocated output buffer of equal length.
    pub fn process_chunk(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; samples.len()];
        self.process_chunk_inner(samples, &mut out);
        out
    }

    /// Denoise `samples` into caller-supplied `out` with zero heap allocation.
    ///
    /// Returns [`Error::InvalidArgument`] when `out.len() != samples.len()`.
    pub fn process_chunk_into(&mut self, samples: &[f32], out: &mut [f32]) -> Result<()> {
        if out.len() != samples.len() {
            return Err(Error::InvalidArgument {
                arg: "out",
                reason: format!(
                    "out length ({}) must match samples length ({})",
                    out.len(),
                    samples.len()
                ),
            });
        }
        self.process_chunk_inner(samples, out);
        Ok(())
    }

    /// Drain the [`Self::algorithmic_delay_samples`] tail samples by feeding zeros
    /// through the OLA synthesis path without updating `min_tracker` or
    /// `lambda_d`, then [`Self::reset`] the denoiser for reuse.
    pub fn flush(&mut self) -> Vec<f32> {
        let delay = self.algorithmic_delay_samples();
        let mut out = vec![0.0f32; delay];
        for out_slot in &mut out {
            self.input_fifo[self.input_len] = 0.0;
            self.input_len += 1;
            if self.input_len == self.hop_length {
                self.process_hop_inner(false);
            }
            *out_slot = self.pop_output();
        }
        self.reset();
        out
    }

    /// Reset all filter, FIFO, OLA, and noise-estimator states without allocating.
    pub fn reset(&mut self) {
        if let Some(hp) = &mut self.highpass {
            hp.reset();
        }
        self.input_fifo.fill(0.0);
        self.input_len = 0;
        self.input_prev.fill(0.0);
        self.out_ring.fill(0.0);
        self.out_head = 0;
        self.out_len = self.hop_length;
        self.frame_buf.fill(0.0);
        self.spec_re.fill(0.0);
        self.spec_im.fill(0.0);
        self.power.fill(0.0);
        self.sf.fill(0.0);
        self.s.fill(0.0);
        self.p_hat.fill(0.0);
        self.lambda_d.fill(0.0);
        self.xi.fill(0.0);
        self.gamma_curr.fill(0.0);
        self.gamma_prev.fill(0.0);
        self.gain_prev.fill(0.0);
        self.ola_tail.fill(0.0);
        self.min_tracker.reset();
        self.frame_count = 0;
    }

    fn process_chunk_inner(&mut self, samples: &[f32], out: &mut [f32]) {
        for (&sample, out_slot) in samples.iter().zip(out.iter_mut()) {
            let finite_in = if sample.is_finite() { sample } else { 0.0 };
            self.input_fifo[self.input_len] = finite_in;
            self.input_len += 1;
            if self.input_len == self.hop_length {
                self.process_hop_inner(true);
            }
            *out_slot = self.pop_output();
        }
    }

    fn push_output(&mut self, value: f32) {
        let idx = (self.out_head + self.out_len) & self.out_ring_mask;
        self.out_ring[idx] = value;
        self.out_len += 1;
    }

    fn pop_output(&mut self) -> f32 {
        let value = self.out_ring[self.out_head];
        self.out_head = (self.out_head + 1) & self.out_ring_mask;
        self.out_len -= 1;
        value
    }

    fn process_hop_inner(&mut self, update_noise: bool) {
        let hop = self.hop_length;
        let num_bins = self.num_bins;
        if let Some(hp) = &mut self.highpass {
            hp.process_in_place(&mut self.input_fifo[..hop]);
        }

        for i in 0..hop {
            self.frame_buf[i] = (self.input_prev[i] as f64) * self.window[i];
            self.frame_buf[hop + i] = (self.input_fifo[i] as f64) * self.window[hop + i];
        }
        self.input_prev.copy_from_slice(&self.input_fifo);
        self.input_len = 0;

        self.fft
            .rfft(&self.frame_buf, &mut self.spec_re, &mut self.spec_im);

        for k in 0..num_bins {
            let re = self.spec_re[k];
            let im = self.spec_im[k];
            self.power[k] = re * re + im * im;
        }

        if update_noise {
            self.sf[0] = 0.5 * self.power[0] + 0.5 * self.power[1];
            for k in 1..(num_bins - 1) {
                self.sf[k] =
                    0.25 * self.power[k - 1] + 0.5 * self.power[k] + 0.25 * self.power[k + 1];
            }
            self.sf[num_bins - 1] = 0.5 * self.power[num_bins - 2] + 0.5 * self.power[num_bins - 1];

            if self.frame_count == 0 {
                self.s.copy_from_slice(&self.sf);
            } else {
                for k in 0..num_bins {
                    self.s[k] = ALPHA_S * self.s[k] + (1.0 - ALPHA_S) * self.sf[k];
                }
            }

            self.min_tracker.update(&self.s);

            if self.frame_count == 0 {
                self.lambda_d.copy_from_slice(&self.power);
                self.p_hat.fill(0.0);
            } else {
                for k in 0..num_bins {
                    let s_r = self.s[k] / (self.min_tracker.s_min[k] * B_MIN + EPS);
                    let t = ((s_r - 1.5) / 2.5).clamp(0.0, 1.0);
                    let p_inst = t * t * (3.0 - 2.0 * t);
                    self.p_hat[k] = ALPHA_P * self.p_hat[k] + (1.0 - ALPHA_P) * p_inst;
                    let p_eff = if s_r >= 4.0 { 1.0 } else { self.p_hat[k] };
                    let alpha_tilde = ALPHA_D + (1.0 - ALPHA_D) * p_eff;
                    self.lambda_d[k] =
                        alpha_tilde * self.lambda_d[k] + (1.0 - alpha_tilde) * self.power[k];
                }
            }
        }

        for k in 0..num_bins {
            let gamma_k = (self.power[k] / (self.lambda_d[k] + EPS)).clamp(0.0, GAMMA_MAX);
            let dd_term = if self.frame_count == 0 {
                0.0
            } else {
                self.alpha_dd * (self.gain_prev[k] * self.gain_prev[k] * self.gamma_prev[k])
            };
            let ml_term = (1.0 - self.alpha_dd) * (gamma_k - 1.0).max(0.0);
            self.xi[k] = (dd_term + ml_term).clamp(XI_MIN, XI_MAX);
            self.gamma_curr[k] = gamma_k;
        }

        for k in 0..num_bins {
            let xi_k = self.xi[k];
            let gamma_k = self.gamma_curr[k];
            let xi_local = if k == 0 {
                0.5 * xi_k + 0.5 * self.xi[1]
            } else if k == num_bins - 1 {
                0.5 * self.xi[k - 1] + 0.5 * xi_k
            } else {
                0.25 * self.xi[k - 1] + 0.5 * xi_k + 0.25 * self.xi[k + 1]
            };

            let p_local = ((xi_local - 0.15) / 0.85).clamp(0.0, 1.0);
            let q = (1.0 - p_local).clamp(0.05, 0.95);

            let ratio = xi_k / (1.0 + xi_k);
            let v = ratio * gamma_k;
            let g_lsa = (ratio * (0.5 * expint_e1(v)).exp()).clamp(self.gain_floor, 1.0);

            let denom = 1.0 + (q / (1.0 - q)) * (1.0 + xi_k) * (-v).exp();
            let p_speech = (1.0 / denom).clamp(0.0, 1.0);
            let g = (p_speech * g_lsa.max(1e-12).ln() + (1.0 - p_speech) * self.ln_gain_floor)
                .exp()
                .clamp(self.gain_floor, 1.0);

            self.spec_re[k] *= g;
            self.spec_im[k] *= g;
            self.gain_prev[k] = g;
            self.gamma_prev[k] = gamma_k;
        }

        self.fft
            .irfft(&self.spec_re, &self.spec_im, &mut self.frame_buf);

        for i in 0..hop {
            let synth_first = self.frame_buf[i] * self.window[i];
            let ready = (self.ola_tail[i] + synth_first) as f32;
            let ready = if ready.is_finite() { ready } else { 0.0 };
            self.push_output(ready);
            self.ola_tail[i] = self.frame_buf[hop + i] * self.window[hop + i];
        }

        self.frame_count += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix2_fft_round_trip_and_parseval_across_sizes() {
        for fft_size in [256usize, 512, 1024, 2048] {
            let num_bins = fft_size / 2 + 1;
            let mut fft = Radix2Fft::new(fft_size);
            let mut time_in = vec![0.0f64; fft_size];
            for (i, slot) in time_in.iter_mut().enumerate() {
                let t = (i as f64) / 16_000.0;
                *slot = 0.6 * (TAU * 150.0 * t).sin()
                    + 0.3 * (TAU * 1100.0 * t).cos()
                    + if i == 37 { 0.5 } else { 0.0 };
            }

            let mut re = vec![0.0f64; num_bins];
            let mut im = vec![0.0f64; num_bins];
            fft.rfft(&time_in, &mut re, &mut im);

            let time_energy: f64 = time_in.iter().map(|&x| x * x).sum();
            let mut spec_energy = re[0] * re[0] + im[0] * im[0];
            for k in 1..(num_bins - 1) {
                spec_energy += 2.0 * (re[k] * re[k] + im[k] * im[k]);
            }
            spec_energy +=
                re[num_bins - 1] * re[num_bins - 1] + im[num_bins - 1] * im[num_bins - 1];
            spec_energy /= fft_size as f64;
            assert!(
                (time_energy - spec_energy).abs() < 1e-10,
                "size {fft_size} Parseval mismatch: time={time_energy}, spec={spec_energy}"
            );

            let mut time_out = vec![0.0f64; fft_size];
            fft.irfft(&re, &im, &mut time_out);
            let max_err = time_in
                .iter()
                .zip(time_out.iter())
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs()));
            assert!(
                max_err < 1e-12,
                "size {fft_size} IFFT round-trip max_err={max_err}"
            );
        }
    }

    #[test]
    fn sqrt_hann_satisfies_princen_bradley_and_sample_rate_scaling() {
        for (rate, expected_fft) in [
            (8_000u32, 256usize),
            (16_000, 512),
            (24_000, 512),
            (48_000, 1024),
            (96_000, 2048),
        ] {
            let denoiser = StreamingDenoiser::new(rate, StreamingDenoiserOptions::default())
                .expect("denoiser");
            assert_eq!(denoiser.algorithmic_delay_samples(), expected_fft);
            let hop = denoiser.hop_length;
            assert_eq!(hop, expected_fft / 2);
            for i in 0..hop {
                let a = denoiser.window[i];
                let b = denoiser.window[i + hop];
                let sum = a * a + b * b;
                assert!(
                    (sum - 1.0).abs() < 1e-14,
                    "rate {rate} Princen-Bradley sum at {i}: {sum}"
                );
            }
        }
    }

    #[test]
    fn streaming_denoiser_is_send_and_sync_and_debug() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<StreamingDenoiser>();

        let denoiser = StreamingDenoiser::new_16k().expect("denoiser");
        let dbg = format!("{denoiser:?}");
        assert!(dbg.contains("StreamingDenoiser"), "{dbg}");
        assert!(dbg.contains("sample_rate: 16000"), "{dbg}");
    }

    #[test]
    fn expint_e1_matches_reference_values() {
        // Reference values from Abramowitz & Stegun / SciPy scipy.special.exp1.
        let cases: &[(f64, f64)] = &[
            (0.01, 4.037_929_576_5),
            (0.1, 1.822_923_958_4),
            (0.5, 0.559_773_594_8),
            (1.0, 0.219_383_934_4),
            (2.0, 0.048_900_510_7),
            (5.0, 0.001_148_295_6),
            (10.0, 4.156_968_929_7e-6),
        ];
        for &(v, expected) in cases {
            let got = expint_e1(v);
            let rel_err = (got - expected).abs() / expected;
            assert!(
                rel_err < 1e-5,
                "E1({v}): got={got}, expected={expected}, rel_err={rel_err}"
            );
        }
        assert_eq!(expint_e1(100.0), 0.0);
        assert_eq!(expint_e1(f64::NAN), 0.0);
        assert_eq!(expint_e1(f64::INFINITY), 0.0);
        assert!(expint_e1(0.0).is_finite());
        assert!(expint_e1(-1.0).is_finite());
    }

    #[test]
    fn rejects_invalid_options() {
        assert!(StreamingDenoiser::new(0, StreamingDenoiserOptions::default()).is_err());
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    highpass_hz: Some(8_000.0),
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    gain_floor_db: 1.0,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    gain_floor_db: f32::NAN,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    alpha_dd: 0.0,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    alpha_dd: 1.0,
                    ..Default::default()
                }
            )
            .is_err()
        );
        assert!(
            StreamingDenoiser::new(
                16_000,
                StreamingDenoiserOptions {
                    noise_window_frames: 3,
                    ..Default::default()
                }
            )
            .is_err()
        );
    }
}
