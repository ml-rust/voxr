//! Zero-allocation polyphase FIR streaming resampler for `{8, 12, 16, 24, 48} kHz`.

use crate::Error;
use crate::resample::tables::{MAX_TAPS_PER_PHASE, lookup_high, lookup_voip};
use crate::sample::{f32_to_i16, i16_to_f32};

/// Quality profile for [`StreamingResampler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResampleQuality {
    /// Low-latency telephony profile (`K = 32` taps per low-rate sample, `> 72 dB` stopband).
    Voip,
    /// High-rejection profile (`K = 64` taps per low-rate sample, `> 96 dB` stopband).
    High,
}

/// Stateful, allocation-free polyphase FIR resampler for telephony/ML rates.
///
/// Supports every ordered pair in `{8000, 12000, 16000, 24000, 48000}` Hz:
/// 1:1 bypass and all 20 rational `L:M` ratios. All filter tables are static
/// `const` slices and history is stored inline, so processing performs zero
/// heap allocations and compiles under `#![no_std]`.
#[derive(Debug, Clone)]
pub struct StreamingResampler {
    from_rate: u32,
    to_rate: u32,
    l: u32,
    m: u32,
    proto_len: usize,
    taps_per_phase: usize,
    coeffs: &'static [f32],
    history: [f32; MAX_TAPS_PER_PHASE],
    phase: u32,
}

// Compile-time assertion that StreamingResampler is Send.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<StreamingResampler>();
};

fn is_supported_rate(rate: u32) -> bool {
    matches!(rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000)
}

const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl StreamingResampler {
    /// Create a streaming resampler between supported rates in `{8, 12, 16, 24, 48} kHz`.
    ///
    /// Returns [`Error::InvalidConfig`] when either sample rate is unsupported.
    pub fn new(from_rate: u32, to_rate: u32, quality: ResampleQuality) -> Result<Self, Error> {
        if !is_supported_rate(from_rate) {
            return Err(Error::InvalidConfig {
                arg: "from_rate",
                reason: "must be one of 8000, 12000, 16000, 24000, or 48000 Hz",
            });
        }
        if !is_supported_rate(to_rate) {
            return Err(Error::InvalidConfig {
                arg: "to_rate",
                reason: "must be one of 8000, 12000, 16000, 24000, or 48000 Hz",
            });
        }

        if from_rate == to_rate {
            return Ok(Self {
                from_rate,
                to_rate,
                l: 1,
                m: 1,
                proto_len: 1,
                taps_per_phase: 1,
                coeffs: &[1.0],
                history: [0.0; MAX_TAPS_PER_PHASE],
                phase: 0,
            });
        }

        let g = gcd(from_rate, to_rate);
        let l = to_rate / g;
        let m = from_rate / g;

        let table = match quality {
            ResampleQuality::Voip => lookup_voip(l, m),
            ResampleQuality::High => lookup_high(l, m),
        }
        .ok_or(Error::InvalidConfig {
            arg: "to_rate",
            reason: "unsupported resampling ratio",
        })?;

        Ok(Self {
            from_rate,
            to_rate,
            l,
            m,
            proto_len: table.proto_len,
            taps_per_phase: table.taps_per_phase,
            coeffs: table.coeffs,
            history: [0.0; MAX_TAPS_PER_PHASE],
            phase: 0,
        })
    }

    /// Input sample rate in Hz.
    #[inline]
    #[must_use]
    pub fn from_rate(&self) -> u32 {
        self.from_rate
    }

    /// Output sample rate in Hz.
    #[inline]
    #[must_use]
    pub fn to_rate(&self) -> u32 {
        self.to_rate
    }

    /// Exact number of output samples that will be produced for `input_len` input samples
    /// at the current phase accumulator state.
    #[inline]
    #[must_use]
    pub fn output_len(&self, input_len: usize) -> usize {
        if self.from_rate == self.to_rate {
            return input_len;
        }
        let l = self.l as usize;
        let m = self.m as usize;
        let phase = self.phase as usize;
        let total_proto = match input_len.checked_mul(l) {
            Some(v) => v,
            None => return usize::MAX,
        };
        if phase >= total_proto {
            return 0;
        }
        ((total_proto - 1 - phase) / m) + 1
    }

    /// Exact linear-phase group delay in output samples: `(N_proto - 1) / (2 * M)`.
    #[inline]
    #[must_use]
    pub fn group_delay_samples(&self) -> f32 {
        if self.from_rate == self.to_rate {
            return 0.0;
        }
        (self.proto_len - 1) as f32 / (2.0 * self.m as f32)
    }

    /// Clear filter history and reset the phase accumulator to zero.
    pub fn reset(&mut self) {
        let hist_len = self.taps_per_phase.saturating_sub(1);
        self.history[..hist_len].fill(0.0);
        self.phase = 0;
    }

    /// Resample `input` `f32` samples into `output`, returning the sample count written.
    ///
    /// Returns [`Error::BufferTooSmall`] and leaves internal state untouched if
    /// `output.len() < self.output_len(input.len())`.
    pub fn process_f32(&mut self, input: &[f32], output: &mut [f32]) -> Result<usize, Error> {
        let needed = self.output_len(input.len());
        if output.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: output.len(),
            });
        }
        if input.is_empty() {
            return Ok(0);
        }
        if self.from_rate == self.to_rate {
            output[..input.len()].copy_from_slice(input);
            return Ok(input.len());
        }

        let l = self.l as usize;
        let m = self.m as usize;
        let taps = self.taps_per_phase;
        let hist_len = taps - 1;
        let total_proto = match input.len().checked_mul(l) {
            Some(v) => v,
            None => {
                return Err(Error::BufferTooSmall {
                    needed: usize::MAX,
                    provided: output.len(),
                });
            }
        };
        let mut k = self.phase as usize;
        let mut out_idx = 0usize;

        while k < total_proto {
            let n = k / l;
            let p = k % l;
            let coeff = &self.coeffs[p * taps..(p + 1) * taps];

            let acc = if n >= hist_len {
                let start = n - hist_len;
                dot_f32(&input[start..=n], coeff)
            } else {
                let from_hist = hist_len - n;
                let h_start = hist_len - from_hist;
                let a = dot_f32(&self.history[h_start..hist_len], &coeff[..from_hist]);
                let b = dot_f32(&input[..=n], &coeff[from_hist..]);
                a + b
            };

            output[out_idx] = acc;
            out_idx += 1;
            k += m;
        }

        self.phase = (k - total_proto) as u32;
        self.push_history_f32(input, hist_len);
        Ok(out_idx)
    }

    /// Resample `input` `i16` samples into `output`, returning the sample count written.
    ///
    /// Returns [`Error::BufferTooSmall`] and leaves internal state untouched if
    /// `output.len() < self.output_len(input.len())`.
    pub fn process_i16(&mut self, input: &[i16], output: &mut [i16]) -> Result<usize, Error> {
        let needed = self.output_len(input.len());
        if output.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: output.len(),
            });
        }
        if input.is_empty() {
            return Ok(0);
        }
        if self.from_rate == self.to_rate {
            output[..input.len()].copy_from_slice(input);
            return Ok(input.len());
        }

        let l = self.l as usize;
        let m = self.m as usize;
        let taps = self.taps_per_phase;
        let hist_len = taps - 1;
        let total_proto = match input.len().checked_mul(l) {
            Some(v) => v,
            None => {
                return Err(Error::BufferTooSmall {
                    needed: usize::MAX,
                    provided: output.len(),
                });
            }
        };
        let mut k = self.phase as usize;
        let mut out_idx = 0usize;

        while k < total_proto {
            let n = k / l;
            let p = k % l;
            let coeff = &self.coeffs[p * taps..(p + 1) * taps];

            let acc = if n >= hist_len {
                let start = n - hist_len;
                dot_i16(&input[start..=n], coeff)
            } else {
                let from_hist = hist_len - n;
                let h_start = hist_len - from_hist;
                let a = dot_f32(&self.history[h_start..hist_len], &coeff[..from_hist]);
                let b = dot_i16(&input[..=n], &coeff[from_hist..]);
                a + b
            };

            output[out_idx] = f32_to_i16(acc);
            out_idx += 1;
            k += m;
        }

        self.phase = (k - total_proto) as u32;
        self.push_history_i16(input, hist_len);
        Ok(out_idx)
    }

    #[inline]
    fn push_history_f32(&mut self, input: &[f32], hist_len: usize) {
        if hist_len == 0 {
            return;
        }
        if input.len() >= hist_len {
            let start = input.len() - hist_len;
            self.history[..hist_len].copy_from_slice(&input[start..]);
        } else {
            let keep = hist_len - input.len();
            self.history.copy_within(input.len()..hist_len, 0);
            self.history[keep..hist_len].copy_from_slice(input);
        }
    }

    #[inline]
    fn push_history_i16(&mut self, input: &[i16], hist_len: usize) {
        if hist_len == 0 {
            return;
        }
        if input.len() >= hist_len {
            let start = input.len() - hist_len;
            for (dst, &src) in self.history[..hist_len]
                .iter_mut()
                .zip(input[start..].iter())
            {
                *dst = i16_to_f32(src);
            }
        } else {
            let keep = hist_len - input.len();
            self.history.copy_within(input.len()..hist_len, 0);
            for (dst, &src) in self.history[keep..hist_len].iter_mut().zip(input.iter()) {
                *dst = i16_to_f32(src);
            }
        }
    }
}

#[inline]
fn dot_f32(samples: &[f32], coeffs: &[f32]) -> f32 {
    let n = samples.len().min(coeffs.len());
    let mut acc = [0.0_f32; 8];
    let (s_chunks, s_rem) = samples[..n].as_chunks::<8>();
    let (c_chunks, c_rem) = coeffs[..n].as_chunks::<8>();
    for (s, c) in s_chunks.iter().zip(c_chunks.iter()) {
        for i in 0..8 {
            acc[i] += s[i] * c[i];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&s, &c) in s_rem.iter().zip(c_rem.iter()) {
        sum += s * c;
    }
    sum
}

#[inline]
fn dot_i16(samples: &[i16], coeffs: &[f32]) -> f32 {
    let n = samples.len().min(coeffs.len());
    let mut acc = [0.0_f32; 8];
    let (s_chunks, s_rem) = samples[..n].as_chunks::<8>();
    let (c_chunks, c_rem) = coeffs[..n].as_chunks::<8>();
    for (s, c) in s_chunks.iter().zip(c_chunks.iter()) {
        for i in 0..8 {
            acc[i] += i16_to_f32(s[i]) * c[i];
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (&s, &c) in s_rem.iter().zip(c_rem.iter()) {
        sum += i16_to_f32(s) * c;
    }
    sum
}
