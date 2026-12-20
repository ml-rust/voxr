//! Stateful zero-allocation 4:5 upsampling (`12.8 kHz -> 16 kHz`) and 5:4
//! decimation (`16 kHz -> 12.8 kHz`) for AMR-WB.

use core::f32::consts::PI;

use crate::amr_wb::tables::{FRAME_SIZE_12K8, FRAME_SIZE_16K, UPS_FIR_LEN, UPSAMPLE_FIR};

/// Number of polyphase taps used by the 5:4 decimator.
const DEC_FIR_LEN: usize = 24;
/// Number of distinct fractional phases in the 5:4 decimator (`0, 0.25, 0.5, 0.75`).
const DEC_PHASES: usize = 4;

/// Stateful 4:5 interpolator (`256 -> 320` samples per 20 ms frame) using the
/// 3GPP TS 26.190 `UPSAMPLE_FIR` polyphase filter.
pub(crate) struct Upsampler12k8To16k {
    mem: [f32; UPS_FIR_LEN],
}

impl Default for Upsampler12k8To16k {
    fn default() -> Self {
        Self::new()
    }
}

impl Upsampler12k8To16k {
    pub(crate) const fn new() -> Self {
        Self {
            mem: [0.0; UPS_FIR_LEN],
        }
    }

    #[inline]
    fn push_sample(&mut self, x: f32) {
        self.mem.copy_within(1..UPS_FIR_LEN, 0);
        self.mem[UPS_FIR_LEN - 1] = x;
    }

    #[inline]
    fn dot_phase(&self, phase: usize) -> f32 {
        let coeffs = &UPSAMPLE_FIR[phase];
        let mut sum = 0.0_f32;
        for i in 0..UPS_FIR_LEN {
            sum += self.mem[i] * coeffs[i];
        }
        sum
    }

    /// Upsample one 20 ms frame (`256` samples @ 12.8 kHz -> `320` samples @ 16 kHz).
    pub(crate) fn process(
        &mut self,
        input: &[f32; FRAME_SIZE_12K8],
        output: &mut [f32; FRAME_SIZE_16K],
    ) {
        // Uniform +0.8-sample grid:
        //   after x0: mem[11] (pos 11.0), UPSAMPLE_FIR[0] (pos 11.8)
        //   after x1: UPSAMPLE_FIR[1] (pos 12.6)
        //   after x2: UPSAMPLE_FIR[2] (pos 13.4)
        //   after x3: UPSAMPLE_FIR[3] (pos 14.2)
        let (in_chunks, _) = input.as_chunks::<4>();
        let (out_chunks, _) = output.as_chunks_mut::<5>();
        for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
            self.push_sample(inp[0]);
            out[0] = self.mem[11];
            out[1] = self.dot_phase(0);

            self.push_sample(inp[1]);
            out[2] = self.dot_phase(1);

            self.push_sample(inp[2]);
            out[3] = self.dot_phase(2);

            self.push_sample(inp[3]);
            out[4] = self.dot_phase(3);
        }
    }
}

/// Stateful 5:4 decimator (`320 -> 256` samples per 20 ms frame) using a
/// Blackman-windowed sinc polyphase low-pass filter (`fc = 6.2 kHz`).
pub(crate) struct Decimator16kTo12k8 {
    mem: [f32; DEC_FIR_LEN],
    coeffs: [[f32; DEC_FIR_LEN]; DEC_PHASES],
}

impl Default for Decimator16kTo12k8 {
    fn default() -> Self {
        Self::new()
    }
}

impl Decimator16kTo12k8 {
    pub(crate) fn new() -> Self {
        let mut coeffs = [[0.0_f32; DEC_FIR_LEN]; DEC_PHASES];
        // Cutoff ratio normalized to 16 kHz Nyquist (8 kHz): 6.2 / 8.0 = 0.775.
        let cutoff = 0.775_f32;
        let center = (DEC_FIR_LEN as f32 - 1.0) * 0.5;
        let denom = (DEC_FIR_LEN - 1) as f32;

        for (p, row) in coeffs.iter_mut().enumerate() {
            let frac = (p as f32) * 0.25;
            let mut sum = 0.0_f32;
            for (i, dst) in row.iter_mut().enumerate() {
                let t = (i as f32) - center - frac;
                let sinc = if t.abs() < 1.0e-6 {
                    cutoff
                } else {
                    let arg = PI * t;
                    sin_approx(cutoff * arg) / arg
                };
                // Blackman window over [0, DEC_FIR_LEN - 1].
                let u = 2.0 * PI * (i as f32) / denom;
                let win = 0.42 - 0.5 * cos_approx(u) + 0.08 * cos_approx(2.0 * u);
                let val = sinc * win;
                *dst = val;
                sum += val;
            }
            if sum.abs() > 1.0e-6 {
                let inv = 1.0 / sum;
                for dst in row.iter_mut() {
                    *dst *= inv;
                }
            }
        }

        Self {
            mem: [0.0; DEC_FIR_LEN],
            coeffs,
        }
    }

    #[inline]
    fn push_sample(&mut self, x: f32) {
        self.mem.copy_within(1..DEC_FIR_LEN, 0);
        self.mem[DEC_FIR_LEN - 1] = x;
    }

    #[inline]
    fn dot_phase(&self, phase: usize) -> f32 {
        let coeffs = &self.coeffs[phase];
        let mut sum = 0.0_f32;
        for i in 0..DEC_FIR_LEN {
            sum += self.mem[i] * coeffs[i];
        }
        sum
    }

    /// Decimate one 20 ms frame (`320` samples @ 16 kHz -> `256` samples @ 12.8 kHz).
    pub(crate) fn process(
        &mut self,
        input: &[f32; FRAME_SIZE_16K],
        output: &mut [f32; FRAME_SIZE_12K8],
    ) {
        // Uniform +1.25-sample grid across each 5-sample input group:
        //   after x0: phase 0 (0.00)
        //   after x1: phase 1 (1.25)
        //   after x2: phase 2 (2.50)
        //   after x3: phase 3 (3.75)
        //   after x4: (advance delay line to align next x0 at 5.00)
        let (in_chunks, _) = input.as_chunks::<5>();
        let (out_chunks, _) = output.as_chunks_mut::<4>();
        for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
            self.push_sample(inp[0]);
            out[0] = self.dot_phase(0);

            self.push_sample(inp[1]);
            out[1] = self.dot_phase(1);

            self.push_sample(inp[2]);
            out[2] = self.dot_phase(2);

            self.push_sample(inp[3]);
            out[3] = self.dot_phase(3);

            self.push_sample(inp[4]);
        }
    }
}

/// `#![no_std]` cosine approximation for FIR coefficient initialization.
#[inline]
fn cos_approx(x: f32) -> f32 {
    crate::amr_wb::isf::cos_f32(x)
}

/// `#![no_std]` sine approximation for FIR coefficient initialization.
#[inline]
fn sin_approx(x: f32) -> f32 {
    crate::amr_wb::isf::cos_f32(x - core::f32::consts::FRAC_PI_2)
}
