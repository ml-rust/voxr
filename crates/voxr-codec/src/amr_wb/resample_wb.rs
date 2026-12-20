//! Stateful zero-allocation 4:5 upsampling (`12.8 kHz -> 16 kHz`) and 5:4
//! decimation (`16 kHz -> 12.8 kHz`) for AMR-WB.

use crate::amr_wb::tables::{FRAME_SIZE_12K8, FRAME_SIZE_16K, UPS_FIR_LEN, UPSAMPLE_FIR};

/// Number of polyphase taps used by the 5:4 decimator.
const DEC_FIR_LEN: usize = 24;
/// Number of distinct fractional phases in the 5:4 decimator (`0, 0.25, 0.5, 0.75`).
const DEC_PHASES: usize = 4;

/// Precomputed Blackman-windowed sinc polyphase coefficients for the 5:4
/// decimator (`fc = 6.2 kHz` at `16 kHz` input, unit DC gain per phase).
const DEC_COEFFS: [[f32; DEC_FIR_LEN]; DEC_PHASES] = [
    [
        0.0,
        8.751143e-05,
        -9.005768e-04,
        2.6406862e-03,
        -3.3915697e-03,
        -1.4096365e-03,
        1.5931804e-02,
        -3.7135802e-02,
        4.867869e-02,
        -2.0471841e-02,
        -9.676644e-02,
        5.927372e-01,
        5.927372e-01,
        -9.676644e-02,
        -2.0471841e-02,
        4.867869e-02,
        -3.7135802e-02,
        1.5931804e-02,
        -1.4096365e-03,
        -3.3915697e-03,
        2.6406862e-03,
        -9.005768e-04,
        8.751143e-05,
        0.0,
    ],
    [
        0.0,
        1.7647757e-04,
        -9.530084e-04,
        1.6940791e-03,
        1.1621209e-04,
        -7.686025e-03,
        2.059614e-02,
        -2.9709736e-02,
        1.6826073e-02,
        3.8302645e-02,
        -1.5302227e-01,
        4.0832213e-01,
        7.238753e-01,
        2.3338003e-02,
        -8.420807e-02,
        6.6765584e-02,
        -3.143492e-02,
        4.8803412e-03,
        5.8908635e-03,
        -5.892003e-03,
        2.6759123e-03,
        -5.159797e-04,
        -3.771435e-05,
        0.0,
    ],
    [
        0.0,
        2.0043488e-04,
        -6.712573e-04,
        2.0486602e-04,
        3.3897348e-03,
        -1.0911686e-02,
        1.785601e-02,
        -1.2898046e-02,
        -1.688878e-02,
        7.513109e-02,
        -1.478249e-01,
        2.0672792e-01,
        7.750082e-01,
        1.944026e-01,
        -1.3054647e-01,
        6.213273e-02,
        -1.301897e-02,
        -9.202894e-03,
        1.1665088e-02,
        -6.408708e-03,
        1.7266243e-03,
        8.275701e-05,
        -1.5638383e-04,
        0.0,
    ],
    [
        0.0,
        1.5342268e-04,
        -1.6437648e-04,
        -1.296981e-03,
        5.3342776e-03,
        -1.0186387e-02,
        9.1561135e-03,
        6.9452124e-03,
        -4.1406628e-02,
        8.197_62e-2,
        -9.682156e-02,
        2.5199773e-02,
        7.3502076e-01,
        3.8988966e-01,
        -1.3721703e-01,
        3.216365e-02,
        1.3170339e-02,
        -2.1524603e-02,
        1.3662347e-02,
        -4.583701e-03,
        6.0106206e-05,
        6.9487136e-04,
        -2.254423e-04,
        0.0,
    ],
];

/// Stateful 4:5 interpolator (`256 -> 320` samples per 20 ms frame) using the
/// 3GPP TS 26.190 `UPSAMPLE_FIR` polyphase filter.
pub(crate) struct Upsampler12k8To16k {
    /// Doubled ring buffer so `&self.mem[self.pos..self.pos + UPS_FIR_LEN]` is contiguous.
    mem: [f32; UPS_FIR_LEN * 2],
    pos: usize,
}

impl Default for Upsampler12k8To16k {
    fn default() -> Self {
        Self::new()
    }
}

impl Upsampler12k8To16k {
    pub(crate) const fn new() -> Self {
        Self {
            mem: [0.0; UPS_FIR_LEN * 2],
            pos: 0,
        }
    }

    #[inline]
    fn push_sample(&mut self, x: f32) {
        self.mem[self.pos] = x;
        self.mem[self.pos + UPS_FIR_LEN] = x;
        self.pos = (self.pos + 1) % UPS_FIR_LEN;
    }

    #[inline]
    fn dot_phase(&self, phase: usize) -> f32 {
        let coeffs = &UPSAMPLE_FIR[phase];
        let window = &self.mem[self.pos..self.pos + UPS_FIR_LEN];
        let mut sum = 0.0_f32;
        for (&x, &c) in window.iter().zip(coeffs.iter()) {
            sum += x * c;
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
        //   after x0: mem[pos + 11] (pos 11.0), UPSAMPLE_FIR[0] (pos 11.8)
        //   after x1: UPSAMPLE_FIR[1] (pos 12.6)
        //   after x2: UPSAMPLE_FIR[2] (pos 13.4)
        //   after x3: UPSAMPLE_FIR[3] (pos 14.2)
        let (in_chunks, _) = input.as_chunks::<4>();
        let (out_chunks, _) = output.as_chunks_mut::<5>();
        for (inp, out) in in_chunks.iter().zip(out_chunks.iter_mut()) {
            self.push_sample(inp[0]);
            out[0] = self.mem[self.pos + 11];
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
    /// Doubled ring buffer so `&self.mem[self.pos..self.pos + DEC_FIR_LEN]` is contiguous.
    mem: [f32; DEC_FIR_LEN * 2],
    pos: usize,
}

impl Default for Decimator16kTo12k8 {
    fn default() -> Self {
        Self::new()
    }
}

impl Decimator16kTo12k8 {
    pub(crate) const fn new() -> Self {
        Self {
            mem: [0.0; DEC_FIR_LEN * 2],
            pos: 0,
        }
    }

    #[inline]
    fn push_sample(&mut self, x: f32) {
        self.mem[self.pos] = x;
        self.mem[self.pos + DEC_FIR_LEN] = x;
        self.pos = (self.pos + 1) % DEC_FIR_LEN;
    }

    #[inline]
    fn dot_phase(&self, phase: usize) -> f32 {
        let coeffs = &DEC_COEFFS[phase];
        let window = &self.mem[self.pos..self.pos + DEC_FIR_LEN];
        let mut sum = 0.0_f32;
        for (&x, &c) in window.iter().zip(coeffs.iter()) {
            sum += x * c;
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
