//! Second-order Butterworth high-pass biquad filter.

use biquad::{Biquad, Coefficients, DirectForm2Transposed, Q_BUTTERWORTH_F64, ToHertz, Type};

use crate::error::{Error, Result};

/// Build 2nd-order Butterworth high-pass coefficients for `rate` Hz and `corner_hz`.
///
/// Returns [`Error::InvalidArgument`] when `rate` is zero or `corner_hz` is outside `(0, rate / 2)`.
pub(crate) fn design_highpass(rate: u32, corner_hz: f64) -> Result<Coefficients<f64>> {
    if rate == 0 {
        return Err(Error::InvalidArgument {
            arg: "rate",
            reason: "sample rate is 0".to_string(),
        });
    }
    let rate_f = rate as f64;
    let nyquist = rate_f / 2.0;
    if !corner_hz.is_finite() || corner_hz <= 0.0 || corner_hz >= nyquist {
        return Err(Error::InvalidArgument {
            arg: "corner_hz",
            reason: format!(
                "corner {corner_hz} Hz is outside (0, {nyquist}) Hz for {rate} Hz audio"
            ),
        });
    }
    Coefficients::from_params(
        Type::HighPass,
        rate_f.hz(),
        corner_hz.hz(),
        Q_BUTTERWORTH_F64,
    )
    .map_err(|err| Error::InvalidArgument {
        arg: "corner_hz",
        reason: format!(
            "corner {corner_hz} Hz is outside (0, {nyquist}) Hz for {rate} Hz audio ({err:?})"
        ),
    })
}

/// Stateful streaming 2nd-order Butterworth high-pass filter.
///
/// Keeps internal biquad state in `f64` across chunks and casts output samples back to `f32`.
#[derive(Debug, Clone)]
pub struct HighpassFilter {
    rate: u32,
    corner_hz: f64,
    coeffs: Coefficients<f64>,
    section: DirectForm2Transposed<f64>,
}

impl HighpassFilter {
    /// Create a high-pass filter for `rate` Hz audio with corner frequency `corner_hz`.
    ///
    /// Returns [`Error::InvalidArgument`] when `rate` is zero or `corner_hz` is outside `(0, rate / 2)`.
    pub fn new(rate: u32, corner_hz: f64) -> Result<Self> {
        let coeffs = design_highpass(rate, corner_hz)?;
        Ok(Self {
            rate,
            corner_hz,
            coeffs,
            section: DirectForm2Transposed::new(coeffs),
        })
    }

    /// Configured sample rate in Hz.
    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    /// Configured high-pass corner frequency in Hz.
    pub fn corner_hz(&self) -> f64 {
        self.corner_hz
    }

    /// Filter `samples` in place with zero heap allocation.
    ///
    /// Non-finite input samples (`NaN`, `±inf`) are treated as `0.0`.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            let x = if s.is_finite() { *s as f64 } else { 0.0 };
            *s = self.section.run(x) as f32;
        }
    }

    /// Filter `samples` and return a newly allocated output buffer.
    ///
    /// Non-finite input samples (`NaN`, `±inf`) are treated as `0.0`.
    pub fn process_chunk(&mut self, samples: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; samples.len()];
        self.process_chunk_inner(samples, &mut out);
        out
    }

    /// Filter `samples` into caller-supplied `out` with zero heap allocation.
    ///
    /// Non-finite input samples (`NaN`, `±inf`) are treated as `0.0`.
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

    fn process_chunk_inner(&mut self, samples: &[f32], out: &mut [f32]) {
        for (&s, slot) in samples.iter().zip(out.iter_mut()) {
            let x = if s.is_finite() { s as f64 } else { 0.0 };
            *slot = self.section.run(x) as f32;
        }
    }

    /// Reset internal filter state to zero without allocating.
    pub fn reset(&mut self) {
        self.section = DirectForm2Transposed::new(self.coeffs);
    }
}

/// Run a 2nd-order Butterworth high-pass filter over `samples` in one batch.
///
/// Returns [`Error::InvalidArgument`] when `rate` is zero or `corner_hz` is outside `(0, rate / 2)`.
pub fn highpass(samples: &[f32], rate: u32, corner_hz: f64) -> Result<Vec<f32>> {
    let mut filter = HighpassFilter::new(rate, corner_hz)?;
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    Ok(filter.process_chunk(samples))
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn sine_wave(rate: u32, freq_hz: f64, len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (std::f64::consts::TAU * freq_hz * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    fn assert_invalid_arg<T: std::fmt::Debug>(res: Result<T>, expected_arg: &'static str) {
        match res {
            Err(Error::InvalidArgument { arg, .. }) => assert_eq!(arg, expected_arg),
            other => panic!("expected InvalidArgument({expected_arg}), got {other:?}"),
        }
    }

    #[test]
    fn rejects_invalid_rate_and_corner_frequencies() {
        assert_invalid_arg(HighpassFilter::new(0, 80.0), "rate");
        assert_invalid_arg(highpass(&[0.1], 0, 80.0), "rate");

        for bad in [
            0.0,
            -10.0,
            24_000.0,
            24_001.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert_invalid_arg(HighpassFilter::new(RATE, bad), "corner_hz");
            assert_invalid_arg(highpass(&[0.1], RATE, bad), "corner_hz");
        }
    }

    #[test]
    fn empty_slice_returns_empty_for_valid_args_and_errors_for_invalid_args() {
        assert_eq!(highpass(&[], RATE, 80.0).unwrap(), Vec::<f32>::new());
        assert_invalid_arg(highpass(&[], 0, 80.0), "rate");
        assert_invalid_arg(highpass(&[], RATE, 0.0), "corner_hz");
        assert_invalid_arg(highpass(&[], RATE, 24_000.0), "corner_hz");
        assert_invalid_arg(highpass(&[], RATE, 30_000.0), "corner_hz");
        assert_invalid_arg(highpass(&[], RATE, f64::NAN), "corner_hz");
        assert_invalid_arg(highpass(&[], RATE, f64::INFINITY), "corner_hz");
    }

    #[test]
    fn attenuates_sub_corner_and_dc_and_preserves_passband() {
        let len = RATE as usize;

        let sub = sine_wave(RATE, 20.0, len);
        let sub_out = highpass(&sub, RATE, 80.0).unwrap();
        let sub_peak = sub_out[len / 2..]
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(
            sub_peak < 0.1,
            "expected 20 Hz attenuation, peak {sub_peak}"
        );

        let dc = vec![0.5f32; len];
        let dc_out = highpass(&dc, RATE, 80.0).unwrap();
        let dc_peak = dc_out[len / 2..]
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(dc_peak < 1e-4, "expected DC attenuation, peak {dc_peak}");

        let pass = sine_wave(RATE, 1000.0, len);
        let pass_out = highpass(&pass, RATE, 80.0).unwrap();
        let pass_peak = pass_out[len / 2..]
            .iter()
            .fold(0.0f32, |acc, &s| acc.max(s.abs()));
        assert!(
            pass_peak > 0.99,
            "expected passband preservation, peak {pass_peak}"
        );
    }

    #[test]
    fn streaming_chunks_and_in_place_match_batch_bit_for_bit() {
        let input: Vec<f32> = (0..2048)
            .map(|i| {
                let t = i as f64 / RATE as f64;
                (0.4 * (std::f64::consts::TAU * 30.0 * t).sin()
                    + 0.4 * (std::f64::consts::TAU * 440.0 * t).sin()
                    + 0.2 * (std::f64::consts::TAU * 3000.0 * t).sin()) as f32
            })
            .collect();

        let batch = highpass(&input, RATE, 80.0).unwrap();

        let mut chunk_filter = HighpassFilter::new(RATE, 80.0).unwrap();
        let mut streamed_chunks = Vec::with_capacity(input.len());
        let mut pos = 0;
        for &size in &[0usize, 1, 7, 13, 64, 511, input.len()] {
            if pos >= input.len() && size > 0 {
                break;
            }
            let end = (pos + size).min(input.len());
            streamed_chunks.extend_from_slice(&chunk_filter.process_chunk(&input[pos..end]));
            pos = end;
        }
        assert_eq!(streamed_chunks.len(), batch.len());
        for (a, b) in streamed_chunks.iter().zip(batch.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let mut in_place_filter = HighpassFilter::new(RATE, 80.0).unwrap();
        let mut in_place = input.clone();
        let mut pos = 0;
        for &size in &[0usize, 3, 19, 128, 333, input.len()] {
            if pos >= in_place.len() && size > 0 {
                break;
            }
            let end = (pos + size).min(in_place.len());
            in_place_filter.process_in_place(&mut in_place[pos..end]);
            pos = end;
        }
        for (a, b) in in_place.iter().zip(batch.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn reset_produces_bit_exact_output_on_repeated_stream() {
        let input = sine_wave(RATE, 250.0, 512);
        let mut filter = HighpassFilter::new(RATE, 100.0).unwrap();
        let first = filter.process_chunk(&input);
        filter.reset();
        let second = filter.process_chunk(&input);
        assert_eq!(first.len(), second.len());
        for (a, b) in first.iter().zip(second.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn finite_output_on_silence_and_clipping() {
        let silence = vec![0.0f32; 1024];
        let silence_out = highpass(&silence, RATE, 80.0).unwrap();
        assert!(silence_out.iter().all(|&s| s.is_finite() && s == 0.0));

        let clipping: Vec<f32> = (0..1024)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let clip_out = highpass(&clipping, RATE, 80.0).unwrap();
        assert!(clip_out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn accessors_and_process_chunk_into_match_batch_and_reject_mismatch() {
        let mut filter = HighpassFilter::new(RATE, 80.0).unwrap();
        assert_eq!(filter.sample_rate(), RATE);
        assert_eq!(filter.corner_hz(), 80.0);

        assert!(filter.process_chunk_into(&[], &mut []).is_ok());
        let mut bad_out = [0.0f32; 3];
        assert_invalid_arg(filter.process_chunk_into(&[0.1, 0.2], &mut bad_out), "out");

        let input = sine_wave(RATE, 440.0, 512);
        let expected = highpass(&input, RATE, 80.0).unwrap();
        let mut got = vec![0.0f32; input.len()];
        filter
            .process_chunk_into(&input[..123], &mut got[..123])
            .unwrap();
        filter
            .process_chunk_into(&input[123..], &mut got[123..])
            .unwrap();
        for (a, b) in got.iter().zip(expected.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn non_finite_inputs_are_sanitized_to_zero() {
        let mut dirty = sine_wave(RATE, 440.0, 256);
        dirty[10] = f32::NAN;
        dirty[50] = f32::INFINITY;
        dirty[100] = f32::NEG_INFINITY;

        let mut clean = dirty.clone();
        clean[10] = 0.0;
        clean[50] = 0.0;
        clean[100] = 0.0;

        let expected = highpass(&clean, RATE, 80.0).unwrap();

        let mut f_chunk = HighpassFilter::new(RATE, 80.0).unwrap();
        let out_chunk = f_chunk.process_chunk(&dirty);
        assert!(out_chunk.iter().all(|s| s.is_finite()));
        assert_eq!(out_chunk, expected);

        let mut f_into = HighpassFilter::new(RATE, 80.0).unwrap();
        let mut out_into = vec![0.0f32; dirty.len()];
        f_into.process_chunk_into(&dirty, &mut out_into).unwrap();
        assert_eq!(out_into, expected);

        let mut f_in_place = HighpassFilter::new(RATE, 80.0).unwrap();
        let mut out_in_place = dirty;
        f_in_place.process_in_place(&mut out_in_place);
        assert_eq!(out_in_place, expected);
    }
}
