use std::f64::consts::PI;

use voxr_codec::resample::{ResampleQuality, StreamingResampler};
use voxr_codec::{Error, f32_slice_to_i16, f32_to_i16, i16_slice_to_f32, i16_to_f32};

const RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

fn make_signal(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let t = i as f64;
            let a = (2.0 * PI * 0.031 * t).sin() * 0.4;
            let b = (2.0 * PI * 0.117 * t + 0.7).cos() * 0.3;
            (a + b) as f32
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn hann_rms(samples: &[f32]) -> f64 {
    let n = samples.len();
    assert!(n > 1);
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &s) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n - 1) as f64).cos());
        let w2 = w * w;
        let x = s as f64;
        num += w2 * x * x;
        den += w2;
    }
    (num / den).sqrt()
}

#[test]
fn all_rate_pairs_dc_unity_and_output_len() {
    for quality in [ResampleQuality::Voip, ResampleQuality::High] {
        for &from in &RATES {
            for &to in &RATES {
                let mut r = StreamingResampler::new(from, to, quality).unwrap();
                assert_eq!(r.from_rate(), from);
                assert_eq!(r.to_rate(), to);

                let input = vec![0.5_f32; 4096];
                let expected_len = r.output_len(input.len());
                let mut out = vec![0.0_f32; expected_len];
                let written = r.process_f32(&input, &mut out).unwrap();
                assert_eq!(written, expected_len, "{from}->{to} {quality:?}");

                let settle = (r.group_delay_samples().ceil() as usize * 3) + 16;
                for (i, &s) in out.iter().enumerate().skip(settle) {
                    let err = (s - 0.5).abs();
                    assert!(
                        err < 1e-5,
                        "DC error {err} at sample {i} for {from}->{to} {quality:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_rate_pairs_chunk_split_invariance() {
    let input = make_signal(4096);
    let chunk_sizes = [1usize, 80, 160, 320, 512];
    let limit = 10.0_f32.powf(-110.0 / 20.0);

    for quality in [ResampleQuality::Voip, ResampleQuality::High] {
        for &from in &RATES {
            for &to in &RATES {
                let mut batch = StreamingResampler::new(from, to, quality).unwrap();
                let mut batch_out = vec![0.0_f32; batch.output_len(input.len())];
                let n = batch.process_f32(&input, &mut batch_out).unwrap();
                batch_out.truncate(n);

                for &chunk_size in &chunk_sizes {
                    let mut streamed = StreamingResampler::new(from, to, quality).unwrap();
                    let mut streamed_out = Vec::with_capacity(batch_out.len());
                    for chunk in input.chunks(chunk_size) {
                        let expected = streamed.output_len(chunk.len());
                        let mut buf = vec![0.0_f32; expected];
                        let written = streamed.process_f32(chunk, &mut buf).unwrap();
                        assert_eq!(written, expected);
                        streamed_out.extend_from_slice(&buf[..written]);
                    }
                    let diff = max_abs_diff(&batch_out, &streamed_out);
                    assert!(
                        diff < limit,
                        "chunk invariance failed for {from}->{to} {quality:?} chunk={chunk_size}: diff={diff:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn all_rate_pairs_impulse_group_delay() {
    for quality in [ResampleQuality::Voip, ResampleQuality::High] {
        for &from in &RATES {
            for &to in &RATES {
                let mut r = StreamingResampler::new(from, to, quality).unwrap();
                // Pick impulse index divisible by `from` so ideal position is integral.
                let n0 = 960usize;
                let mut input = vec![0.0_f32; 2048];
                input[n0] = 1.0;

                let mut out = vec![0.0_f32; r.output_len(input.len())];
                let written = r.process_f32(&input, &mut out).unwrap();
                out.truncate(written);

                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for (m, &y) in out.iter().enumerate() {
                    num += m as f64 * y as f64;
                    den += y as f64;
                }
                let centroid = num / den;
                let ideal = n0 as f64 * (to as f64 / from as f64) + r.group_delay_samples() as f64;
                let err = (centroid - ideal).abs();
                assert!(
                    err < 0.02,
                    "group delay mismatch for {from}->{to} {quality:?}: centroid={centroid:.4}, ideal={ideal:.4}, err={err:.4}"
                );
            }
        }
    }
}

#[test]
fn passband_ripple_and_stopband_attenuation() {
    let cases = [
        (ResampleQuality::Voip, 0.400, 0.550, 0.05, 72.0),
        (ResampleQuality::High, 0.425, 0.525, 0.01, 96.0),
    ];
    let pairs = [
        (48_000, 8_000),
        (48_000, 16_000),
        (16_000, 8_000),
        (24_000, 16_000),
        (8_000, 16_000),
        (16_000, 48_000),
        (12_000, 16_000),
    ];

    for (quality, pb_frac, sb_frac, max_ripple_db, min_atten_db) in cases {
        for (from, to) in pairs {
            let f_low = from.min(to) as f64;
            let mut min_db = f64::INFINITY;
            let mut max_db = f64::NEG_INFINITY;

            let in_len = 6000usize;
            for step in 1..=10 {
                let freq = f_low * pb_frac * (step as f64 / 10.0);
                let input: Vec<f32> = (0..in_len)
                    .map(|i| (2.0 * PI * freq * i as f64 / from as f64).sin() as f32)
                    .collect();
                let mut r = StreamingResampler::new(from, to, quality).unwrap();
                let mut out = vec![0.0_f32; r.output_len(input.len())];
                let written = r.process_f32(&input, &mut out).unwrap();
                let settle = (r.group_delay_samples().ceil() as usize * 3) + 32;
                let rms = hann_rms(&out[settle..written]);
                let db = 20.0 * (rms / (0.5_f64.sqrt())).log10();
                min_db = min_db.min(db);
                max_db = max_db.max(db);
            }
            let ripple = max_db - min_db;
            assert!(
                ripple < max_ripple_db,
                "passband ripple {ripple:.4} dB >= {max_ripple_db} dB for {from}->{to} {quality:?}"
            );

            if from > to {
                let sb_start = f_low * sb_frac;
                let sb_end = from as f64 * 0.49;
                let mut worst_atten = f64::INFINITY;
                for step in 0..=10 {
                    let freq = sb_start + (sb_end - sb_start) * (step as f64 / 10.0);
                    let input: Vec<f32> = (0..in_len)
                        .map(|i| (2.0 * PI * freq * i as f64 / from as f64).sin() as f32)
                        .collect();
                    let mut r = StreamingResampler::new(from, to, quality).unwrap();
                    let mut out = vec![0.0_f32; r.output_len(input.len())];
                    let written = r.process_f32(&input, &mut out).unwrap();
                    let settle = (r.group_delay_samples().ceil() as usize * 3) + 32;
                    let rms = hann_rms(&out[settle..written]);
                    let atten = -20.0 * (rms / (0.5_f64.sqrt())).max(1e-12).log10();
                    worst_atten = worst_atten.min(atten);
                }
                assert!(
                    worst_atten > min_atten_db,
                    "stopband attenuation {worst_atten:.2} dB <= {min_atten_db} dB for {from}->{to} {quality:?}"
                );
            }
        }
    }
}

#[test]
fn i16_matches_f32_and_reset_restores_state() {
    let input_f32 = make_signal(2048);
    let mut input_i16 = vec![0_i16; input_f32.len()];
    assert_eq!(
        f32_slice_to_i16(&input_f32, &mut input_i16).unwrap(),
        input_f32.len()
    );

    let mut r_f32 = StreamingResampler::new(48_000, 16_000, ResampleQuality::Voip).unwrap();
    let mut r_i16 = StreamingResampler::new(48_000, 16_000, ResampleQuality::Voip).unwrap();

    let mut out_f32 = vec![0.0_f32; r_f32.output_len(input_f32.len())];
    let mut out_i16 = vec![0_i16; r_i16.output_len(input_i16.len())];

    let n_f32 = r_f32.process_f32(&input_f32, &mut out_f32).unwrap();
    let n_i16 = r_i16.process_i16(&input_i16, &mut out_i16).unwrap();
    assert_eq!(n_f32, n_i16);

    for i in 0..n_f32 {
        let ref_s = f32_to_i16(out_f32[i]) as i32;
        let got_s = out_i16[i] as i32;
        assert!(
            (ref_s - got_s).abs() <= 2,
            "i16/f32 mismatch at {i}: ref={ref_s}, got={got_s}"
        );
    }

    r_f32.reset();
    let mut out_after_reset = vec![0.0_f32; r_f32.output_len(input_f32.len())];
    let n_reset = r_f32.process_f32(&input_f32, &mut out_after_reset).unwrap();
    assert_eq!(n_reset, n_f32);
    assert_eq!(
        max_abs_diff(&out_f32[..n_f32], &out_after_reset[..n_reset]),
        0.0
    );
}

#[test]
fn error_paths_and_non_finite_sample_guards() {
    assert!(matches!(
        StreamingResampler::new(44_100, 16_000, ResampleQuality::Voip),
        Err(Error::InvalidConfig {
            arg: "from_rate",
            ..
        })
    ));
    assert!(matches!(
        StreamingResampler::new(16_000, 44_100, ResampleQuality::Voip),
        Err(Error::InvalidConfig { arg: "to_rate", .. })
    ));
    assert!(matches!(
        StreamingResampler::new(44_100, 44_100, ResampleQuality::Voip),
        Err(Error::InvalidConfig {
            arg: "from_rate",
            ..
        })
    ));

    // BufferTooSmall must leave state untouched.
    let mut r = StreamingResampler::new(48_000, 8_000, ResampleQuality::Voip).unwrap();
    let mut reference = StreamingResampler::new(48_000, 8_000, ResampleQuality::Voip).unwrap();
    let warm = make_signal(160);
    let mut warm_out_a = vec![0.0_f32; r.output_len(warm.len())];
    let mut warm_out_b = vec![0.0_f32; reference.output_len(warm.len())];
    r.process_f32(&warm, &mut warm_out_a).unwrap();
    reference.process_f32(&warm, &mut warm_out_b).unwrap();

    let next = make_signal(320);
    let needed = r.output_len(next.len());
    let mut tiny = vec![0.0_f32; needed - 1];
    assert_eq!(
        r.process_f32(&next, &mut tiny),
        Err(Error::BufferTooSmall {
            needed,
            provided: needed - 1,
        })
    );
    let mut ok_a = vec![0.0_f32; needed];
    let mut ok_b = vec![0.0_f32; needed];
    r.process_f32(&next, &mut ok_a).unwrap();
    reference.process_f32(&next, &mut ok_b).unwrap();
    assert_eq!(ok_a, ok_b);

    // Same check for process_i16.
    let next_i16 = vec![1000_i16; 320];
    let needed_i16 = r.output_len(next_i16.len());
    let mut tiny_i16 = vec![0_i16; needed_i16 - 1];
    assert_eq!(
        r.process_i16(&next_i16, &mut tiny_i16),
        Err(Error::BufferTooSmall {
            needed: needed_i16,
            provided: needed_i16 - 1,
        })
    );
    let mut ok_i16 = vec![0_i16; needed_i16];
    let written_i16 = r.process_i16(&next_i16, &mut ok_i16).unwrap();
    assert_eq!(written_i16, needed_i16);

    // Non-finite and boundary f32 -> i16 conversions.
    assert_eq!(f32_to_i16(f32::NAN), 0);
    assert_eq!(f32_to_i16(f32::INFINITY), 0);
    assert_eq!(f32_to_i16(f32::NEG_INFINITY), 0);
    assert_eq!(f32_to_i16(-0.0), 0);
    assert_eq!(f32_to_i16(2.0), i16::MAX);
    assert_eq!(f32_to_i16(-2.0), i16::MIN);
    assert_eq!(f32_to_i16(0.5 / 32_768.0), 1);
    assert_eq!(f32_to_i16(-0.5 / 32_768.0), -1);
    assert_eq!(i16_to_f32(i16::MIN), -1.0);
    assert!((i16_to_f32(i16::MAX) - (32_767.0 / 32_768.0)).abs() < 1e-7);

    // Slice conversion BufferTooSmall.
    let src_i16 = [1_i16, 2, 3];
    let mut short_f32 = [0.0_f32; 2];
    assert_eq!(
        i16_slice_to_f32(&src_i16, &mut short_f32),
        Err(Error::BufferTooSmall {
            needed: 3,
            provided: 2,
        })
    );
    let src_f32 = [0.0_f32, 0.5, -0.5];
    let mut short_i16 = [0_i16; 2];
    assert_eq!(
        f32_slice_to_i16(&src_f32, &mut short_i16),
        Err(Error::BufferTooSmall {
            needed: 3,
            provided: 2,
        })
    );

    // Non-finite samples through process_f32 must not panic.
    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
    let mut bad_out = vec![0.0_f32; r.output_len(bad.len())];
    let _ = r.process_f32(&bad, &mut bad_out).unwrap();
}
