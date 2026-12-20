//! Integration tests for Ogg/Opus (`.opus`) file encoding and decode parity.

use std::f64::consts::TAU;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use voxr::decode::decode_audio;
use voxr::opus::{
    OpusFileOptions, build_opus_head, encode_opus, encode_opus_multichannel,
    encode_opus_with_options,
};
use voxr::resample::resample;
use voxr::{Error, snr_db};

fn sine_interleaved(freq_hz: f64, sample_rate: u32, frames: usize, channels: u16) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * usize::from(channels));
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let left = (0.5 * (TAU * freq_hz * t).sin()) as f32;
        out.push(left);
        if channels == 2 {
            let right = (0.5 * (TAU * (freq_hz * 1.25) * t).sin()) as f32;
            out.push(right);
        }
    }
    out
}

fn reference_48k(input: &[f32], sample_rate: u32, channels: u16) -> Vec<f32> {
    if sample_rate == 48_000 {
        return input.to_vec();
    }
    if channels == 1 {
        return resample(input, sample_rate, 48_000).expect("reference resample");
    }
    let (pairs, _) = input.as_chunks::<2>();
    let mut left = Vec::with_capacity(pairs.len());
    let mut right = Vec::with_capacity(pairs.len());
    for &[l, r] in pairs {
        left.push(l);
        right.push(r);
    }
    let left_48k = resample(&left, sample_rate, 48_000).expect("left reference resample");
    let right_48k = resample(&right, sample_rate, 48_000).expect("right reference resample");
    let len = left_48k.len().min(right_48k.len());
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        out.push(left_48k[i]);
        out.push(right_48k[i]);
    }
    out
}

fn aligned_snr_db(reference: &[f32], decoded: &[f32], channels: u16) -> f64 {
    let ch = usize::from(channels);
    let len = reference.len().min(decoded.len());
    let trim = (480 * ch).min(len / 8);
    let start = trim;
    let end = len.saturating_sub(trim);
    snr_db(&reference[start..end], &decoded[start..end]).expect("snr_db")
}

#[test]
fn opus_head_layout_matches_rfc7845() {
    let head = build_opus_head(2, 312, 44_100);
    assert_eq!(&head[0..8], b"OpusHead");
    assert_eq!(head[8], 1);
    assert_eq!(head[9], 2);
    assert_eq!(u16::from_le_bytes([head[10], head[11]]), 312);
    assert_eq!(
        u32::from_le_bytes([head[12], head[13], head[14], head[15]]),
        44_100
    );
    assert_eq!(i16::from_le_bytes([head[16], head[17]]), 0);
    assert_eq!(head[18], 0);
}

#[test]
fn roundtrip_mono_and_stereo_across_rates() {
    let rates = [16_000u32, 24_000, 44_100, 48_000];
    let channels_list = [1u16, 2];

    for &rate in &rates {
        for &channels in &channels_list {
            // Non-frame-aligned length exercises partial-frame zero padding and EOS trimming.
            let input_frames = rate as usize + rate as usize / 7;
            let pcm = sine_interleaved(440.0, rate, input_frames, channels);
            let reference = reference_48k(&pcm, rate, channels);
            let expected_48k_frames = reference.len() / usize::from(channels);

            let opus_bytes = if channels == 1 {
                encode_opus(&pcm, rate).expect("encode mono opus")
            } else {
                encode_opus_multichannel(&pcm, rate, channels).expect("encode stereo opus")
            };

            assert_eq!(&opus_bytes[0..4], b"OggS");
            assert_eq!(opus_bytes[5], 0x02); // BOS
            assert_eq!(&opus_bytes[28..36], b"OpusHead");
            let head_rate = u32::from_le_bytes([
                opus_bytes[40],
                opus_bytes[41],
                opus_bytes[42],
                opus_bytes[43],
            ]);
            assert_eq!(head_rate, rate, "OpusHead must preserve input sample rate");

            let decoded = decode_audio(&opus_bytes, Some("opus")).expect("decode opus");
            assert_eq!(decoded.sample_rate, 48_000);
            assert_eq!(decoded.channels, channels);

            let out_frames = decoded.samples.len() / usize::from(channels);
            let frame_diff = (out_frames as i64 - expected_48k_frames as i64).abs();
            assert!(
                frame_diff <= 2,
                "rate={rate} ch={channels}: got {out_frames} frames, expected {expected_48k_frames} (diff {frame_diff})"
            );

            let snr = aligned_snr_db(&reference, &decoded.samples, channels);
            assert!(
                snr > 18.0,
                "rate={rate} ch={channels}: SNR {snr:.2} dB below 18.0 dB"
            );
        }
    }
}

#[test]
fn ffmpeg_decode_parity_mono_48k() {
    let ffmpeg = Path::new("/usr/bin/ffmpeg");
    if !ffmpeg.exists() {
        eprintln!("skipping ffmpeg_decode_parity_mono_48k: /usr/bin/ffmpeg not found");
        return;
    }

    let rate = 48_000u32;
    let input_frames = 51_234usize;
    let pcm = sine_interleaved(440.0, rate, input_frames, 1);
    let opus_bytes = encode_opus_with_options(
        &pcm,
        rate,
        1,
        OpusFileOptions {
            bitrate_bps: 64_000,
            ..OpusFileOptions::default()
        },
    )
    .expect("encode opus");

    let mut child = Command::new(ffmpeg)
        .args([
            "-loglevel",
            "error",
            "-i",
            "-",
            "-f",
            "s16le",
            "-ar",
            "48000",
            "-ac",
            "1",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");

    let mut stdin = child.stdin.take().expect("ffmpeg stdin");
    let writer_thread = std::thread::spawn(move || {
        stdin.write_all(&opus_bytes).expect("write opus to ffmpeg");
    });

    let mut raw_pcm = Vec::new();
    child
        .stdout
        .take()
        .expect("ffmpeg stdout")
        .read_to_end(&mut raw_pcm)
        .expect("read ffmpeg stdout");
    let status = child.wait().expect("wait ffmpeg");
    writer_thread.join().expect("join stdin writer");
    assert!(status.success(), "ffmpeg exited with status {status}");

    let (sample_bytes, _) = raw_pcm.as_chunks::<2>();
    let decoded: Vec<f32> = sample_bytes
        .iter()
        .map(|&pair| f32::from(i16::from_le_bytes(pair)) / 32_768.0)
        .collect();

    let frame_diff = (decoded.len() as i64 - input_frames as i64).abs();
    assert!(
        frame_diff <= 2,
        "ffmpeg decoded {} frames, expected {input_frames} (diff {frame_diff})",
        decoded.len()
    );

    let snr = aligned_snr_db(&pcm, &decoded, 1);
    assert!(snr > 18.0, "ffmpeg decode SNR {snr:.2} dB below 18.0 dB");
}

#[test]
fn rejects_invalid_arguments() {
    let mono = vec![0.0f32; 960];

    assert!(matches!(
        encode_opus(&mono, 0),
        Err(Error::InvalidArgument {
            arg: "sample_rate",
            ..
        })
    ));
    assert!(matches!(
        encode_opus_multichannel(&mono, 48_000, 0),
        Err(Error::InvalidArgument {
            arg: "channels",
            ..
        })
    ));
    assert!(matches!(
        encode_opus_multichannel(&mono, 48_000, 3),
        Err(Error::InvalidArgument {
            arg: "channels",
            ..
        })
    ));
    assert!(matches!(
        encode_opus_multichannel(&vec![0.0f32; 961], 48_000, 2),
        Err(Error::InvalidArgument { arg: "samples", .. })
    ));
    assert!(matches!(
        encode_opus(&[], 48_000),
        Err(Error::InvalidArgument { arg: "samples", .. })
    ));
    assert!(matches!(
        encode_opus_with_options(
            &mono,
            48_000,
            1,
            OpusFileOptions {
                bitrate_bps: 100,
                ..OpusFileOptions::default()
            },
        ),
        Err(Error::InvalidArgument {
            arg: "options.bitrate_bps",
            ..
        })
    ));
    assert!(matches!(
        encode_opus_with_options(
            &mono,
            48_000,
            1,
            OpusFileOptions {
                complexity: 11,
                ..OpusFileOptions::default()
            },
        ),
        Err(Error::InvalidArgument {
            arg: "options.complexity",
            ..
        })
    ));

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut with_bad = mono.clone();
        with_bad[123] = bad;
        assert!(matches!(
            encode_opus(&with_bad, 48_000),
            Err(Error::InvalidArgument { arg: "samples", .. })
        ));
    }
}

#[test]
fn roundtrip_high_bitrate_256k_stereo() {
    let rate = 48_000u32;
    let frames = 48_765usize;
    let pcm = sine_interleaved(440.0, rate, frames, 2);
    let opus_bytes = encode_opus_with_options(
        &pcm,
        rate,
        2,
        OpusFileOptions {
            bitrate_bps: 256_000,
            ..OpusFileOptions::default()
        },
    )
    .expect("encode 256k stereo opus");

    let decoded = decode_audio(&opus_bytes, Some("opus")).expect("decode 256k stereo opus");
    assert_eq!(decoded.sample_rate, 48_000);
    assert_eq!(decoded.channels, 2);
    let out_frames = decoded.samples.len() / 2;
    let frame_diff = (out_frames as i64 - frames as i64).abs();
    assert!(
        frame_diff <= 2,
        "256k stereo got {out_frames} frames, expected {frames} (diff {frame_diff})"
    );
    let snr = aligned_snr_db(&pcm, &decoded.samples, 2);
    assert!(snr > 18.0, "256k stereo SNR {snr:.2} dB below 18.0 dB");
}
