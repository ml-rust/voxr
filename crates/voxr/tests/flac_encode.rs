//! Integration tests for pure-Rust RFC 9639 FLAC (`.flac`) encoding.

use std::f64::consts::TAU;
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use voxr::Error;
use voxr::decode::{decode_audio, decode_audio_like_ffmpeg};
use voxr::flac::{
    encode_flac_pcm16, encode_flac_pcm16_multichannel, encode_flac_pcm16_values,
    encode_flac_pcm16_values_multichannel,
};

fn assert_bit_exact_via_voxr(
    flac: &[u8],
    expected_i16: &[i16],
    sample_rate: u32,
    channels: u16,
    label: &str,
) {
    assert_eq!(&flac[0..4], b"fLaC", "{label}: missing fLaC magic");

    let decoded = decode_audio_like_ffmpeg(flac, Some("flac"))
        .unwrap_or_else(|e| panic!("{label}: decode_audio_like_ffmpeg failed: {e}"));
    assert_eq!(decoded.sample_rate, sample_rate, "{label}: sample_rate");
    assert_eq!(decoded.channels, channels, "{label}: channels");
    assert_eq!(
        decoded.samples.len(),
        expected_i16.len(),
        "{label}: sample count"
    );
    for (i, (&got_f32, &exp)) in decoded.samples.iter().zip(expected_i16.iter()).enumerate() {
        let got = (got_f32 * 32_768.0).round() as i16;
        assert_eq!(got, exp, "{label}: sample {i} mismatch");
    }

    // Also confirm `decode_audio` accepts the stream cleanly.
    let decoded_fs = decode_audio(flac, Some("flac"))
        .unwrap_or_else(|e| panic!("{label}: decode_audio failed: {e}"));
    assert_eq!(decoded_fs.samples.len(), expected_i16.len());
}

fn sine_i16_mono(freq_hz: f64, sample_rate: u32, frames: usize) -> Vec<i16> {
    (0..frames)
        .map(|i| {
            let t = i as f64 / f64::from(sample_rate);
            (0.6 * (TAU * freq_hz * t).sin() * 32_767.0).round() as i16
        })
        .collect()
}

fn xorshift64_pcm16(len: usize, mut seed: u64) -> Vec<i16> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        out.push(seed as i16);
    }
    out
}

#[test]
fn roundtrip_constant_silence() {
    let values = vec![0i16; 4096];
    let flac = encode_flac_pcm16_values(&values, 48_000).expect("encode silence");
    assert_bit_exact_via_voxr(&flac, &values, 48_000, 1, "constant_silence");
    // CONSTANT subframe should compress 8 KiB of silence down to under 100 bytes.
    assert!(
        flac.len() < 100,
        "silence size {} bytes too large",
        flac.len()
    );
}

#[test]
fn roundtrip_mono_sine_compresses_well() {
    let values = sine_i16_mono(440.0, 48_000, 4096);
    let flac = encode_flac_pcm16_values(&values, 48_000).expect("encode 440Hz mono sine");
    assert_bit_exact_via_voxr(&flac, &values, 48_000, 1, "mono_sine_440");

    let raw_bytes = values.len() * 2;
    assert!(
        flac.len() * 100 < raw_bytes * 55,
        "mono sine {} bytes is not < 55% of raw {} bytes",
        flac.len(),
        raw_bytes
    );
}

#[test]
fn roundtrip_stereo_correlated_sine_mid_side() {
    let frames = 4096usize;
    let rate = 48_000u32;
    let mut values = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        let common = 0.6 * (TAU * 440.0 * t).sin();
        let diff = 0.01 * (TAU * 1000.0 * t).sin();
        let l = ((common + diff) * 32_767.0).round() as i16;
        let r = ((common - diff) * 32_767.0).round() as i16;
        values.push(l);
        values.push(r);
    }

    let flac = encode_flac_pcm16_values_multichannel(&values, rate, 2)
        .expect("encode correlated stereo sine");
    assert_bit_exact_via_voxr(&flac, &values, rate, 2, "stereo_correlated");

    let raw_bytes = values.len() * 2;
    assert!(
        flac.len() * 100 < raw_bytes * 50,
        "correlated stereo {} bytes is not < 50% of raw {} bytes",
        flac.len(),
        raw_bytes
    );
}

#[test]
fn roundtrip_white_noise_verbatim_fallback() {
    let values = xorshift64_pcm16(4096, 0x1234_5678_9ABC_DEF0);
    let flac = encode_flac_pcm16_values(&values, 44_100).expect("encode white noise");
    assert_bit_exact_via_voxr(&flac, &values, 44_100, 1, "white_noise");
}

#[test]
fn roundtrip_multiblock_with_tail() {
    // 10_000 = 2 * 4096 + 1808 tail.
    let values = sine_i16_mono(330.0, 44_100, 10_000);
    let flac = encode_flac_pcm16_values(&values, 44_100).expect("encode multiblock");
    assert_bit_exact_via_voxr(&flac, &values, 44_100, 1, "multiblock_10000");
}

#[test]
fn roundtrip_i16_extremes() {
    let mut values = Vec::with_capacity(512);
    for i in 0..512 {
        values.push(if i % 2 == 0 { i16::MIN } else { i16::MAX });
    }
    let flac = encode_flac_pcm16_values(&values, 16_000).expect("encode extremes");
    assert_bit_exact_via_voxr(&flac, &values, 16_000, 1, "i16_extremes");

    // Stereo worst-case side channel (l - r = -65535 and +65535).
    let mut stereo = Vec::with_capacity(512);
    for i in 0..256 {
        if i % 2 == 0 {
            stereo.push(i16::MIN);
            stereo.push(i16::MAX);
        } else {
            stereo.push(i16::MAX);
            stereo.push(i16::MIN);
        }
    }
    let flac_stereo =
        encode_flac_pcm16_values_multichannel(&stereo, 16_000, 2).expect("encode stereo extremes");
    assert_bit_exact_via_voxr(&flac_stereo, &stereo, 16_000, 2, "stereo_extremes");
}

#[test]
fn roundtrip_standard_sample_rates() {
    for &rate in &[8_000u32, 16_000, 44_100, 48_000] {
        let values = sine_i16_mono(440.0, rate, 2048);
        let flac = encode_flac_pcm16_values(&values, rate).expect("encode rate");
        assert_bit_exact_via_voxr(&flac, &values, rate, 1, &format!("rate_{rate}"));
    }
}

#[test]
fn roundtrip_f32_api_matches_wav_scaling() {
    let samples = vec![-1.5f32, -1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5];
    let expected: Vec<i16> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16)
        .collect();
    let flac = encode_flac_pcm16(&samples, 16_000).expect("encode f32 mono");
    assert_bit_exact_via_voxr(&flac, &expected, 16_000, 1, "f32_mono");

    let flac_stereo = encode_flac_pcm16_multichannel(&samples, 16_000, 2).expect("encode f32 2ch");
    assert_bit_exact_via_voxr(&flac_stereo, &expected, 16_000, 2, "f32_stereo");
}

#[test]
fn empty_stream_has_valid_header() {
    let flac = encode_flac_pcm16_values(&[], 48_000).expect("encode empty");
    assert_eq!(flac.len(), 42);
    assert_eq!(&flac[0..4], b"fLaC");
    assert_eq!(flac[4], 0x80);
    assert_eq!(&flac[5..8], &[0x00, 0x00, 0x22]);
    // MD5 of empty byte slice: d41d8cd98f00b204e9800998ecf8427e.
    assert_eq!(
        &flac[26..42],
        &[
            0xd4, 0x1d, 0x8c, 0xd9, 0x8f, 0x00, 0xb2, 0x04, 0xe9, 0x80, 0x09, 0x98, 0xec, 0xf8,
            0x42, 0x7e
        ]
    );
}

#[test]
fn ffmpeg_decode_bit_exact_and_md5() {
    let ffmpeg = Path::new("/usr/bin/ffmpeg");
    if !ffmpeg.exists() {
        eprintln!("skipping ffmpeg_decode_bit_exact_and_md5: /usr/bin/ffmpeg not found");
        return;
    }

    let rate = 48_000u32;
    let frames = 10_000usize;
    let mut values = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(rate);
        let l = (0.7 * (TAU * 440.0 * t).sin() * 32_767.0).round() as i16;
        let r = (0.5 * (TAU * 554.37 * t).sin() * 32_767.0).round() as i16;
        values.push(l);
        values.push(r);
    }

    let flac =
        encode_flac_pcm16_values_multichannel(&values, rate, 2).expect("encode stereo for ffmpeg");

    let mut child = Command::new(ffmpeg)
        .args(["-loglevel", "error", "-i", "-", "-f", "s16le", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");

    let mut stdin = child.stdin.take().expect("ffmpeg stdin");
    let writer = std::thread::spawn(move || {
        stdin.write_all(&flac).expect("write flac to ffmpeg");
    });

    let mut raw_pcm = Vec::new();
    child
        .stdout
        .take()
        .expect("ffmpeg stdout")
        .read_to_end(&mut raw_pcm)
        .expect("read ffmpeg stdout");
    let mut stderr = String::new();
    child
        .stderr
        .take()
        .expect("ffmpeg stderr")
        .read_to_string(&mut stderr)
        .expect("read ffmpeg stderr");
    let status = child.wait().expect("wait ffmpeg");
    writer.join().expect("join writer");
    assert!(
        status.success(),
        "ffmpeg exited with status {status}: {stderr}"
    );
    assert!(stderr.is_empty(), "ffmpeg reported error: {stderr}");

    let (pairs, remainder) = raw_pcm.as_chunks::<2>();
    assert!(remainder.is_empty(), "odd byte count from ffmpeg");
    assert_eq!(pairs.len(), values.len(), "sample count mismatch");
    for (i, (&pair, &exp)) in pairs.iter().zip(values.iter()).enumerate() {
        let got = i16::from_le_bytes(pair);
        assert_eq!(got, exp, "ffmpeg sample {i} mismatch");
    }
}

#[test]
fn rejects_invalid_arguments() {
    let mono = [0.0f32; 8];
    let mono_i16 = [0i16; 8];

    assert!(matches!(
        encode_flac_pcm16(&mono, 0),
        Err(Error::InvalidArgument {
            arg: "sample_rate",
            ..
        })
    ));
    assert!(matches!(
        encode_flac_pcm16_values(&mono_i16, 655_351),
        Err(Error::InvalidArgument {
            arg: "sample_rate",
            ..
        })
    ));
    assert!(matches!(
        encode_flac_pcm16_multichannel(&mono, 48_000, 0),
        Err(Error::InvalidArgument {
            arg: "channels",
            ..
        })
    ));
    assert!(matches!(
        encode_flac_pcm16_values_multichannel(&mono_i16, 48_000, 9),
        Err(Error::InvalidArgument {
            arg: "channels",
            ..
        })
    ));
    assert!(matches!(
        encode_flac_pcm16_multichannel(&[0.0f32; 7], 48_000, 2),
        Err(Error::InvalidArgument { arg: "samples", .. })
    ));
    assert!(matches!(
        encode_flac_pcm16_values_multichannel(&[0i16; 7], 48_000, 2),
        Err(Error::InvalidArgument { arg: "samples", .. })
    ));

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(matches!(
            encode_flac_pcm16(&[0.0, bad, 0.0], 48_000),
            Err(Error::InvalidArgument { arg: "samples", .. })
        ));
    }
}
