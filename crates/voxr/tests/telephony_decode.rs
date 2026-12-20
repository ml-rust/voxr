//! Roundtrip and error-handling tests for telephony file decoding
//! (`.amr`, `.awb`, `.g722`, `.g729`) in `voxr::decode`.

use std::f64::consts::TAU;

use voxr::{decode_audio, decode_audio_file_mono_at};
use voxr_codec::PacketEncoder;
use voxr_codec::amr_nb::{AmrNbConfig, AmrNbEncoder, AmrNbMode};
use voxr_codec::amr_wb::{AmrWbConfig, AmrWbEncoder, AmrWbMode};
use voxr_codec::g722::{G722Config, G722Encoder};
use voxr_codec::g729::{G729Config, G729Encoder};

fn sine_wave(freq_hz: f64, sample_rate: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| 0.4 * (TAU * freq_hz * i as f64 / f64::from(sample_rate)).sin() as f32)
        .collect()
}

fn rms(samples: &[f32]) -> f32 {
    assert!(!samples.is_empty());
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

fn encode_amr_nb(pcm: &[f32]) -> Vec<u8> {
    let mut enc = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: false,
    });
    let mut out = b"#!AMR\n".to_vec();
    let mut pkt = [0u8; 64];
    for frame in pcm.as_chunks::<160>().0 {
        let res = enc
            .encode_f32(frame, &mut pkt)
            .expect("encode AMR-NB frame");
        out.extend_from_slice(&pkt[..res.bytes_written]);
    }
    out
}

fn encode_amr_wb(pcm: &[f32]) -> Vec<u8> {
    let mut enc = AmrWbEncoder::new(AmrWbConfig {
        mode: AmrWbMode::Wb2385,
        dtx: false,
    });
    let mut out = b"#!AMR-WB\n".to_vec();
    let mut pkt = [0u8; 96];
    for frame in pcm.as_chunks::<320>().0 {
        let res = enc
            .encode_f32(frame, &mut pkt)
            .expect("encode AMR-WB frame");
        out.extend_from_slice(&pkt[..res.bytes_written]);
    }
    out
}

fn encode_g722(pcm: &[f32]) -> Vec<u8> {
    let mut enc = G722Encoder::new(G722Config::default());
    let mut out = Vec::new();
    let mut pkt = [0u8; 320];
    for frame in pcm.as_chunks::<320>().0 {
        let res = enc.encode_f32(frame, &mut pkt).expect("encode G.722 frame");
        out.extend_from_slice(&pkt[..res.bytes_written]);
    }
    out
}

fn encode_g729(pcm: &[f32]) -> Vec<u8> {
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut out = Vec::new();
    let mut pkt = [0u8; 16];
    for frame in pcm.as_chunks::<80>().0 {
        let res = enc.encode_f32(frame, &mut pkt).expect("encode G.729 frame");
        out.extend_from_slice(&pkt[..res.bytes_written]);
    }
    out
}

#[test]
fn amr_nb_roundtrip_memory_and_file() {
    let pcm = sine_wave(440.0, 8_000, 160 * 10);
    let bytes = encode_amr_nb(&pcm);

    let decoded = decode_audio(&bytes, Some("amr")).expect("decode amr with hint");
    assert_eq!(decoded.sample_rate, 8_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), pcm.len());
    assert!(decoded.samples.iter().all(|s| s.is_finite()));
    assert!(rms(&decoded.samples) > 0.05);

    let decoded_magic = decode_audio(&bytes, None).expect("decode amr by magic");
    assert_eq!(decoded_magic.samples, decoded.samples);

    let decoded_upper = decode_audio(&bytes, Some("AMR")).expect("decode amr uppercase hint");
    assert_eq!(decoded_upper.samples, decoded.samples);

    let dir = tempfile::tempdir().expect("create tempdir");
    let path = dir.path().join("sample.amr");
    std::fs::write(&path, &bytes).expect("write amr file");
    let mono_16k = decode_audio_file_mono_at(&path, 16_000).expect("decode amr file");
    assert!(mono_16k.iter().all(|s| s.is_finite()));
    assert!(mono_16k.len().abs_diff(pcm.len() * 2) <= 2);
    assert!(rms(&mono_16k) > 0.05);
}

#[test]
fn amr_wb_roundtrip_memory_and_file() {
    let pcm = sine_wave(440.0, 16_000, 320 * 10);
    let bytes = encode_amr_wb(&pcm);

    let decoded = decode_audio(&bytes, Some("awb")).expect("decode awb with hint");
    assert_eq!(decoded.sample_rate, 16_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), pcm.len());
    assert!(decoded.samples.iter().all(|s| s.is_finite()));
    assert!(rms(&decoded.samples) > 0.05);

    let decoded_magic = decode_audio(&bytes, None).expect("decode awb by magic");
    assert_eq!(decoded_magic.samples, decoded.samples);

    let decoded_alt = decode_audio(&bytes, Some("AMR-WB")).expect("decode amr-wb hint");
    assert_eq!(decoded_alt.samples, decoded.samples);

    let dir = tempfile::tempdir().expect("create tempdir");
    let path = dir.path().join("sample.awb");
    std::fs::write(&path, &bytes).expect("write awb file");
    let mono_16k = decode_audio_file_mono_at(&path, 16_000).expect("decode awb file");
    assert_eq!(mono_16k, decoded.samples);

    // Extensionless file relies on sniffing the 9-byte `#!AMR-WB\n` header.
    let no_ext = dir.path().join("sample_no_ext");
    std::fs::write(&no_ext, &bytes).expect("write extensionless awb file");
    let mono_magic = decode_audio_file_mono_at(&no_ext, 16_000).expect("decode awb file by magic");
    assert_eq!(mono_magic, decoded.samples);
}

#[test]
fn g722_roundtrip_memory_and_file() {
    let pcm = sine_wave(440.0, 16_000, 320 * 10);
    let bytes = encode_g722(&pcm);

    let decoded = decode_audio(&bytes, Some("g722")).expect("decode g722");
    assert_eq!(decoded.sample_rate, 16_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), pcm.len());
    assert!(decoded.samples.iter().all(|s| s.is_finite()));
    assert!(rms(&decoded.samples) > 0.05);

    let decoded_upper = decode_audio(&bytes, Some("G722")).expect("decode g722 uppercase hint");
    assert_eq!(decoded_upper.samples, decoded.samples);

    let dir = tempfile::tempdir().expect("create tempdir");
    let path = dir.path().join("sample.g722");
    std::fs::write(&path, &bytes).expect("write g722 file");
    let mono_16k = decode_audio_file_mono_at(&path, 16_000).expect("decode g722 file");
    assert_eq!(mono_16k, decoded.samples);
}

#[test]
fn g729_roundtrip_memory_and_file() {
    let pcm = sine_wave(440.0, 8_000, 80 * 15);
    let bytes = encode_g729(&pcm);

    let decoded = decode_audio(&bytes, Some("g729")).expect("decode g729");
    assert_eq!(decoded.sample_rate, 8_000);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), pcm.len());
    assert!(decoded.samples.iter().all(|s| s.is_finite()));
    assert!(rms(&decoded.samples) > 0.05);

    let decoded_upper = decode_audio(&bytes, Some("G729")).expect("decode g729 uppercase hint");
    assert_eq!(decoded_upper.samples, decoded.samples);

    let dir = tempfile::tempdir().expect("create tempdir");
    let path = dir.path().join("sample.g729");
    std::fs::write(&path, &bytes).expect("write g729 file");
    let mono_16k = decode_audio_file_mono_at(&path, 16_000).expect("decode g729 file");
    assert!(mono_16k.iter().all(|s| s.is_finite()));
    assert!(mono_16k.len().abs_diff(pcm.len() * 2) <= 2);
    assert!(rms(&mono_16k) > 0.05);
}

#[test]
fn malformed_and_truncated_telephony_inputs_error() {
    // AMR-NB: empty payload, missing header, truncated frame, reserved FT (10), NO_DATA-only (15).
    assert!(decode_audio(b"#!AMR\n", None).is_err());
    assert!(decode_audio(b"not amr data", Some("amr")).is_err());
    assert!(decode_audio(b"#!AMR\n\x3c\x01\x02", None).is_err());
    assert!(decode_audio(b"#!AMR\n\x54", None).is_err());
    assert!(decode_audio(b"#!AMR\n\x78", None).is_err());

    // AMR-WB: empty payload, missing header, truncated frame, reserved FT (11), NO_DATA-only (15).
    assert!(decode_audio(b"#!AMR-WB\n", None).is_err());
    assert!(decode_audio(b"not awb data", Some("awb")).is_err());
    assert!(decode_audio(b"#!AMR-WB\n\x44\x01\x02", None).is_err());
    assert!(decode_audio(b"#!AMR-WB\n\x5c", None).is_err());
    assert!(decode_audio(b"#!AMR-WB\n\x78", None).is_err());

    // G.722: empty.
    assert!(decode_audio(&[], Some("g722")).is_err());

    // G.729: empty, non-multiple-of-10 (and not +2 SID).
    assert!(decode_audio(&[], Some("g729")).is_err());
    assert!(decode_audio(&[0u8; 5], Some("g729")).is_err());
    assert!(decode_audio(&[0u8; 13], Some("g729")).is_err());
}
