use std::f32::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};

use voxr_codec::{
    AmrNbConfig, AmrNbDecoder, AmrNbEncoder, AmrNbMode, CodecId, Error, PacketDecoder,
    PacketEncoder,
};

const ALL_MODES: [AmrNbMode; 8] = [
    AmrNbMode::Mr475,
    AmrNbMode::Mr515,
    AmrNbMode::Mr59,
    AmrNbMode::Mr67,
    AmrNbMode::Mr74,
    AmrNbMode::Mr795,
    AmrNbMode::Mr102,
    AmrNbMode::Mr122,
];

const EXPECTED_FRAME_BYTES: [usize; 8] = [13, 14, 16, 18, 20, 21, 27, 32];

/// Least correlation with the input that counts as the same sound.
const MIN_CORR: f32 = 0.9;

/// A gliding voice with nothing below 300 Hz, where the codec's low-cut filter
/// moves the phase.
fn make_voice_i16(frames: usize) -> Vec<i16> {
    (0..frames * 160)
        .map(|n| {
            let t = n as f32 / 8_000.0;
            let p = 2.0 * PI * 200.0 * t - 20.0 / 3.0 * (2.0 * PI * 3.0 * t).cos();
            let s = 0.5 * (2.0 * p).sin() + 0.3 * (3.0 * p).sin() + 0.2 * (5.0 * p).sin();
            (s * 12_000.0 * (0.6 + 0.4 * (2.0 * PI * 4.0 * t).sin())) as i16
        })
        .collect()
}

fn make_speech_like_i16(frames: usize) -> Vec<i16> {
    let total = frames * 160;
    let mut pcm = Vec::with_capacity(total);
    for n in 0..total {
        let t = n as f32 / 8_000.0;
        let f0 = 160.0 + 30.0 * (2.0 * PI * 3.0 * t).sin();
        let s = 0.45 * (2.0 * PI * f0 * t).sin()
            + 0.30 * (2.0 * PI * 2.0 * f0 * t).sin()
            + 0.15 * (2.0 * PI * 3.0 * f0 * t).sin()
            + 0.08 * (2.0 * PI * 5.0 * f0 * t).sin();
        pcm.push((s * 14_000.0) as i16);
    }
    pcm
}

fn best_lag_correlation(reference: &[i16], decoded: &[i16], max_lag: usize) -> f32 {
    let len = reference.len().min(decoded.len());
    let mut best = f32::NEG_INFINITY;
    for lag in 0..=max_lag {
        let mut num = 0.0_f64;
        let mut er = 1e-9_f64;
        let mut ed = 1e-9_f64;
        for i in 0..(len.saturating_sub(lag)) {
            let r = reference[i] as f64;
            let d = decoded[i + lag] as f64;
            num += r * d;
            er += r * r;
            ed += d * d;
        }
        let corr = (num / (er.sqrt() * ed.sqrt())) as f32;
        if corr > best {
            best = corr;
        }
    }
    best
}

fn rms(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for &s in samples {
        let v = s as f64;
        sum += v * v;
    }
    (sum / samples.len() as f64).sqrt() as f32
}

fn ffmpeg_has_amrnb() -> bool {
    let Ok(out) = Command::new("/usr/bin/ffmpeg")
        .args(["-hide_banner", "-decoders"])
        .output()
    else {
        return false;
    };
    if !out.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    stdout.contains("amrnb")
}

#[test]
fn codec_info_and_frame_sizes() {
    let enc = AmrNbEncoder::new(AmrNbConfig::default());
    let dec = AmrNbDecoder::new();
    let ei = enc.info();
    let di = dec.info();

    assert_eq!(ei, di);
    assert_eq!(ei.id, CodecId::AmrNb);
    assert_eq!(ei.audio_sample_rate_hz, 8_000);
    assert_eq!(ei.rtp_clock_rate_hz, 8_000);
    assert_eq!(ei.channels, 1);
    assert_eq!(ei.default_ptime_ms, 20);
    assert_eq!(ei.min_frame_samples, 160);
    assert_eq!(ei.max_frame_samples, 160);
    assert_eq!(ei.max_packet_bytes, 32);
    assert_eq!(ei.algorithmic_delay_samples, 200);
    assert_eq!(ei.static_rtp_pt, None);

    let pcm = make_speech_like_i16(1);
    let mut pkt = [0u8; 32];
    for (&mode, &expected_bytes) in ALL_MODES.iter().zip(EXPECTED_FRAME_BYTES.iter()) {
        let mut e = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let out = e.encode_i16(&pcm, &mut pkt).unwrap();
        assert_eq!(out.bytes_written, expected_bytes, "mode {mode:?}");
        assert!(!out.is_dtx, "mode {mode:?}");
        assert_eq!(out.rtp_timestamp_delta, 160);
        assert_eq!((pkt[0] >> 3) & 0x0F, mode.frame_type());
        assert_ne!(pkt[0] & 0x04, 0, "Q bit must be set on encoded frame");
    }
}

#[test]
fn roundtrip_all_modes_i16_and_f32() {
    let pcm_i16 = make_voice_i16(30);
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32_768.0).collect();

    for mode in ALL_MODES {
        let mut enc_i16 = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let mut dec_i16 = AmrNbDecoder::new();
        let mut enc_f32 = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let mut dec_f32 = AmrNbDecoder::new();

        let mut pkt = [0u8; 32];
        let mut decoded_i16 = Vec::with_capacity(pcm_i16.len());
        let mut decoded_f32_i16 = Vec::with_capacity(pcm_i16.len());
        let mut out_i16 = [0_i16; 160];
        let mut out_f32 = [0.0_f32; 160];

        for (src_i16, src_f32) in pcm_i16
            .as_chunks::<160>()
            .0
            .iter()
            .zip(pcm_f32.as_chunks::<160>().0.iter())
        {
            let e1 = enc_i16.encode_i16(src_i16, &mut pkt).unwrap();
            let d1 = dec_i16
                .decode_i16(&pkt[..e1.bytes_written], &mut out_i16)
                .unwrap();
            assert_eq!(d1.samples_per_channel, 160);
            assert!(!d1.concealed);
            assert_eq!(d1.rtp_timestamp_delta, 160);
            decoded_i16.extend_from_slice(&out_i16);

            let e2 = enc_f32.encode_f32(src_f32, &mut pkt).unwrap();
            let d2 = dec_f32
                .decode_f32(&pkt[..e2.bytes_written], &mut out_f32)
                .unwrap();
            assert_eq!(d2.samples_per_channel, 160);
            assert!(!d2.concealed);
            for &s in &out_f32 {
                assert!(s.is_finite());
                decoded_f32_i16.push((s * 32_768.0).clamp(-32_768.0, 32_767.0) as i16);
            }
        }

        // Skip initial convergence frames when checking reconstructed energy.
        let tail_ref = &pcm_i16[800..];
        let tail_dec_i16 = &decoded_i16[800..];
        let tail_dec_f32 = &decoded_f32_i16[800..];
        let ref_rms = rms(tail_ref);
        let dec_rms_i16 = rms(tail_dec_i16);
        let dec_rms_f32 = rms(tail_dec_f32);
        let corr = best_lag_correlation(tail_ref, tail_dec_i16, 240);
        assert!(corr > 0.85, "mode {mode:?} correlation: {corr}");
        assert!(
            dec_rms_i16 > ref_rms * 0.6 && dec_rms_i16 < ref_rms * 1.3,
            "mode {mode:?} i16 RMS out of range: ref={ref_rms}, dec={dec_rms_i16}"
        );
        assert!(
            dec_rms_f32 > ref_rms * 0.6 && dec_rms_f32 < ref_rms * 1.3,
            "mode {mode:?} f32 RMS out of range: ref={ref_rms}, dec={dec_rms_f32}"
        );
    }
}

/// Streams from the reference encoder: 25 frames of `make_voice_i16` in
/// each mode, `MR475` first.
#[test]
fn decodes_reference_streams() {
    let amr = include_bytes!("data/amr_nb_reference.amr");
    let mut packets = &amr[6..];
    let pcm = make_voice_i16(25);

    for (mode, len) in ALL_MODES.into_iter().zip(EXPECTED_FRAME_BYTES) {
        let mut dec = AmrNbDecoder::new();
        let mut decoded = Vec::with_capacity(pcm.len());
        let mut out = [0_i16; 160];
        for _ in 0..25 {
            let (packet, rest) = packets.split_at(len);
            packets = rest;
            dec.decode_i16(packet, &mut out).unwrap();
            decoded.extend_from_slice(&out);
        }
        let corr = best_lag_correlation(&pcm[800..], &decoded[800..], 240);
        assert!(corr > MIN_CORR, "mode {mode:?} correlation: {corr}");
        let level = rms(&decoded[800..]) / rms(&pcm[800..]);
        assert!((0.8..1.1).contains(&level), "mode {mode:?} level: {level}");
    }
    assert!(packets.is_empty());
}

/// A SID frame states the level of the background noise. The reference decoder
/// plays these three at 42, 329 and 2629.
#[test]
fn comfort_noise_plays_at_the_level_sent() {
    for (log_en, expected) in [(28_u8, 42.0_f32), (40, 329.0), (52, 2_629.0)] {
        // LSF indices 0, 128, 256 and 256, then the level, an update, MR122.
        let bits = (128_u64 << 29) | (256 << 20) | (256 << 11);
        let bits = bits | (u64::from(log_en) << 5) | (1 << 4) | (7 << 1);
        let mut sid = [0x44_u8; 6];
        sid[1..].copy_from_slice(&bits.to_be_bytes()[3..]);
        let mut dec = AmrNbDecoder::new();
        let mut heard = Vec::new();
        let mut out = [0_i16; 160];
        for n in 0..50 {
            let packet = if n % 8 == 0 { &sid[..] } else { &[0x7C] };
            dec.decode_i16(packet, &mut out).unwrap();
            heard.extend_from_slice(&out);
        }
        let level = rms(&heard[1_600..]) / expected;
        assert!((0.8..1.25).contains(&level), "log_en {log_en}: {level}");
    }
}

/// Background noise is as loud after DTX as before it, and so is a voice after
/// the pause.
#[test]
fn dtx_keeps_the_background_level() {
    let mut seed = 1_u32;
    let mut pcm: Vec<i16> = (0..160 * 100)
        .map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 16) % 61) as i16 - 30
        })
        .collect();
    let voice = make_voice_i16(25);
    pcm.extend_from_slice(&voice);

    let mut enc = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: true,
    });
    let mut dec = AmrNbDecoder::new();
    let mut pkt = [0_u8; 32];
    let mut out = [0_i16; 160];
    let mut heard = Vec::new();
    let mut quiet_frames = 0;
    for frame in pcm.as_chunks::<160>().0 {
        let e = enc.encode_i16(frame, &mut pkt).unwrap();
        quiet_frames += usize::from(e.is_dtx);
        dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();
        heard.extend_from_slice(&out);
    }
    assert!(quiet_frames > 80);
    let noise = rms(&heard[3_200..16_000]) / rms(&pcm[3_200..16_000]);
    assert!((0.7..1.3).contains(&noise), "noise level: {noise}");
    let corr = best_lag_correlation(&voice[800..], &heard[16_800..], 240);
    assert!(corr > MIN_CORR, "voice after the pause: {corr}");
}

#[test]
fn ffmpeg_amrnb_decode_interop() {
    if !ffmpeg_has_amrnb() {
        eprintln!("skipping ffmpeg_amrnb_decode_interop: /usr/bin/ffmpeg lacks amrnb decoder");
        return;
    }

    let pcm = make_speech_like_i16(25);
    let modes = [AmrNbMode::Mr475, AmrNbMode::Mr74, AmrNbMode::Mr122];

    for mode in modes {
        let mut enc = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let mut amr_bytes = Vec::from(&b"#!AMR\n"[..]);
        let mut pkt = [0u8; 32];
        for frame in pcm.as_chunks::<160>().0 {
            let out = enc.encode_i16(frame, &mut pkt).unwrap();
            amr_bytes.extend_from_slice(&pkt[..out.bytes_written]);
        }

        let mut child = Command::new("/usr/bin/ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "amr",
                "-i",
                "-",
                "-f",
                "s16le",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn ffmpeg");

        child
            .stdin
            .take()
            .expect("stdin")
            .write_all(&amr_bytes)
            .expect("write amr bytes");
        let output = child.wait_with_output().expect("wait ffmpeg");
        assert!(
            output.status.success(),
            "ffmpeg failed for {mode:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let mut decoded = Vec::with_capacity(output.stdout.len() / 2);
        for &chunk in output.stdout.as_chunks::<2>().0 {
            decoded.push(i16::from_le_bytes(chunk));
        }

        assert_eq!(
            decoded.len(),
            pcm.len(),
            "sample count mismatch for {mode:?}"
        );
        let energy = rms(&decoded[800..]);
        assert!(
            energy > 100.0,
            "ffmpeg decoded near-silent signal for {mode:?}: rms={energy}"
        );
        let corr = best_lag_correlation(&pcm[800..], &decoded[800..], 240);
        assert!(
            corr > 0.05,
            "expected positive correlation with ffmpeg for {mode:?}, got {corr}"
        );
    }
}

#[test]
fn mode_switching_mid_stream() {
    let sequence = [
        AmrNbMode::Mr475,
        AmrNbMode::Mr74,
        AmrNbMode::Mr122,
        AmrNbMode::Mr59,
    ];
    let pcm = make_speech_like_i16(20);
    let mut enc = AmrNbEncoder::new(AmrNbConfig {
        mode: sequence[0],
        dtx: false,
    });
    let mut dec = AmrNbDecoder::new();
    let mut pkt = [0u8; 32];
    let mut out = [0_i16; 160];

    for (idx, frame) in pcm.as_chunks::<160>().0.iter().enumerate() {
        let mode = sequence[(idx / 5) % sequence.len()];
        enc.set_mode(mode);
        let e = enc.encode_i16(frame, &mut pkt).unwrap();
        assert_eq!((pkt[0] >> 3) & 0x0F, mode.frame_type());
        let d = dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();
        assert_eq!(d.samples_per_channel, 160);
        assert!(!d.concealed);
    }
}

#[test]
fn dtx_sid_no_data_and_concealment() {
    let silence = [0_i16; 160];
    let mut enc = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: true,
    });
    let mut dec = AmrNbDecoder::new();
    let mut pkt = [0u8; 32];
    let mut out_i16 = [0_i16; 160];
    let mut out_f32 = [0.0_f32; 160];

    let mut saw_sid = false;
    let mut saw_no_data = false;
    for _ in 0..25 {
        let e = enc.encode_i16(&silence, &mut pkt).unwrap();
        if e.is_dtx {
            if e.bytes_written == 6 {
                saw_sid = true;
                assert_eq!((pkt[0] >> 3) & 0x0F, 8);
                assert_eq!(pkt[5] & 0x01, 0, "SID padding bit 39 must be zero");
            } else if e.bytes_written == 1 {
                saw_no_data = true;
                assert_eq!((pkt[0] >> 3) & 0x0F, 15);
            }
            let d = dec
                .decode_i16(&pkt[..e.bytes_written], &mut out_i16)
                .unwrap();
            assert_eq!(d.samples_per_channel, 160);
            assert!(d.concealed);
        } else {
            let d = dec
                .decode_i16(&pkt[..e.bytes_written], &mut out_i16)
                .unwrap();
            assert_eq!(d.samples_per_channel, 160);
        }
    }
    assert!(
        saw_sid,
        "expected DTX to emit at least one SID frame (FT=8)"
    );
    assert!(
        saw_no_data,
        "expected DTX to emit at least one NO_DATA frame (FT=15)"
    );

    // Explicit Q=0 bad frame must conceal without error.
    let mut bad = [0u8; 32];
    bad[0] = 7 << 3; // FT=7 (MR122), Q=0
    let d_bad = dec.decode_i16(&bad, &mut out_i16).unwrap();
    assert_eq!(d_bad.samples_per_channel, 160);
    assert!(d_bad.concealed);

    // Explicit lost-frame concealment (i16 and f32).
    let d_lost_i16 = dec.decode_lost_i16(160, &mut out_i16).unwrap();
    assert_eq!(d_lost_i16.samples_per_channel, 160);
    assert!(d_lost_i16.concealed);
    let d_lost_f32 = dec.decode_lost_f32(160, &mut out_f32).unwrap();
    assert_eq!(d_lost_f32.samples_per_channel, 160);
    assert!(d_lost_f32.concealed);
    assert!(out_f32.iter().all(|s| s.is_finite()));
}

#[test]
fn buffer_atomicity_reset_and_non_finite() {
    let pcm = make_speech_like_i16(2);
    let mut enc_a = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: false,
    });
    let mut enc_b = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: false,
    });

    let mut tiny = [0u8; 5];
    let err = enc_a.encode_i16(&pcm[..160], &mut tiny).unwrap_err();
    assert!(matches!(
        err,
        Error::BufferTooSmall {
            needed: 32,
            provided: 5
        }
    ));

    let mut pkt_a = [0u8; 32];
    let mut pkt_b = [0u8; 32];
    let ea = enc_a.encode_i16(&pcm[..160], &mut pkt_a).unwrap();
    let eb = enc_b.encode_i16(&pcm[..160], &mut pkt_b).unwrap();
    assert_eq!(ea, eb);
    assert_eq!(pkt_a, pkt_b);

    // Reset produces deterministic identical output.
    enc_a.reset();
    let ea2 = enc_a.encode_i16(&pcm[..160], &mut pkt_a).unwrap();
    assert_eq!(ea2, eb);
    assert_eq!(pkt_a, pkt_b);

    // Non-finite f32 input maps safely without panicking or producing NaN/Inf.
    let mut bad_f32 = [0.0_f32; 160];
    bad_f32[0] = f32::NAN;
    bad_f32[1] = f32::INFINITY;
    bad_f32[2] = f32::NEG_INFINITY;
    let e_nf = enc_a.encode_f32(&bad_f32, &mut pkt_a).unwrap();
    let mut dec = AmrNbDecoder::new();
    let mut out_f32 = [0.0_f32; 160];
    dec.decode_f32(&pkt_a[..e_nf.bytes_written], &mut out_f32)
        .unwrap();
    assert!(out_f32.iter().all(|s| s.is_finite()));
}

#[test]
fn adversarial_random_byte_sweep() {
    let mut dec = AmrNbDecoder::new();
    let mut out = [0_i16; 160];
    let mut state = 0x1234_5678_9abc_def0_u64;

    for iter in 0..500usize {
        let mut buf = [0u8; 40];
        for b in &mut buf {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *b = (state >> 56) as u8;
        }
        let len = iter % buf.len();
        let _ = dec.decode_i16(&buf[..len], &mut out);
    }
}

/// Good frames sound right again soon after a burst of damaged ones.
#[test]
fn recovers_after_damaged_frames() {
    let mut encoder = AmrNbEncoder::new(AmrNbConfig {
        mode: AmrNbMode::Mr122,
        dtx: false,
    });
    let frames: Vec<Vec<u8>> = (0..60 * 160)
        .map(|i| (9_000.0 * (i as f32 * 0.345_575).sin()) as i16)
        .collect::<Vec<_>>()
        .as_chunks::<160>()
        .0
        .iter()
        .map(|pcm| {
            let mut packet = [0u8; 40];
            let info = encoder.encode_i16(&pcm[..], &mut packet).unwrap();
            packet[..info.bytes_written].to_vec()
        })
        .collect();

    let mut seed = 1u32;
    for burst in 0..50 {
        let mut decoder = AmrNbDecoder::new();
        let mut out = [0i16; 160];
        for frame in &frames[..30] {
            let mut damaged = frame.clone();
            for byte in &mut damaged[1..] {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                *byte = (seed >> 16) as u8;
            }
            decoder.decode_i16(&damaged, &mut out).unwrap();
        }
        for frame in &frames[30..] {
            decoder.decode_i16(frame, &mut out).unwrap();
        }
        let level = rms(&out) / 32_768.0;
        assert!((0.1..0.4).contains(&level), "burst {burst} level: {level}");
    }
}
