use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use voxr_codec::{
    CodecId, Error, G729Config, G729Decoder, G729Encoder, PacketDecoder, PacketEncoder,
};

const SAMPLE_RATE: f64 = 8_000.0;
const FRAME: usize = 80;
const SPEECH_BYTES: usize = 10;

fn gen_tone_i16(freq_hz: f64, amp: f64, len: usize) -> Vec<i16> {
    (0..len)
        .map(|n| {
            let t = n as f64 / SAMPLE_RATE;
            (amp * (2.0 * std::f64::consts::PI * freq_hz * t).sin()) as i16
        })
        .collect()
}

fn gen_multitone_i16(len: usize) -> Vec<i16> {
    (0..len)
        .map(|n| {
            let t = n as f64 / SAMPLE_RATE;
            let env = 0.65 + 0.35 * (2.0 * std::f64::consts::PI * 3.0 * t).sin();
            let s = 0.45 * (2.0 * std::f64::consts::PI * 300.0 * t).sin()
                + 0.30 * (2.0 * std::f64::consts::PI * 600.0 * t).sin()
                + 0.15 * (2.0 * std::f64::consts::PI * 900.0 * t).sin()
                + 0.10 * (2.0 * std::f64::consts::PI * 1_500.0 * t).sin();
            (14_000.0 * env * s) as i16
        })
        .collect()
}

/// Find the alignment lag in `min_lag..=max_lag` maximizing Pearson correlation
/// between `ref_sig[i]` and `test_sig[i + lag]`, returning `(best_lag, corr, snr_db)`.
fn best_lag_corr_and_snr(
    ref_sig: &[i16],
    test_sig: &[i16],
    skip_head: usize,
    min_lag: usize,
    max_lag: usize,
) -> (usize, f64, f64) {
    let mut best_lag = min_lag;
    let mut best_corr = -1.0_f64;
    let mut best_snr = f64::NEG_INFINITY;

    for lag in min_lag..=max_lag {
        let count = ref_sig.len().min(test_sig.len().saturating_sub(lag));
        if count <= skip_head + 160 {
            continue;
        }
        let mut num = 0.0_f64;
        let mut den_r = 0.0_f64;
        let mut den_t = 0.0_f64;
        let mut err_sq = 0.0_f64;
        for i in skip_head..count {
            let r = ref_sig[i] as f64;
            let t = test_sig[i + lag] as f64;
            num += r * t;
            den_r += r * r;
            den_t += t * t;
            let d = r - t;
            err_sq += d * d;
        }
        let corr = if den_r > 0.0 && den_t > 0.0 {
            num / (den_r * den_t).sqrt()
        } else {
            0.0
        };
        let snr = if err_sq > 0.0 && den_r > 0.0 {
            10.0 * (den_r / err_sq).log10()
        } else {
            0.0
        };
        if corr > best_corr {
            best_corr = corr;
            best_lag = lag;
            best_snr = snr;
        }
    }

    (best_lag, best_corr, best_snr)
}

fn rms(samples: &[i16]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn encode_stream_i16(enc: &mut G729Encoder, pcm: &[i16]) -> Vec<u8> {
    let mut bitstream = Vec::with_capacity((pcm.len() / FRAME) * SPEECH_BYTES);
    let mut pkt = [0u8; SPEECH_BYTES];
    let (chunks, _) = pcm.as_chunks::<FRAME>();
    for chunk in chunks {
        let out = enc.encode_i16(chunk, &mut pkt).unwrap();
        bitstream.extend_from_slice(&pkt[..out.bytes_written]);
    }
    bitstream
}

fn decode_stream_i16(dec: &mut G729Decoder, bitstream: &[u8]) -> Vec<i16> {
    let mut decoded = Vec::with_capacity((bitstream.len() / SPEECH_BYTES) * FRAME);
    let mut frame = [0i16; FRAME];
    let (chunks, _) = bitstream.as_chunks::<SPEECH_BYTES>();
    for chunk in chunks {
        let out = dec.decode_i16(chunk, &mut frame).unwrap();
        decoded.extend_from_slice(&frame[..out.samples_per_channel]);
    }
    decoded
}

fn ffmpeg_has_g729() -> Option<&'static str> {
    let path = "/usr/bin/ffmpeg";
    if !Path::new(path).exists() {
        return None;
    }
    let output = Command::new(path)
        .args(["-hide_banner", "-decoders"])
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    if stdout.contains(" g729 ") {
        Some(path)
    } else {
        None
    }
}

fn ffmpeg_decode_g729(ffmpeg: &str, bitstream: &[u8]) -> Vec<i16> {
    let mut child = Command::new(ffmpeg)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "g729",
            "-i",
            "-",
            "-f",
            "s16le",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(bitstream)
        .expect("write g729 bitstream");
    let output = child.wait_with_output().expect("wait ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg g729 decode failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (pairs, _) = output.stdout.as_chunks::<2>();
    pairs.iter().map(|&b| i16::from_le_bytes(b)).collect()
}

#[test]
fn g729_encoder_metadata() {
    let enc = G729Encoder::new(G729Config { annexb: false });
    let info = enc.info();
    assert_eq!(info.id, CodecId::G729);
    assert_eq!(info.audio_sample_rate_hz, 8_000);
    assert_eq!(info.rtp_clock_rate_hz, 8_000);
    assert_eq!(info.channels, 1);
    assert_eq!(info.default_ptime_ms, 20);
    assert_eq!(info.min_frame_samples, 80);
    assert_eq!(info.max_frame_samples, 960);
    assert_eq!(info.max_packet_bytes, 120);
    assert_eq!(info.algorithmic_delay_samples, 120);
    assert_eq!(info.static_rtp_pt, Some(18));
}

#[test]
fn g729_roundtrip_voiced_440hz_i16_and_f32() {
    let pcm_i16 = gen_tone_i16(440.0, 12_000.0, 8_000);
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut dec = G729Decoder::new(G729Config { annexb: false });

    let bitstream = encode_stream_i16(&mut enc, &pcm_i16);
    assert_eq!(bitstream.len(), 100 * SPEECH_BYTES);
    let decoded = decode_stream_i16(&mut dec, &bitstream);
    assert_eq!(decoded.len(), pcm_i16.len());

    let (lag, corr, snr) = best_lag_corr_and_snr(&pcm_i16, &decoded, 400, 0, 120);
    assert!(
        snr > 8.0,
        "440 Hz i16 roundtrip SNR too low: {snr:.2} dB (corr={corr:.3}, lag={lag})"
    );
    assert!(corr > 0.90, "440 Hz i16 correlation too low: {corr:.3}");

    // f32 API produces equivalent clean reconstruction.
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32_768.0).collect();
    let mut enc_f = G729Encoder::new(G729Config { annexb: false });
    let mut dec_f = G729Decoder::new(G729Config { annexb: false });
    let mut bs_f32 = Vec::with_capacity(bitstream.len());
    let mut pkt = [0u8; SPEECH_BYTES];
    let (chunks_f, _) = pcm_f32.as_chunks::<FRAME>();
    for chunk in chunks_f {
        let out = enc_f.encode_f32(chunk, &mut pkt).unwrap();
        bs_f32.extend_from_slice(&pkt[..out.bytes_written]);
    }
    let mut dec_out_f = Vec::with_capacity(pcm_i16.len());
    let mut frame_f = [0.0_f32; FRAME];
    let (bs_chunks, _) = bs_f32.as_chunks::<SPEECH_BYTES>();
    for chunk in bs_chunks {
        let out = dec_f.decode_f32(chunk, &mut frame_f).unwrap();
        dec_out_f.extend(
            frame_f[..out.samples_per_channel]
                .iter()
                .map(|&x| (x * 32_768.0) as i16),
        );
    }
    let (_, corr_f, snr_f) = best_lag_corr_and_snr(&pcm_i16, &dec_out_f, 400, 0, 120);
    assert!(
        snr_f > 8.0,
        "440 Hz f32 roundtrip SNR too low: {snr_f:.2} dB (corr={corr_f:.3})"
    );
}

fn biquad_hpf(input: &[i16], b: [i16; 3], a: [i16; 3]) -> Vec<i16> {
    let mut x1 = 0.0_f64;
    let mut x2 = 0.0_f64;
    let mut y1 = 0.0_f64;
    let mut y2 = 0.0_f64;
    let b0 = b[0] as f64 / 4096.0;
    let b1 = b[1] as f64 / 4096.0;
    let b2 = b[2] as f64 / 4096.0;
    let a1 = a[1] as f64 / 4096.0;
    let a2 = a[2] as f64 / 4096.0;
    input
        .iter()
        .map(|&s| {
            let x0 = s as f64;
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 + a1 * y1 + a2 * y2;
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            y0.clamp(i16::MIN as f64, i16::MAX as f64) as i16
        })
        .collect()
}

#[test]
fn g729_roundtrip_speech_like_multitone() {
    let pcm = gen_multitone_i16(8_000);
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut dec = G729Decoder::new(G729Config { annexb: false });

    let bitstream = encode_stream_i16(&mut enc, &pcm);
    let decoded = decode_stream_i16(&mut dec, &bitstream);
    assert_eq!(decoded.len(), pcm.len());

    // Measure CS-ACELP reconstruction against the ITU-T G.729 140 Hz + 100 Hz
    // high-pass filtered reference so phase dispersion of the mandatory HPFs
    // does not mask the codec's true SNR.
    let after_140 = biquad_hpf(&pcm, [3790, -7579, 3790], [4096, 7556, -3506]);
    let hpf_ref = biquad_hpf(&after_140, [3875, -7749, 3875], [4096, 7737, -3665]);
    let (lag, corr, snr) = best_lag_corr_and_snr(&hpf_ref, &decoded, 400, 0, 120);
    assert!(
        snr > 8.0,
        "multi-tone roundtrip SNR vs HPF reference too low: {snr:.2} dB (corr={corr:.3}, lag={lag})"
    );
    assert!(corr > 0.90, "multi-tone correlation too low: {corr:.3}");
}

#[test]
fn g729_ffmpeg_interop_encoder_to_decoder() {
    let Some(ffmpeg) = ffmpeg_has_g729() else {
        eprintln!("skipping g729_ffmpeg_interop_encoder_to_decoder: /usr/bin/ffmpeg lacks g729");
        return;
    };

    let signals = [
        ("440hz", gen_tone_i16(440.0, 12_000.0, 8_000)),
        ("multitone", gen_multitone_i16(8_000)),
    ];

    for (name, pcm) in signals {
        let mut enc = G729Encoder::new(G729Config { annexb: false });
        let mut dec = G729Decoder::new(G729Config { annexb: false });

        let bitstream = encode_stream_i16(&mut enc, &pcm);
        let ours = decode_stream_i16(&mut dec, &bitstream);
        let theirs = ffmpeg_decode_g729(ffmpeg, &bitstream);

        assert_eq!(
            theirs.len(),
            ours.len(),
            "{name}: ffmpeg sample count mismatch"
        );
        let rms_ours = rms(&ours[400..]);
        let rms_theirs = rms(&theirs[400..]);
        assert!(
            rms_theirs > 1_000.0,
            "{name}: ffmpeg decoded signal energy too low ({rms_theirs:.1})"
        );
        let ratio = rms_theirs / rms_ours.max(1.0);
        assert!(
            (0.35..=2.75).contains(&ratio),
            "{name}: ffmpeg/ours RMS ratio out of range ({ratio:.2}, theirs={rms_theirs:.1}, ours={rms_ours:.1})"
        );

        let (lag, corr, snr) = best_lag_corr_and_snr(&pcm, &theirs, 400, 0, 120);
        assert!(
            corr > 0.70,
            "{name}: ffmpeg decoded correlation vs input too low: {corr:.3} (lag={lag}, snr={snr:.2} dB)"
        );
    }
}

#[test]
fn g729_annexb_dtx_and_non_annexb() {
    let silence = [0i16; FRAME];
    let mut enc_ab = G729Encoder::new(G729Config { annexb: true });
    let mut enc_a = G729Encoder::new(G729Config { annexb: false });
    let mut pkt = [0u8; SPEECH_BYTES];

    let mut saw_sid = false;
    let mut saw_untransmitted = false;

    for _ in 0..40 {
        let out_a = enc_a.encode_i16(&silence, &mut pkt).unwrap();
        assert_eq!(out_a.bytes_written, SPEECH_BYTES);
        assert!(!out_a.is_dtx);
        assert_eq!(out_a.rtp_timestamp_delta, FRAME as u32);

        let out_ab = enc_ab.encode_i16(&silence, &mut pkt).unwrap();
        assert_eq!(out_ab.rtp_timestamp_delta, FRAME as u32);
        match out_ab.bytes_written {
            2 => {
                assert!(out_ab.is_dtx);
                saw_sid = true;
            }
            0 => {
                assert!(out_ab.is_dtx);
                saw_untransmitted = true;
            }
            10 => {
                assert!(!out_ab.is_dtx);
            }
            other => panic!("unexpected Annex B frame size: {other}"),
        }
    }

    assert!(saw_sid, "expected at least one 2-byte SID frame on silence");
    assert!(
        saw_untransmitted,
        "expected at least one 0-byte untransmitted DTX frame on silence"
    );
}

#[test]
fn g729_multiframe_20ms_and_40ms() {
    let pcm = gen_tone_i16(350.0, 10_000.0, 320);
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut dec = G729Decoder::new(G729Config { annexb: false });

    let mut pkt20 = [0u8; 20];
    let out20 = enc.encode_i16(&pcm[..160], &mut pkt20).unwrap();
    assert_eq!(out20.bytes_written, 20);
    assert!(!out20.is_dtx);
    assert_eq!(out20.rtp_timestamp_delta, 160);
    let mut pcm_out20 = [0i16; 160];
    let dec20 = dec.decode_i16(&pkt20, &mut pcm_out20).unwrap();
    assert_eq!(dec20.samples_per_channel, 160);

    let mut pkt40 = [0u8; 40];
    let out40 = enc.encode_i16(&pcm, &mut pkt40).unwrap();
    assert_eq!(out40.bytes_written, 40);
    assert!(!out40.is_dtx);
    assert_eq!(out40.rtp_timestamp_delta, 320);
    let mut pcm_out40 = [0i16; 320];
    let dec40 = dec.decode_i16(&pkt40, &mut pcm_out40).unwrap();
    assert_eq!(dec40.samples_per_channel, 320);
}

#[test]
fn g729_buffer_too_small_atomic() {
    let pcm = gen_tone_i16(440.0, 10_000.0, FRAME);
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut fresh = G729Encoder::new(G729Config { annexb: false });

    let mut tiny = [0u8; 9];
    let err = enc.encode_i16(&pcm, &mut tiny).unwrap_err();
    assert_eq!(
        err,
        Error::BufferTooSmall {
            needed: 10,
            provided: 9
        }
    );

    let mut out1 = [0u8; 10];
    let mut out2 = [0u8; 10];
    enc.encode_i16(&pcm, &mut out1).unwrap();
    fresh.encode_i16(&pcm, &mut out2).unwrap();
    assert_eq!(out1, out2);
}

#[test]
fn g729_invalid_frame_size_rejected() {
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut out = [0u8; 120];
    for bad_len in [0usize, 79, 81, 1000] {
        let pcm = vec![0i16; bad_len];
        let err = enc.encode_i16(&pcm, &mut out).unwrap_err();
        assert!(matches!(err, Error::InvalidFrameSize { got, .. } if got == bad_len));
    }
}

#[test]
fn g729_non_finite_f32_safe() {
    let mut pcm = [0.0_f32; FRAME];
    pcm[0] = f32::NAN;
    pcm[1] = f32::INFINITY;
    pcm[2] = f32::NEG_INFINITY;

    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut dec = G729Decoder::new(G729Config { annexb: false });
    let mut pkt = [0u8; SPEECH_BYTES];
    let out = enc.encode_f32(&pcm, &mut pkt).unwrap();
    assert_eq!(out.bytes_written, SPEECH_BYTES);

    let mut decoded = [0.0_f32; FRAME];
    let d_out = dec.decode_f32(&pkt, &mut decoded).unwrap();
    assert_eq!(d_out.samples_per_channel, FRAME);
    assert!(decoded.iter().all(|s| s.is_finite()));
}

#[test]
fn g729_reset_deterministic() {
    let pcm = gen_multitone_i16(320);
    let mut enc = G729Encoder::new(G729Config { annexb: false });
    let mut fresh = G729Encoder::new(G729Config { annexb: false });

    let first = encode_stream_i16(&mut enc, &pcm);
    enc.reset();
    let after_reset = encode_stream_i16(&mut enc, &pcm);
    let from_fresh = encode_stream_i16(&mut fresh, &pcm);

    assert_eq!(first, after_reset);
    assert_eq!(after_reset, from_fresh);
}
