use core::f32::consts::PI;
use std::path::PathBuf;
use std::process::Command;

use voxr_codec::g722::{G722Config, G722Decoder, G722Encoder, G722Mode};
use voxr_codec::{CodecId, Error, PacketDecoder, PacketEncoder};

const SAMPLE_RATE: f32 = 16_000.0;

fn sine_samples(len: usize, freq_hz: f32, amp: f32) -> Vec<i16> {
    (0..len)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE;
            (amp * (2.0 * PI * freq_hz * t).sin() * 32_767.0) as i16
        })
        .collect()
}

fn best_snr_db(reference: &[i16], decoded: &[i16], skip: usize, max_lag: usize) -> (f64, usize) {
    let mut best_snr = f64::NEG_INFINITY;
    let mut best_lag = 0usize;
    for lag in 0..max_lag {
        let mut sig = 0.0_f64;
        let mut err = 0.0_f64;
        let end = reference.len().min(decoded.len().saturating_sub(lag));
        if end <= skip {
            continue;
        }
        for i in skip..end {
            let r = f64::from(reference[i]);
            let d = f64::from(decoded[i + lag]);
            sig += r * r;
            err += (r - d) * (r - d);
        }
        let snr = if err == 0.0 {
            100.0
        } else {
            10.0 * (sig / err).log10()
        };
        if snr > best_snr {
            best_snr = snr;
            best_lag = lag;
        }
    }
    (best_snr, best_lag)
}

#[test]
fn codec_info_and_rfc3551_clock_rate() {
    for plc in [false, true] {
        let cfg = G722Config {
            mode: G722Mode::Mode1_64kbps,
            plc,
        };
        let mut enc = G722Encoder::new(cfg);
        let mut dec = G722Decoder::new(cfg);

        for info in [enc.info(), dec.info()] {
            assert_eq!(info.id, CodecId::G722);
            assert_eq!(info.audio_sample_rate_hz, 16_000);
            assert_eq!(info.rtp_clock_rate_hz, 8_000);
            assert_eq!(info.channels, 1);
            assert_eq!(info.default_ptime_ms, 20);
            assert_eq!(info.min_frame_samples, 2);
            assert_eq!(info.max_frame_samples, 1920);
            assert_eq!(info.max_packet_bytes, 960);
            assert_eq!(info.algorithmic_delay_samples, 22);
            assert_eq!(info.static_rtp_pt, Some(9));
        }

        let pcm = [0i16; 320];
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 320];
        let enc_out = enc.encode_i16(&pcm, &mut pkt).unwrap();
        assert_eq!(enc_out.bytes_written, 160);
        assert!(!enc_out.is_dtx);
        assert_eq!(enc_out.rtp_timestamp_delta, 160);

        let dec_out = dec.decode_i16(&pkt, &mut out).unwrap();
        assert_eq!(dec_out.samples_per_channel, 320);
        assert!(!dec_out.concealed);
        assert_eq!(dec_out.rtp_timestamp_delta, 160);

        let lost_out = dec.decode_lost_i16(320, &mut out).unwrap();
        assert_eq!(lost_out.samples_per_channel, 320);
        assert!(lost_out.concealed);
        assert_eq!(lost_out.rtp_timestamp_delta, 160);
    }
}

#[test]
fn roundtrip_snr_and_embedded_modes() {
    let input = sine_samples(3200, 440.0, 0.3);
    let mut encoded_64 = [0u8; 1600];

    for (mode, min_snr, lsb_mask) in [
        (G722Mode::Mode1_64kbps, 35.0, 0x00_u8),
        (G722Mode::Mode2_56kbps, 28.0, 0x01_u8),
        (G722Mode::Mode3_48kbps, 22.0, 0x03_u8),
    ] {
        let cfg = G722Config { mode, plc: false };
        let mut enc = G722Encoder::new(cfg);
        let mut dec = G722Decoder::new(cfg);

        let mut pkt = [0u8; 160];
        let mut decoded = Vec::with_capacity(input.len());
        let mut all_bytes = Vec::with_capacity(input.len() / 2);

        for frame in input.as_chunks::<320>().0 {
            let e = enc.encode_i16(frame, &mut pkt).unwrap();
            assert_eq!(e.bytes_written, 160);
            assert_eq!(e.rtp_timestamp_delta, 160);
            if lsb_mask != 0 {
                assert!(
                    pkt.iter().all(|&b| (b & lsb_mask) == 0),
                    "mode {mode:?} failed to zero lower LSBs"
                );
            }
            all_bytes.extend_from_slice(&pkt);

            let mut out = [0i16; 320];
            let d = dec.decode_i16(&pkt, &mut out).unwrap();
            assert_eq!(d.samples_per_channel, 320);
            decoded.extend_from_slice(&out);
        }

        if mode == G722Mode::Mode1_64kbps {
            encoded_64.copy_from_slice(&all_bytes);
        }

        let (snr, lag) = best_snr_db(&input, &decoded, 320, 40);
        assert_eq!(lag, 22, "mode {mode:?} expected 22-sample delay, got {lag}");
        assert!(
            snr > min_snr,
            "mode {mode:?} 440 Hz SNR {snr:.2} dB <= {min_snr:.2} dB"
        );
    }

    // Embedded decoding: 64 kbps bitstream decoded in 56 kbps and 48 kbps modes.
    for (mode, min_snr) in [
        (G722Mode::Mode2_56kbps, 28.0),
        (G722Mode::Mode3_48kbps, 22.0),
    ] {
        let mut dec = G722Decoder::new(G722Config { mode, plc: false });
        let mut decoded = vec![0i16; input.len()];
        for (pkt, out) in encoded_64
            .as_chunks::<160>()
            .0
            .iter()
            .zip(decoded.as_chunks_mut::<320>().0.iter_mut())
        {
            dec.decode_i16(pkt, out).unwrap();
        }
        let (snr, lag) = best_snr_db(&input, &decoded, 320, 40);
        assert_eq!(lag, 22);
        assert!(
            snr > min_snr,
            "embedded decode {mode:?} SNR {snr:.2} dB <= {min_snr:.2} dB"
        );
    }
}

#[test]
fn qmf_roundtrip_delay_is_22_samples_for_even_and_odd_impulse() {
    for imp_pos in [0usize, 1usize] {
        let mut pcm = vec![0i16; 128];
        pcm[imp_pos] = 4096;
        let mut pkt = [0u8; 64];
        let mut out = [0i16; 128];

        let mut enc = G722Encoder::new(G722Config {
            mode: G722Mode::Mode1_64kbps,
            plc: false,
        });
        let mut dec = G722Decoder::new(G722Config {
            mode: G722Mode::Mode1_64kbps,
            plc: false,
        });
        enc.encode_i16(&pcm, &mut pkt).unwrap();
        dec.decode_i16(&pkt, &mut out).unwrap();

        let peak_idx = out
            .iter()
            .enumerate()
            .max_by_key(|(_, v)| v.unsigned_abs())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            peak_idx - imp_pos,
            22,
            "impulse at {imp_pos} peaked at {peak_idx}"
        );
    }
}

#[test]
fn multitone_wideband_roundtrip_snr() {
    let input: Vec<i16> = (0..3200)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE;
            let v = 0.5 * (2.0 * PI * 440.0 * t).sin()
                + 0.3 * (2.0 * PI * 1200.0 * t).sin()
                + 0.2 * (2.0 * PI * 5000.0 * t).sin();
            (0.35 * v * 32_767.0) as i16
        })
        .collect();

    let cfg = G722Config {
        mode: G722Mode::Mode1_64kbps,
        plc: false,
    };
    let mut enc = G722Encoder::new(cfg);
    let mut dec = G722Decoder::new(cfg);
    let mut pkt = [0u8; 160];
    let mut decoded = vec![0i16; input.len()];
    for (src, dst) in input
        .as_chunks::<320>()
        .0
        .iter()
        .zip(decoded.as_chunks_mut::<320>().0.iter_mut())
    {
        enc.encode_i16(src, &mut pkt).unwrap();
        dec.decode_i16(&pkt, dst).unwrap();
    }
    let (snr, lag) = best_snr_db(&input, &decoded, 320, 40);
    assert_eq!(lag, 22);
    assert!(snr > 28.0, "wideband multi-tone SNR {snr:.2} dB <= 28 dB");
}

#[test]
fn plc_continuity_fade_silence_recovery_and_reset() {
    let cfg = G722Config {
        mode: G722Mode::Mode1_64kbps,
        plc: true,
    };
    let mut enc = G722Encoder::new(cfg);
    let mut dec = G722Decoder::new(cfg);

    let input = sine_samples(3200, 200.0, 0.35);
    let mut pkt = [0u8; 160];
    let mut out = [0i16; 320];

    // Feed 6 good frames (120 ms) to populate PLC pitch history.
    for frame in input.as_chunks::<320>().0.iter().take(6) {
        enc.encode_i16(frame, &mut pkt).unwrap();
        dec.decode_i16(&pkt, &mut out).unwrap();
    }
    let rms_good = (out
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / out.len() as f64)
        .sqrt();
    assert!(rms_good > 1000.0);

    // Conceal 5 frames (100 ms): first 10 ms holds level, 10..60 ms fades, >60 ms is silence.
    let mut rms_frames = [0.0_f64; 5];
    for (k, slot) in rms_frames.iter_mut().enumerate() {
        let info = dec.decode_lost_i16(320, &mut out).unwrap();
        assert!(info.concealed);
        assert_eq!(info.samples_per_channel, 320);
        *slot = (out
            .iter()
            .map(|&s| f64::from(s) * f64::from(s))
            .sum::<f64>()
            / out.len() as f64)
            .sqrt();
        if k >= 3 {
            // After 60 ms (960 samples = 3 frames), PLC output must be exact silence.
            assert!(
                out.iter().all(|&s| s == 0),
                "expected silence in erased frame {k}"
            );
        }
    }
    assert!(
        rms_frames[0] > rms_good * 0.3,
        "initial PLC frame too quiet"
    );
    assert!(
        rms_frames[1] < rms_frames[0],
        "expected PLC attenuation ramp"
    );
    assert!(
        rms_frames[2] < rms_frames[1],
        "expected continued attenuation"
    );

    // Recovery frame blends smoothly without clipping.
    enc.encode_i16(&input[1920..2240], &mut pkt).unwrap();
    let rec = dec.decode_i16(&pkt, &mut out).unwrap();
    assert!(!rec.concealed);
    assert!(out.iter().any(|&s| s != 0));

    // Reset clears history and ADPCM predictor state.
    dec.reset();
    let mut after_reset = [0i16; 320];
    dec.decode_lost_i16(320, &mut after_reset).unwrap();
    assert!(after_reset.iter().all(|&s| s == 0));
}

#[test]
fn error_paths_atomicity_and_non_finite_f32() {
    let cfg = G722Config::default();
    let mut enc = G722Encoder::new(cfg);
    let mut ref_enc = G722Encoder::new(cfg);
    let mut dec = G722Decoder::new(cfg);
    let mut ref_dec = G722Decoder::new(cfg);

    let pcm = sine_samples(320, 440.0, 0.25);
    let mut tiny_pkt = [0u8; 159];
    assert_eq!(
        enc.encode_i16(&pcm, &mut tiny_pkt),
        Err(Error::BufferTooSmall {
            needed: 160,
            provided: 159
        })
    );

    // BufferTooSmall must leave encoder state untouched.
    let mut pkt = [0u8; 160];
    let mut ref_pkt = [0u8; 160];
    enc.encode_i16(&pcm, &mut pkt).unwrap();
    ref_enc.encode_i16(&pcm, &mut ref_pkt).unwrap();
    assert_eq!(pkt, ref_pkt);

    // BufferTooSmall must leave decoder + PLC state untouched.
    let mut tiny_out = [0i16; 319];
    assert_eq!(
        dec.decode_i16(&pkt, &mut tiny_out),
        Err(Error::BufferTooSmall {
            needed: 320,
            provided: 319
        })
    );
    let mut out = [0i16; 320];
    let mut ref_out = [0i16; 320];
    dec.decode_i16(&pkt, &mut out).unwrap();
    ref_dec.decode_i16(&pkt, &mut ref_out).unwrap();
    assert_eq!(out, ref_out);

    // Odd and out-of-range frame sizes rejected.
    let mut scratch = [0u8; 960];
    assert!(matches!(
        enc.encode_i16(&[0i16; 3], &mut scratch),
        Err(Error::InvalidFrameSize { got: 3, .. })
    ));
    assert!(matches!(
        enc.encode_i16(&[], &mut scratch),
        Err(Error::InvalidFrameSize { got: 0, .. })
    ));
    assert!(matches!(
        dec.decode_lost_i16(321, &mut [0i16; 321]),
        Err(Error::InvalidFrameSize { got: 321, .. })
    ));
    assert!(matches!(
        dec.decode_i16(&[], &mut out),
        Err(Error::InvalidPacket {
            codec: CodecId::G722,
            ..
        })
    ));
    assert!(matches!(
        dec.decode_i16(&[0u8; 961], &mut [0i16; 1922]),
        Err(Error::InvalidPacket {
            codec: CodecId::G722,
            ..
        })
    ));

    // Non-finite f32 samples map cleanly to 0 without panics.
    let bad_f32 = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0];
    let mut bad_pkt = [0u8; 2];
    let mut bad_out = [0.0_f32; 4];
    enc.encode_f32(&bad_f32, &mut bad_pkt).unwrap();
    dec.decode_f32(&bad_pkt, &mut bad_out).unwrap();
    assert!(bad_out.iter().all(|v| v.is_finite()));
}

#[test]
fn adversarial_packet_sweep_no_panics() {
    let mut dec = G722Decoder::new(G722Config::default());
    let mut out = [0i16; 512];
    let mut state = 0x1234_5678_9ABC_DEF0_u64;
    let mut pkt = [0u8; 256];
    for _ in 0..200 {
        for b in &mut pkt {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = (state >> 56) as u8;
        }
        let d = dec.decode_i16(&pkt, &mut out).unwrap();
        assert_eq!(d.samples_per_channel, 512);
    }
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn ffmpeg_g722_live_interop() {
    let has_ffmpeg = Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !has_ffmpeg {
        return;
    }

    let pid = std::process::id();
    let dir = std::env::temp_dir();
    let raw_in = TempFileGuard(dir.join(format!("voxr_g722_in_{pid}.s16le")));
    let ours_g722 = TempFileGuard(dir.join(format!("voxr_g722_ours_{pid}.g722")));
    let ff_g722 = TempFileGuard(dir.join(format!("voxr_g722_ff_{pid}.g722")));
    let ff_dec_raw = TempFileGuard(dir.join(format!("voxr_g722_ffdec_{pid}.s16le")));

    let pcm = sine_samples(3200, 440.0, 0.3);
    let mut raw_bytes = Vec::with_capacity(pcm.len() * 2);
    for &s in &pcm {
        raw_bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(&raw_in.0, &raw_bytes).unwrap();

    // Encode with G722Encoder -> decode with ffmpeg.
    let cfg = G722Config {
        mode: G722Mode::Mode1_64kbps,
        plc: false,
    };
    let mut enc = G722Encoder::new(cfg);
    let mut pkt = [0u8; 160];
    let mut ours_bytes = Vec::with_capacity(pcm.len() / 2);
    for frame in pcm.as_chunks::<320>().0 {
        enc.encode_i16(frame, &mut pkt).unwrap();
        ours_bytes.extend_from_slice(&pkt);
    }
    std::fs::write(&ours_g722.0, &ours_bytes).unwrap();

    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "g722",
            "-i",
            ours_g722.0.to_str().unwrap(),
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            ff_dec_raw.0.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let ff_dec_bytes = std::fs::read(&ff_dec_raw.0).unwrap();
    let ff_dec_pcm: Vec<i16> = ff_dec_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    let (snr_ours_to_ff, _) = best_snr_db(&pcm, &ff_dec_pcm, 320, 40);
    assert!(
        snr_ours_to_ff > 40.0,
        "G722Encoder -> ffmpeg SNR {snr_ours_to_ff:.2} dB <= 40 dB"
    );

    // Encode with ffmpeg -> decode with G722Decoder.
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            raw_in.0.to_str().unwrap(),
            "-f",
            "g722",
            ff_g722.0.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let ff_bytes = std::fs::read(&ff_g722.0).unwrap();
    assert_eq!(
        ours_bytes, ff_bytes,
        "G722Encoder bitstream differs from ffmpeg -f g722"
    );
    let mut dec = G722Decoder::new(cfg);
    let mut ours_dec_pcm = vec![0i16; ff_bytes.len() * 2];
    for (p, dst) in ff_bytes
        .as_chunks::<160>()
        .0
        .iter()
        .zip(ours_dec_pcm.as_chunks_mut::<320>().0.iter_mut())
    {
        dec.decode_i16(p, dst).unwrap();
    }
    let (snr_ff_to_ours, _) = best_snr_db(&pcm, &ours_dec_pcm, 320, 40);
    assert!(
        snr_ff_to_ours > 40.0,
        "ffmpeg -> G722Decoder SNR {snr_ff_to_ours:.2} dB <= 40 dB"
    );
}
