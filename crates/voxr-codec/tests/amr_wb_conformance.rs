use std::f32::consts::PI;
use std::io::Write;
use std::process::{Command, Stdio};

use voxr_codec::{
    AmrWbConfig, AmrWbDecoder, AmrWbEncoder, AmrWbMode, CodecId, Error, PacketDecoder,
    PacketEncoder,
};

const ALL_MODES: [AmrWbMode; 9] = [
    AmrWbMode::Wb660,
    AmrWbMode::Wb885,
    AmrWbMode::Wb1265,
    AmrWbMode::Wb1425,
    AmrWbMode::Wb1585,
    AmrWbMode::Wb1825,
    AmrWbMode::Wb1985,
    AmrWbMode::Wb2305,
    AmrWbMode::Wb2385,
];

const EXPECTED_FRAME_BYTES: [usize; 9] = [18, 24, 33, 37, 41, 47, 51, 59, 61];
const FRAME_SAMPLES: usize = 320;

fn make_wideband_speech_i16(frames: usize) -> Vec<i16> {
    let total = frames * FRAME_SAMPLES;
    let mut pcm = Vec::with_capacity(total);
    for n in 0..total {
        let t = n as f32 / 16_000.0;
        let f0 = 180.0 + 35.0 * (2.0 * PI * 3.0 * t).sin();
        let s = 0.40 * (2.0 * PI * f0 * t).sin()
            + 0.25 * (2.0 * PI * 2.0 * f0 * t).sin()
            + 0.15 * (2.0 * PI * 4.0 * f0 * t).sin()
            + 0.10 * (2.0 * PI * 9.0 * f0 * t).sin()
            + 0.06 * (2.0 * PI * 18.0 * f0 * t).sin();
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

fn ffmpeg_has_amrwb() -> bool {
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
    stdout.contains("amrwb")
}

#[test]
fn codec_info_and_frame_sizes() {
    let enc = AmrWbEncoder::new(AmrWbConfig::default());
    let dec = AmrWbDecoder::new();
    let ei = enc.info();
    let di = dec.info();

    assert_eq!(ei, di);
    assert_eq!(ei.id, CodecId::AmrWb);
    assert_eq!(ei.audio_sample_rate_hz, 16_000);
    assert_eq!(ei.rtp_clock_rate_hz, 16_000);
    assert_eq!(ei.channels, 1);
    assert_eq!(ei.default_ptime_ms, 20);
    assert_eq!(ei.min_frame_samples, FRAME_SAMPLES);
    assert_eq!(ei.max_frame_samples, FRAME_SAMPLES);
    assert_eq!(ei.max_packet_bytes, 61);
    assert_eq!(ei.algorithmic_delay_samples, 400);
    assert_eq!(ei.static_rtp_pt, None);

    let pcm = make_wideband_speech_i16(1);
    let mut pkt = [0u8; 61];
    for (&mode, &expected_bytes) in ALL_MODES.iter().zip(EXPECTED_FRAME_BYTES.iter()) {
        let mut e = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let out = e.encode_i16(&pcm, &mut pkt).unwrap();
        assert_eq!(out.bytes_written, expected_bytes, "mode {mode:?}");
        assert!(!out.is_dtx, "mode {mode:?}");
        assert_eq!(out.rtp_timestamp_delta, FRAME_SAMPLES as u32);
        assert_eq!((pkt[0] >> 3) & 0x0F, mode.frame_type());
        assert_ne!(pkt[0] & 0x04, 0, "Q bit must be set on encoded frame");
    }
}

#[test]
fn roundtrip_all_modes_i16_and_f32() {
    let pcm_i16 = make_wideband_speech_i16(30);
    let pcm_f32: Vec<f32> = pcm_i16.iter().map(|&s| s as f32 / 32_768.0).collect();

    let (i16_frames, _) = pcm_i16.as_chunks::<FRAME_SAMPLES>();
    let (f32_frames, _) = pcm_f32.as_chunks::<FRAME_SAMPLES>();

    for mode in ALL_MODES {
        let mut enc_i16 = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let mut dec_i16 = AmrWbDecoder::new();
        let mut pkt = [0u8; 61];
        let mut out_i16 = Vec::with_capacity(pcm_i16.len());

        for frame in i16_frames {
            let e = enc_i16.encode_i16(frame, &mut pkt).unwrap();
            let mut dec_buf = [0_i16; FRAME_SAMPLES];
            let d = dec_i16
                .decode_i16(&pkt[..e.bytes_written], &mut dec_buf)
                .unwrap();
            assert_eq!(d.samples_per_channel, FRAME_SAMPLES);
            assert!(!d.concealed);
            assert_eq!(d.rtp_timestamp_delta, FRAME_SAMPLES as u32);
            out_i16.extend_from_slice(&dec_buf);
        }

        let skip = 6 * FRAME_SAMPLES;
        let in_rms = rms(&pcm_i16[skip..]);
        let out_rms = rms(&out_i16[skip..]);
        assert!(
            out_rms > in_rms * 0.15,
            "mode {mode:?}: decoded RMS {out_rms} too low vs input {in_rms}"
        );
        let corr = best_lag_correlation(&pcm_i16[skip..], &out_i16[skip..], 240);
        assert!(
            corr > 0.2,
            "mode {mode:?}: expected positive lag correlation, got {corr}"
        );

        let mut enc_f32 = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let mut dec_f32 = AmrWbDecoder::new();
        let mut out_f32 = Vec::with_capacity(pcm_f32.len());
        for frame in f32_frames {
            let e = enc_f32.encode_f32(frame, &mut pkt).unwrap();
            let mut dec_buf = [0.0_f32; FRAME_SAMPLES];
            let d = dec_f32
                .decode_f32(&pkt[..e.bytes_written], &mut dec_buf)
                .unwrap();
            assert_eq!(d.samples_per_channel, FRAME_SAMPLES);
            assert!(!d.concealed);
            for &s in &dec_buf {
                assert!(s.is_finite(), "mode {mode:?}: non-finite decoded f32");
                out_f32.push((s * 32_768.0).clamp(-32_768.0, 32_767.0) as i16);
            }
        }
        let f32_rms = rms(&out_f32[skip..]);
        assert!(
            f32_rms > in_rms * 0.15,
            "mode {mode:?} f32: decoded RMS {f32_rms} too low"
        );
    }
}

#[test]
fn ffmpeg_amrwb_interop_representative_modes() {
    if !ffmpeg_has_amrwb() {
        eprintln!("skipping ffmpeg amrwb interop test: /usr/bin/ffmpeg lacks amrwb decoder");
        return;
    }

    let modes = [AmrWbMode::Wb660, AmrWbMode::Wb1265, AmrWbMode::Wb2385];
    let frames = 25usize;
    let pcm = make_wideband_speech_i16(frames);
    let (chunks, _) = pcm.as_chunks::<FRAME_SAMPLES>();

    for mode in modes {
        let mut enc = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let mut awb = Vec::with_capacity(9 + frames * 61);
        awb.extend_from_slice(b"#!AMR-WB\n");
        let mut pkt = [0u8; 61];
        for frame in chunks {
            let e = enc.encode_i16(frame, &mut pkt).unwrap();
            awb.extend_from_slice(&pkt[..e.bytes_written]);
        }

        let mut child = Command::new("/usr/bin/ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "amr",
                "-i",
                "pipe:0",
                "-f",
                "s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                "pipe:1",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn ffmpeg");

        child
            .stdin
            .as_mut()
            .unwrap()
            .write_all(&awb)
            .expect("write awb to ffmpeg");
        drop(child.stdin.take());

        let output = child.wait_with_output().expect("wait for ffmpeg");
        assert!(
            output.status.success(),
            "ffmpeg failed on {mode:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );

        let expected_bytes = frames * FRAME_SAMPLES * 2;
        assert_eq!(
            output.stdout.len(),
            expected_bytes,
            "mode {mode:?}: unexpected decoded byte count from ffmpeg"
        );

        let (sample_pairs, _) = output.stdout.as_chunks::<2>();
        let decoded: Vec<i16> = sample_pairs
            .iter()
            .map(|&pair| i16::from_le_bytes(pair))
            .collect();

        let skip = 5 * FRAME_SAMPLES;
        let dec_rms = rms(&decoded[skip..]);
        assert!(
            dec_rms > 200.0,
            "mode {mode:?}: ffmpeg decoded signal energy too low (rms={dec_rms})"
        );
        let corr = best_lag_correlation(&pcm[skip..], &decoded[skip..], 240);
        assert!(
            corr > 0.1,
            "mode {mode:?}: expected positive correlation with ffmpeg decode, got {corr}"
        );
    }
}

#[test]
fn mode_switching_mid_stream() {
    let sequence = [
        AmrWbMode::Wb660,
        AmrWbMode::Wb1265,
        AmrWbMode::Wb2385,
        AmrWbMode::Wb885,
    ];
    let pcm = make_wideband_speech_i16(sequence.len() * 4);
    let (chunks, _) = pcm.as_chunks::<FRAME_SAMPLES>();

    let mut enc = AmrWbEncoder::new(AmrWbConfig {
        mode: sequence[0],
        dtx: false,
    });
    let mut dec = AmrWbDecoder::new();
    let mut pkt = [0u8; 61];
    let mut out = [0_i16; FRAME_SAMPLES];

    for (i, frame) in chunks.iter().enumerate() {
        let mode = sequence[i / 4];
        enc.set_mode(mode);
        let e = enc.encode_i16(frame, &mut pkt).unwrap();
        assert_eq!((pkt[0] >> 3) & 0x0F, mode.frame_type());
        let d = dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();
        assert_eq!(d.samples_per_channel, FRAME_SAMPLES);
        assert!(!d.concealed);
    }
}

#[test]
fn sid_speech_lost_no_data_q0_and_plc() {
    let mut dec = AmrWbDecoder::new();
    let mut out = [0_i16; FRAME_SAMPLES];
    let mut out_f32 = [0.0_f32; FRAME_SAMPLES];

    // Warm decoder with one speech frame.
    let pcm = make_wideband_speech_i16(2);
    let mut enc = AmrWbEncoder::new(AmrWbConfig {
        mode: AmrWbMode::Wb1265,
        dtx: false,
    });
    let mut pkt = [0u8; 61];
    let e = enc.encode_i16(&pcm[..FRAME_SAMPLES], &mut pkt).unwrap();
    dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();

    // FT=9 SID (header + 5 payload bytes).
    let sid_pkt = [(9u8 << 3) | 0x04, 0x10, 0x20, 0x30, 0x40, 0x50];
    let d_sid = dec.decode_i16(&sid_pkt, &mut out).unwrap();
    assert_eq!(d_sid.samples_per_channel, FRAME_SAMPLES);
    assert!(d_sid.concealed);

    // FT=14 SPEECH_LOST (0 payload bytes).
    let lost_pkt = [(14u8 << 3) | 0x04];
    let d_lost = dec.decode_i16(&lost_pkt, &mut out).unwrap();
    assert_eq!(d_lost.samples_per_channel, FRAME_SAMPLES);
    assert!(d_lost.concealed);

    // FT=15 NO_DATA (0 payload bytes).
    let nodata_pkt = [(15u8 << 3) | 0x04];
    let d_nodata = dec.decode_i16(&nodata_pkt, &mut out).unwrap();
    assert_eq!(d_nodata.samples_per_channel, FRAME_SAMPLES);
    assert!(d_nodata.concealed);

    // Q=0 bad quality indicator on a WB1265 frame.
    let mut bad_pkt = pkt[..e.bytes_written].to_vec();
    bad_pkt[0] &= !0x04;
    let d_bad = dec.decode_i16(&bad_pkt, &mut out).unwrap();
    assert_eq!(d_bad.samples_per_channel, FRAME_SAMPLES);
    assert!(d_bad.concealed);

    // Explicit PLC calls (i16 and f32).
    let plc_i16 = dec.decode_lost_i16(FRAME_SAMPLES, &mut out).unwrap();
    assert_eq!(plc_i16.samples_per_channel, FRAME_SAMPLES);
    assert!(plc_i16.concealed);
    let plc_f32 = dec.decode_lost_f32(FRAME_SAMPLES, &mut out_f32).unwrap();
    assert_eq!(plc_f32.samples_per_channel, FRAME_SAMPLES);
    assert!(plc_f32.concealed);
    assert!(out_f32.iter().all(|v| v.is_finite()));

    // Empty packet triggers concealment.
    let d_empty = dec.decode_i16(&[], &mut out).unwrap();
    assert!(d_empty.concealed);
}

#[test]
fn dtx_emits_sid_and_no_data_on_silence() {
    let speech = make_wideband_speech_i16(4);
    let silence = [0_i16; FRAME_SAMPLES];
    let mut enc = AmrWbEncoder::new(AmrWbConfig {
        mode: AmrWbMode::Wb1265,
        dtx: true,
    });
    let mut pkt = [0u8; 61];

    let (chunks, _) = speech.as_chunks::<FRAME_SAMPLES>();
    for frame in chunks {
        let _ = enc.encode_i16(frame, &mut pkt).unwrap();
    }

    let mut saw_sid = false;
    let mut saw_no_data = false;
    for _ in 0..30 {
        let out = enc.encode_i16(&silence, &mut pkt).unwrap();
        let ft = (pkt[0] >> 3) & 0x0F;
        if ft == 9 {
            assert!(out.is_dtx);
            assert_eq!(out.bytes_written, 6);
            saw_sid = true;
        } else if ft == 15 {
            assert!(out.is_dtx);
            assert_eq!(out.bytes_written, 1);
            saw_no_data = true;
        }
    }
    assert!(saw_sid, "expected DTX to emit at least one SID frame");
    assert!(
        saw_no_data,
        "expected DTX to emit at least one NO_DATA frame"
    );
}

#[test]
fn buffer_too_small_atomicity_and_reset_determinism() {
    let pcm = make_wideband_speech_i16(2);
    let (chunks, _) = pcm.as_chunks::<FRAME_SAMPLES>();

    let mut enc_a = AmrWbEncoder::new(AmrWbConfig {
        mode: AmrWbMode::Wb2385,
        dtx: false,
    });
    let mut enc_b = AmrWbEncoder::new(AmrWbConfig {
        mode: AmrWbMode::Wb2385,
        dtx: false,
    });

    let mut tiny = [0u8; 10];
    let err = enc_a.encode_i16(&chunks[0], &mut tiny).unwrap_err();
    assert!(matches!(err, Error::BufferTooSmall { .. }));

    let mut pkt_a = [0u8; 61];
    let mut pkt_b = [0u8; 61];
    let ea = enc_a.encode_i16(&chunks[0], &mut pkt_a).unwrap();
    let eb = enc_b.encode_i16(&chunks[0], &mut pkt_b).unwrap();
    assert_eq!(ea.bytes_written, eb.bytes_written);
    assert_eq!(&pkt_a[..ea.bytes_written], &pkt_b[..eb.bytes_written]);

    enc_a.reset();
    let mut pkt_reset = [0u8; 61];
    let er = enc_a.encode_i16(&chunks[0], &mut pkt_reset).unwrap();
    assert_eq!(er.bytes_written, eb.bytes_written);
    assert_eq!(&pkt_reset[..er.bytes_written], &pkt_b[..eb.bytes_written]);

    // Decoder BufferTooSmall atomicity.
    let mut dec_a = AmrWbDecoder::new();
    let mut dec_b = AmrWbDecoder::new();
    let mut tiny_pcm = [0_i16; 16];
    let derr = dec_a
        .decode_i16(&pkt_a[..ea.bytes_written], &mut tiny_pcm)
        .unwrap_err();
    assert!(matches!(derr, Error::BufferTooSmall { .. }));

    let mut out_a = [0_i16; FRAME_SAMPLES];
    let mut out_b = [0_i16; FRAME_SAMPLES];
    dec_a
        .decode_i16(&pkt_a[..ea.bytes_written], &mut out_a)
        .unwrap();
    dec_b
        .decode_i16(&pkt_a[..ea.bytes_written], &mut out_b)
        .unwrap();
    assert_eq!(out_a, out_b);
}

#[test]
fn non_finite_f32_and_adversarial_packets() {
    let mut enc = AmrWbEncoder::new(AmrWbConfig::default());
    let mut pkt = [0u8; 61];
    let mut bad_f32 = [0.0_f32; FRAME_SAMPLES];
    bad_f32[0] = f32::NAN;
    bad_f32[1] = f32::INFINITY;
    bad_f32[2] = f32::NEG_INFINITY;
    let e = enc.encode_f32(&bad_f32, &mut pkt).unwrap();
    assert!(e.bytes_written > 0);

    let mut dec = AmrWbDecoder::new();
    let mut out = [0_i16; FRAME_SAMPLES];
    let mut state: u32 = 0x9E37_79B9;
    let mut buf = [0u8; 64];
    for len in 0..=64 {
        for b in buf.iter_mut().take(len) {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (state >> 24) as u8;
        }
        let _ = dec.decode_i16(&buf[..len], &mut out);
    }
}
