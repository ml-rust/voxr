use std::f32::consts::TAU;

use voxr_codec::opus::{
    OpusApplication, OpusBandwidth, OpusConfig, OpusDecoder, OpusEncoder, OpusMode, OpusSignal,
    OpusToc, opus_packet_has_lbrr,
};
use voxr_codec::{CodecId, Error, PacketDecoder, PacketEncoder};

fn best_aligned_snr_db(reference: &[f32], decoded: &[f32], skip: usize, max_lag: usize) -> f64 {
    let mut best = f64::NEG_INFINITY;
    let compare_len = reference
        .len()
        .min(decoded.len())
        .saturating_sub(skip + max_lag);
    for lag in 0..=max_lag {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for i in 0..compare_len {
            let r = f64::from(reference[skip + i]);
            let d = f64::from(decoded[skip + i + lag]);
            sig += r * r;
            let diff = r - d;
            err += diff * diff;
        }
        if sig > 1e-9 && err > 1e-18 {
            let snr = 10.0 * (sig / err).log10();
            if snr > best {
                best = snr;
            }
        }
    }
    best
}

fn generate_multitone_f32(sample_rate_hz: u32, samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / sample_rate_hz as f32;
            0.35 * (TAU * 440.0 * t).sin()
                + 0.2 * (TAU * 880.0 * t).sin()
                + 0.1 * (TAU * 1320.0 * t).sin()
        })
        .collect()
}

fn generate_speech_like_i16(sample_rate_hz: u32, samples: usize) -> Vec<i16> {
    (0..samples)
        .map(|i| {
            let t = i as f32 / sample_rate_hz as f32;
            // Pitch-modulated voiced harmonic envelope resembling speech cadence.
            let f0 = 140.0 + 35.0 * (TAU * 2.5 * t).sin();
            let env = 0.55 + 0.45 * (TAU * 4.0 * t).sin().max(0.0);
            let s = 0.4 * (TAU * f0 * t).sin()
                + 0.25 * (TAU * 2.0 * f0 * t).sin()
                + 0.15 * (TAU * 3.0 * f0 * t).sin()
                + 0.08 * (TAU * 5.0 * f0 * t).sin();
            (s * env * 28_000.0).clamp(-32_768.0, 32_767.0) as i16
        })
        .collect()
}

#[test]
fn codec_info_and_rtp_clock_all_rates_and_channels() {
    for sample_rate_hz in [8_000u32, 12_000, 16_000, 24_000, 48_000] {
        for channels in [1u8, 2] {
            let cfg = OpusConfig {
                sample_rate_hz,
                channels,
                ..OpusConfig::default()
            };
            let mut enc = OpusEncoder::new(cfg).unwrap();
            let mut dec = OpusDecoder::new(cfg).unwrap();
            let enc_info = enc.info();
            let dec_info = dec.info();

            assert_eq!(enc_info.id, CodecId::Opus);
            assert_eq!(dec_info.id, CodecId::Opus);
            assert_eq!(enc_info.audio_sample_rate_hz, sample_rate_hz);
            assert_eq!(dec_info.audio_sample_rate_hz, sample_rate_hz);
            assert_eq!(enc_info.rtp_clock_rate_hz, 48_000);
            assert_eq!(dec_info.rtp_clock_rate_hz, 48_000);
            assert_eq!(enc_info.channels, channels);
            assert_eq!(dec_info.channels, channels);
            assert_eq!(enc_info.static_rtp_pt, None);
            assert_eq!(dec_info.static_rtp_pt, None);
            assert!(enc_info.algorithmic_delay_samples > 0);
            assert_eq!(enc_info.min_frame_samples, sample_rate_hz as usize / 400);

            let frame_samples = sample_rate_hz as usize / 50; // 20 ms
            let pcm = vec![0i16; frame_samples * usize::from(channels)];
            let mut pkt = [0u8; 1276];
            let mut out = vec![0i16; frame_samples * usize::from(channels)];

            let enc_out = enc.encode_i16(&pcm, &mut pkt).unwrap();
            assert_eq!(enc_out.rtp_timestamp_delta, 960);
            assert!(enc_out.bytes_written >= 1);

            let dec_out = dec
                .decode_i16(&pkt[..enc_out.bytes_written], &mut out)
                .unwrap();
            assert_eq!(dec_out.samples_per_channel, frame_samples);
            assert_eq!(dec_out.rtp_timestamp_delta, 960);
            assert!(!dec_out.concealed);
        }
    }
}

#[test]
fn roundtrip_snr_voip_and_audio_i16_and_f32() {
    let sample_rate_hz = 48_000u32;
    let frame_samples = 960usize; // 20 ms
    let num_frames = 30usize;
    let total_samples = frame_samples * num_frames;
    let input_f32 = generate_multitone_f32(sample_rate_hz, total_samples);
    let input_i16: Vec<i16> = input_f32
        .iter()
        .map(|&x| (x * 32_767.0).clamp(-32_768.0, 32_767.0) as i16)
        .collect();

    let cases = [
        (OpusApplication::Voip, 24_000u32, 6.0f64),
        (OpusApplication::Audio, 64_000u32, 12.0f64),
    ];

    for (application, bitrate_bps, min_snr_db) in cases {
        let cfg = OpusConfig {
            sample_rate_hz,
            channels: 1,
            application,
            bitrate_bps,
            complexity: 9,
            ..OpusConfig::default()
        };
        let mut enc_f32 = OpusEncoder::new(cfg).unwrap();
        let mut dec_f32 = OpusDecoder::new(cfg).unwrap();
        let mut enc_i16 = OpusEncoder::new(cfg).unwrap();
        let mut dec_i16 = OpusDecoder::new(cfg).unwrap();

        let mut decoded_f32 = Vec::with_capacity(total_samples);
        let mut decoded_i16_as_f32 = Vec::with_capacity(total_samples);
        let mut pkt = [0u8; 1276];
        let mut out_f32 = [0.0f32; 960];
        let mut out_i16 = [0i16; 960];

        for frame_idx in 0..num_frames {
            let start = frame_idx * frame_samples;
            let end = start + frame_samples;

            let e_f32 = enc_f32
                .encode_f32(&input_f32[start..end], &mut pkt)
                .unwrap();
            let d_f32 = dec_f32
                .decode_f32(&pkt[..e_f32.bytes_written], &mut out_f32)
                .unwrap();
            assert_eq!(d_f32.samples_per_channel, frame_samples);
            decoded_f32.extend_from_slice(&out_f32);

            let e_i16 = enc_i16
                .encode_i16(&input_i16[start..end], &mut pkt)
                .unwrap();
            let d_i16 = dec_i16
                .decode_i16(&pkt[..e_i16.bytes_written], &mut out_i16)
                .unwrap();
            assert_eq!(d_i16.samples_per_channel, frame_samples);
            for &s in &out_i16 {
                decoded_i16_as_f32.push(f32::from(s) / 32_768.0);
            }
        }

        let snr_f32 = best_aligned_snr_db(&input_f32, &decoded_f32, 4 * frame_samples, 960);
        let snr_i16 = best_aligned_snr_db(&input_f32, &decoded_i16_as_f32, 4 * frame_samples, 960);
        assert!(
            snr_f32 >= min_snr_db,
            "f32 SNR too low for {application:?} @ {bitrate_bps}: {snr_f32:.2} dB < {min_snr_db}"
        );
        assert!(
            snr_i16 >= min_snr_db,
            "i16 SNR too low for {application:?} @ {bitrate_bps}: {snr_i16:.2} dB < {min_snr_db}"
        );
    }
}

#[test]
fn toc_parse_modes_codes_and_rejections() {
    // Code 0: SILK NB 20 ms mono (config 1 => 0x08).
    let t = OpusToc::parse(&[0x08, 0xAA, 0xBB]).unwrap();
    assert_eq!(t.mode, OpusMode::SilkOnly);
    assert_eq!(t.bandwidth, OpusBandwidth::Narrowband);
    assert_eq!(t.frame_duration_us, 20_000);
    assert!(!t.stereo);
    assert_eq!(t.frame_count, 1);
    assert_eq!(t.total_duration_us(), 20_000);
    assert_eq!(t.samples_at_rate(48_000), 960);

    // Code 0: Hybrid FB 10 ms stereo (config 14 => (14 << 3) | 0x04 = 0x74).
    let t = OpusToc::parse(&[0x74, 0x01]).unwrap();
    assert_eq!(t.mode, OpusMode::Hybrid);
    assert_eq!(t.bandwidth, OpusBandwidth::Fullband);
    assert_eq!(t.frame_duration_us, 10_000);
    assert!(t.stereo);
    assert_eq!(t.frame_count, 1);
    assert_eq!(t.samples_at_rate(48_000), 480);

    // Code 1: CELT FB 2.5 ms mono, 2 equal frames (config 28 => 0xE0 | 1 = 0xE1).
    let t = OpusToc::parse(&[0xE1, 0x11, 0x22, 0x33, 0x44]).unwrap();
    assert_eq!(t.mode, OpusMode::CeltOnly);
    assert_eq!(t.bandwidth, OpusBandwidth::Fullband);
    assert_eq!(t.frame_duration_us, 2_500);
    assert_eq!(t.frame_count, 2);
    assert_eq!(t.samples_at_rate(48_000), 240);
    // Code 1 with odd payload length must fail.
    assert!(matches!(
        OpusToc::parse(&[0xE1, 0x11, 0x22, 0x33]),
        Err(Error::InvalidPacket { .. })
    ));

    // Code 2: SILK WB 20 ms mono, 2 variable frames (config 9 => 0x48 | 2 = 0x4A).
    let t = OpusToc::parse(&[0x4A, 2, 0xAA, 0xBB, 0xCC]).unwrap();
    assert_eq!(t.mode, OpusMode::SilkOnly);
    assert_eq!(t.bandwidth, OpusBandwidth::Wideband);
    assert_eq!(t.frame_count, 2);
    // Code 2 truncated first frame must fail.
    assert!(matches!(
        OpusToc::parse(&[0x4A, 5, 0xAA, 0xBB]),
        Err(Error::InvalidPacket { .. })
    ));

    // Code 3 CBR: CELT NB 2.5 ms, 48 frames (120 ms max) with 1 byte per frame.
    let mut pkt = vec![0x83, 48];
    pkt.extend(core::iter::repeat_n(0x55u8, 48));
    let t = OpusToc::parse(&pkt).unwrap();
    assert_eq!(t.mode, OpusMode::CeltOnly);
    assert_eq!(t.bandwidth, OpusBandwidth::Narrowband);
    assert_eq!(t.frame_duration_us, 2_500);
    assert_eq!(t.frame_count, 48);
    assert_eq!(t.total_duration_us(), 120_000);

    // Code 3 exceeding 120 ms (SILK 60 ms * 3 = 180 ms) must fail.
    assert!(matches!(
        OpusToc::parse(&[0x1B, 3, 0x01, 0x02, 0x03]),
        Err(Error::InvalidPacket { .. })
    ));
    // Code 3 with 0 frames must fail.
    assert!(matches!(
        OpusToc::parse(&[0x0B, 0]),
        Err(Error::InvalidPacket { .. })
    ));
    // Empty packet must fail.
    assert!(matches!(
        OpusToc::parse(&[]),
        Err(Error::InvalidPacket { .. })
    ));
    // Code 2 ToC-only (missing first-frame length byte) must fail.
    assert!(matches!(
        OpusToc::parse(&[0x0A]),
        Err(Error::InvalidPacket { .. })
    ));
    // Code 3 ToC-only must fail.
    assert!(matches!(
        OpusToc::parse(&[0x0B]),
        Err(Error::InvalidPacket { .. })
    ));
}

#[test]
fn inband_fec_lbrr_recovery_and_peek() {
    let cfg = OpusConfig {
        sample_rate_hz: 16_000,
        channels: 1,
        application: OpusApplication::Voip,
        bitrate_bps: 28_000,
        complexity: 9,
        use_inband_fec: true,
        packet_loss_perc: 15,
        signal: OpusSignal::Voice,
        ..OpusConfig::default()
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut dec = OpusDecoder::new(cfg).unwrap();

    let frame_samples = 320usize; // 20 ms @ 16 kHz
    let total_frames = 25usize;
    let pcm = generate_speech_like_i16(16_000, frame_samples * total_frames);

    let mut packets: Vec<Vec<u8>> = Vec::with_capacity(total_frames);
    let mut buf = [0u8; 1276];
    for i in 0..total_frames {
        let out = enc
            .encode_i16(&pcm[i * frame_samples..(i + 1) * frame_samples], &mut buf)
            .unwrap();
        packets.push(buf[..out.bytes_written].to_vec());
    }

    assert!(
        packets
            .iter()
            .any(|p| opus_packet_has_lbrr(p).unwrap_or(false)),
        "expected at least one SILK packet to carry LBRR FEC flag"
    );
    // Empty / 1-byte / CELT-only must report Ok(false).
    assert!(!opus_packet_has_lbrr(&[]).unwrap());
    assert!(!opus_packet_has_lbrr(&[0x08]).unwrap());
    assert!(!opus_packet_has_lbrr(&[0xF8, 0xAA, 0xBB]).unwrap());

    let mut out_i16 = [0i16; 320];
    let drop_idx = 12usize;
    for (i, pkt) in packets.iter().enumerate() {
        if i == drop_idx {
            continue;
        }
        if i == drop_idx + 1 {
            let fec = dec
                .decode_fec_i16(pkt, frame_samples, &mut out_i16)
                .unwrap();
            assert_eq!(fec.samples_per_channel, frame_samples);
            assert!(!fec.concealed);
            assert_eq!(fec.rtp_timestamp_delta, 960);
        }
        let d = dec.decode_i16(pkt, &mut out_i16).unwrap();
        assert_eq!(d.samples_per_channel, frame_samples);
    }
}

#[test]
fn dtx_emits_single_byte_toc_and_decodes_smoothly() {
    let cfg = OpusConfig {
        sample_rate_hz: 48_000,
        channels: 1,
        application: OpusApplication::Voip,
        bitrate_bps: 24_000,
        complexity: 9,
        dtx: true,
        ..OpusConfig::default()
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut dec = OpusDecoder::new(cfg).unwrap();

    let silence = [0i16; 960];
    let mut pkt = [0u8; 1276];
    let mut out = [0i16; 960];
    let mut saw_dtx = false;

    for _ in 0..30 {
        let e = enc.encode_i16(&silence, &mut pkt).unwrap();
        if e.is_dtx {
            assert_eq!(e.bytes_written, 1);
            saw_dtx = true;
        }
        let d = dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();
        assert_eq!(d.samples_per_channel, 960);
        if e.bytes_written == 1 {
            assert!(d.concealed);
        }
    }
    assert!(
        saw_dtx,
        "expected DTX to emit 1-byte ToC-only packet on silence"
    );
}

#[test]
fn plc_validation_atomicity_nonfinite_and_adversarial_packets() {
    let cfg = OpusConfig {
        sample_rate_hz: 48_000,
        channels: 1,
        max_decode_frame_ms: 20,
        ..OpusConfig::default()
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut dec = OpusDecoder::new(cfg).unwrap();

    // Non-2.5ms multiple rejected on encode and decode_lost.
    let bad_pcm = [0i16; 961];
    let mut pkt = [0u8; 1276];
    assert!(matches!(
        enc.encode_i16(&bad_pcm, &mut pkt),
        Err(Error::InvalidFrameSize { .. })
    ));

    let mut out = [0i16; 960];
    assert!(matches!(
        dec.decode_lost_i16(123, &mut out),
        Err(Error::InvalidFrameSize { .. })
    ));
    assert!(matches!(
        dec.decode_lost_i16(0, &mut out),
        Err(Error::InvalidFrameSize { .. })
    ));

    // Encode buffer < 2 rejected with BufferTooSmall.
    let good_pcm = [100i16; 960];
    let mut tiny_pkt = [0u8; 1];
    assert_eq!(
        enc.encode_i16(&good_pcm, &mut tiny_pkt),
        Err(Error::BufferTooSmall {
            needed: 2,
            provided: 1
        })
    );

    // Valid encode + decode BufferTooSmall must leave decoder state unchanged.
    let e = enc.encode_i16(&good_pcm, &mut pkt).unwrap();
    let mut tiny_out = [0i16; 10];
    assert_eq!(
        dec.decode_i16(&pkt[..e.bytes_written], &mut tiny_out),
        Err(Error::BufferTooSmall {
            needed: 960,
            provided: 10
        })
    );
    assert_eq!(dec.final_range(), 0);
    let ok = dec.decode_i16(&pkt[..e.bytes_written], &mut out).unwrap();
    assert_eq!(ok.samples_per_channel, 960);

    // PLC succeeds on valid 20 ms frame.
    let plc = dec.decode_lost_i16(960, &mut out).unwrap();
    assert_eq!(plc.samples_per_channel, 960);
    assert!(plc.concealed);
    assert_eq!(plc.rtp_timestamp_delta, 960);

    // Non-finite f32 input does not panic and decodes to finite samples.
    let mut nan_pcm = [0.0f32; 960];
    nan_pcm[0] = f32::NAN;
    nan_pcm[1] = f32::INFINITY;
    nan_pcm[2] = f32::NEG_INFINITY;
    let e_nan = enc.encode_f32(&nan_pcm, &mut pkt).unwrap();
    let mut out_f32 = [0.0f32; 960];
    let d_nan = dec
        .decode_f32(&pkt[..e_nan.bytes_written], &mut out_f32)
        .unwrap();
    assert_eq!(d_nan.samples_per_channel, 960);
    assert!(out_f32.iter().all(|x| x.is_finite()));

    // Adversarial random-byte packet sweep must never panic.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut adv = [0u8; 64];
    for len in 0..=adv.len() {
        for _ in 0..8 {
            for b in &mut adv[..len] {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (seed >> 33) as u8;
            }
            let _ = OpusToc::parse(&adv[..len]);
            let _ = opus_packet_has_lbrr(&adv[..len]);
            let _ = dec.decode_i16(&adv[..len], &mut out);
        }
    }
}
