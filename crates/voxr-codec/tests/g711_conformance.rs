use core::f32::consts::PI;

use voxr_codec::g711::{
    ALAW_TO_PCM16, G711Config, PcmaDecoder, PcmaEncoder, PcmuDecoder, PcmuEncoder, ULAW_TO_PCM16,
    alaw_to_linear, linear_to_alaw, linear_to_ulaw, ulaw_to_linear,
};
use voxr_codec::{CodecId, Error, PacketDecoder, PacketEncoder};

#[test]
fn alaw_anchor_points_and_table_invertibility() {
    assert_eq!(linear_to_alaw(0), 0xD5);
    assert_eq!(linear_to_alaw(7), 0xD5);
    assert_eq!(linear_to_alaw(-1), 0x55);
    assert_eq!(linear_to_alaw(-8), 0x55);
    assert_eq!(linear_to_alaw(i16::MAX), 0xAA);
    assert_eq!(linear_to_alaw(i16::MIN), 0x2A);

    for code in 0u8..=255 {
        let pcm = alaw_to_linear(code);
        assert_eq!(pcm, ALAW_TO_PCM16[code as usize]);
        assert_eq!(
            linear_to_alaw(pcm),
            code,
            "A-law code 0x{code:02X} did not roundtrip via {pcm}"
        );
    }
}

#[test]
fn ulaw_anchor_points_and_table_invertibility() {
    assert_eq!(linear_to_ulaw(0), 0xFF);
    assert_eq!(linear_to_ulaw(-1), 0x7F);
    assert_eq!(linear_to_ulaw(i16::MAX), 0x80);
    assert_eq!(linear_to_ulaw(i16::MIN), 0x00);

    for code in 0u8..=255 {
        let pcm = ulaw_to_linear(code);
        assert_eq!(pcm, ULAW_TO_PCM16[code as usize]);
        let reencoded = linear_to_ulaw(pcm);
        if code == 0x7F {
            // -0 and +0 both decode to 0 and re-encode to +0 (0xFF).
            assert_eq!(reencoded, 0xFF);
        } else {
            assert_eq!(
                reencoded, code,
                "mu-law code 0x{code:02X} did not roundtrip via {pcm}"
            );
        }
    }
}

#[test]
fn exhaustive_i16_sweep_monotonic_roundtrip() {
    let mut prev_alaw = alaw_to_linear(linear_to_alaw(i16::MIN));
    let mut prev_ulaw = ulaw_to_linear(linear_to_ulaw(i16::MIN));

    for s in i16::MIN..=i16::MAX {
        let a_dec = alaw_to_linear(linear_to_alaw(s));
        let u_dec = ulaw_to_linear(linear_to_ulaw(s));
        assert!(
            a_dec >= prev_alaw,
            "A-law non-monotonic at {s}: {prev_alaw} -> {a_dec}"
        );
        assert!(
            u_dec >= prev_ulaw,
            "mu-law non-monotonic at {s}: {prev_ulaw} -> {u_dec}"
        );
        prev_alaw = a_dec;
        prev_ulaw = u_dec;
    }
}

#[test]
fn codec_info_and_rtp_payload_types() {
    let ue = PcmuEncoder::new();
    let ae = PcmaEncoder::new();
    let ud_plc = PcmuDecoder::new(G711Config { plc: true });
    let ud_no_plc = PcmuDecoder::new(G711Config { plc: false });
    let ad_plc = PcmaDecoder::new(G711Config { plc: true });
    let ad_no_plc = PcmaDecoder::new(G711Config { plc: false });

    assert_eq!(ue.info().id, CodecId::Pcmu);
    assert_eq!(ue.info().static_rtp_pt, Some(0));
    assert_eq!(ue.info().algorithmic_delay_samples, 0);
    assert_eq!(ud_plc.info().algorithmic_delay_samples, 30);
    assert_eq!(ud_no_plc.info().algorithmic_delay_samples, 0);

    assert_eq!(ae.info().id, CodecId::Pcma);
    assert_eq!(ae.info().static_rtp_pt, Some(8));
    assert_eq!(ae.info().algorithmic_delay_samples, 0);
    assert_eq!(ad_plc.info().algorithmic_delay_samples, 30);
    assert_eq!(ad_no_plc.info().algorithmic_delay_samples, 0);

    for info in [
        ue.info(),
        ae.info(),
        ud_plc.info(),
        ud_no_plc.info(),
        ad_plc.info(),
        ad_no_plc.info(),
    ] {
        assert_eq!(info.audio_sample_rate_hz, 8_000);
        assert_eq!(info.rtp_clock_rate_hz, 8_000);
        assert_eq!(info.channels, 1);
        assert_eq!(info.default_ptime_ms, 20);
        assert_eq!(info.min_frame_samples, 1);
        assert_eq!(info.max_frame_samples, 960);
        assert_eq!(info.max_packet_bytes, 960);
    }
}

fn sine_frame(start: usize, len: usize, freq_hz: f32, amp: f32) -> Vec<i16> {
    (0..len)
        .map(|i| {
            let t = (start + i) as f32 / 8_000.0;
            (amp * (2.0 * PI * freq_hz * t).sin() * 32_767.0) as i16
        })
        .collect()
}

fn rms_i16(samples: &[i16]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

#[test]
fn appendix_i_plc_attenuation_silence_and_recovery() {
    let mut enc = PcmuEncoder::new();
    let mut dec = PcmuDecoder::new(G711Config { plc: true });
    let mut pkt = [0u8; 160];
    let mut out = [0i16; 160];

    // Warm up with 4 frames (80 ms) of 100 Hz periodic sine (pitch = 80 samples).
    for frame in 0..4 {
        let pcm = sine_frame(frame * 160, 160, 100.0, 0.5);
        enc.encode_i16(&pcm, &mut pkt).unwrap();
        dec.decode_i16(&pkt, &mut out).unwrap();
    }
    let good_rms = rms_i16(&out);
    assert!(
        good_rms > 5_000.0,
        "expected voiced signal RMS, got {good_rms}"
    );

    // First 80 samples (0-10 ms): repeated pitch with no attenuation.
    let mut hold = [0i16; 80];
    let res = dec.decode_lost_i16(80, &mut hold).unwrap();
    assert!(res.concealed);
    let hold_rms = rms_i16(&hold);
    assert!(
        hold_rms > good_rms * 0.6,
        "hold RMS {hold_rms} unexpectedly low vs good RMS {good_rms}"
    );

    // Next 400 samples (10-60 ms): monotonically fading toward silence.
    let mut fade1 = [0i16; 160];
    let mut fade2 = [0i16; 160];
    let mut fade3 = [0i16; 80];
    dec.decode_lost_i16(160, &mut fade1).unwrap();
    dec.decode_lost_i16(160, &mut fade2).unwrap();
    dec.decode_lost_i16(80, &mut fade3).unwrap();
    assert!(rms_i16(&fade1) > rms_i16(&fade2));
    assert!(rms_i16(&fade2) > rms_i16(&fade3));

    // Past 480 samples (> 60 ms): exact silence.
    let mut silent = [1i16; 160];
    dec.decode_lost_i16(160, &mut silent).unwrap();
    assert!(
        silent.iter().all(|&s| s == 0),
        "expected silence past 60 ms of loss"
    );

    // Recovery into good frame should stay finite and return non-concealed output.
    let pcm = sine_frame(4 * 160, 160, 100.0, 0.5);
    enc.encode_i16(&pcm, &mut pkt).unwrap();
    let rec = dec.decode_i16(&pkt, &mut out).unwrap();
    assert!(!rec.concealed);
    assert!(rms_i16(&out) > 1_000.0);

    // Reset clears history cleanly so subsequent PLC emits silence.
    dec.reset();
    let mut after_reset = [123i16; 160];
    dec.decode_lost_i16(160, &mut after_reset).unwrap();
    assert!(after_reset.iter().all(|&s| s == 0));
}

#[test]
fn buffer_too_small_preserves_decoder_state() {
    let mut enc = PcmaEncoder::new();
    let mut dec_a = PcmaDecoder::new(G711Config { plc: true });
    let mut dec_b = PcmaDecoder::new(G711Config { plc: true });
    let mut pkt = [0u8; 160];
    let mut out_a = [0i16; 160];
    let mut out_b = [0i16; 160];

    let pcm = sine_frame(0, 160, 150.0, 0.4);
    enc.encode_i16(&pcm, &mut pkt).unwrap();
    dec_a.decode_i16(&pkt, &mut out_a).unwrap();
    dec_b.decode_i16(&pkt, &mut out_b).unwrap();

    // Failing decode_i16 and decode_lost_i16 on dec_a must leave its state identical to dec_b.
    let mut tiny = [0i16; 10];
    assert!(matches!(
        dec_a.decode_i16(&pkt, &mut tiny),
        Err(Error::BufferTooSmall {
            needed: 160,
            provided: 10
        })
    ));
    assert!(matches!(
        dec_a.decode_lost_i16(80, &mut tiny),
        Err(Error::BufferTooSmall {
            needed: 80,
            provided: 10
        })
    ));

    dec_a.decode_lost_i16(160, &mut out_a).unwrap();
    dec_b.decode_lost_i16(160, &mut out_b).unwrap();
    assert_eq!(out_a, out_b);
}

#[test]
fn f32_non_finite_and_malformed_packets() {
    let mut ue = PcmuEncoder::new();
    let mut ae = PcmaEncoder::new();
    let mut ud = PcmuDecoder::new(G711Config { plc: false });
    let mut ad = PcmaDecoder::new(G711Config { plc: false });

    let bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 10.0, -10.0];
    let mut pkt = [0u8; 5];
    ue.encode_f32(&bad, &mut pkt).unwrap();
    assert_eq!(&pkt[..3], &[0xFF, 0xFF, 0xFF]);

    ae.encode_f32(&bad, &mut pkt).unwrap();
    assert_eq!(&pkt[..3], &[0xD5, 0xD5, 0xD5]);

    let mut out = [0i16; 961];
    assert!(matches!(
        ud.decode_i16(&[], &mut out),
        Err(Error::InvalidPacket { .. })
    ));
    assert!(matches!(
        ad.decode_i16(&[0u8; 961], &mut out),
        Err(Error::InvalidPacket { .. })
    ));
    assert!(matches!(
        ue.encode_i16(&[], &mut pkt),
        Err(Error::InvalidFrameSize { .. })
    ));
    assert!(matches!(
        ae.encode_i16(&[0i16; 961], &mut [0u8; 961]),
        Err(Error::InvalidFrameSize { .. })
    ));
}
