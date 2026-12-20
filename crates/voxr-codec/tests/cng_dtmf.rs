use voxr_codec::cng::{CnPayload, CngAnalyzer, CngGenerator, MAX_CN_ORDER};
use voxr_codec::rtp::DtmfEvent;
use voxr_codec::{CodecId, Error};

#[test]
fn cn_payload_parse_encode_roundtrip_and_limits() {
    let mut raw = [0u8; 13];
    raw[0] = 0x80 | 55; // reserved bit 7 set, level = 55 -dBov
    for (i, slot) in raw[1..].iter_mut().enumerate() {
        *slot = (i as i8 * 8 - 40) as u8;
    }

    let parsed = CnPayload::parse(&raw).unwrap();
    assert_eq!(parsed.noise_level_dbov, 55);
    assert_eq!(parsed.order, MAX_CN_ORDER);

    let mut out = [0u8; 13];
    let n = parsed.encode(&mut out).unwrap();
    assert_eq!(n, 13);
    assert_eq!(out[0], 55); // reserved bit cleared on encode
    assert_eq!(&out[1..], &raw[1..]);

    assert!(matches!(
        CnPayload::parse(&[]),
        Err(Error::InvalidPacket {
            codec: CodecId::Cn,
            ..
        })
    ));
    assert!(matches!(
        CnPayload::parse(&[0u8; 14]),
        Err(Error::InvalidPacket {
            codec: CodecId::Cn,
            ..
        })
    ));

    let bad_level = CnPayload {
        noise_level_dbov: 128,
        ..CnPayload::default()
    };
    assert!(matches!(
        bad_level.encode(&mut out),
        Err(Error::InvalidConfig { .. })
    ));

    let bad_order = CnPayload {
        order: MAX_CN_ORDER + 1,
        ..CnPayload::default()
    };
    assert!(matches!(
        bad_order.encode(&mut out),
        Err(Error::InvalidConfig { .. })
    ));
}

#[test]
fn cng_generator_all_dbov_levels_monotonic_and_stable() {
    let mut prev_rms = f32::INFINITY;
    for level in 0u8..=127 {
        let mut cng_gen = CngGenerator::with_seed(0xCAFE_BABE_1234_5678);
        cng_gen.update(&CnPayload {
            noise_level_dbov: level,
            reflection_coeffs: [0.0; MAX_CN_ORDER],
            order: 0,
        });
        let mut buf = [0.0_f32; 800];
        cng_gen.generate_f32(&mut buf);
        assert!(buf.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
        let sum_sq: f64 = buf[400..].iter().map(|&x| (x as f64) * (x as f64)).sum();
        let rms = (sum_sq / 400.0).sqrt() as f32;
        if level > 2 {
            assert!(
                rms <= prev_rms + 1e-4,
                "RMS not monotonic at level {level}: {rms} > {prev_rms}"
            );
        }
        prev_rms = rms;
    }
}

#[test]
fn cng_extreme_reflection_coeffs_stay_bounded() {
    let raw = [
        20u8, 127, 127, 127, 127, 127, 127, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ];
    let payload = CnPayload::parse(&raw).unwrap();
    for &k in &payload.reflection_coeffs {
        assert!(k.abs() <= 0.995 + 1e-6);
    }

    let mut cng_gen = CngGenerator::new();
    cng_gen.update(&payload);
    let mut frame = [0.0_f32; 160];
    for _ in 0..10_000 {
        cng_gen.generate_f32(&mut frame);
        assert!(frame.iter().all(|x| x.is_finite() && x.abs() <= 1.0));
    }
}

#[test]
fn cng_analyzer_to_generator_rms_parity() {
    let analyzer = CngAnalyzer::new(4);
    let mut src_gen = CngGenerator::with_seed(0x0102_0304_0506_0708);
    src_gen.update(&CnPayload {
        noise_level_dbov: 40,
        reflection_coeffs: [0.3, -0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        order: 3,
    });

    // Let smoothing settle.
    let mut warm = [0.0_f32; 1600];
    src_gen.generate_f32(&mut warm);

    let mut ref_buf = [0.0_f32; 1600];
    src_gen.generate_f32(&mut ref_buf);
    let payload = analyzer.analyze_f32(&ref_buf);
    assert!(
        (36..=44).contains(&payload.noise_level_dbov),
        "expected ~40 -dBov, got {}",
        payload.noise_level_dbov
    );

    let mut dst_gen = CngGenerator::with_seed(0x090A_0B0C_0D0E_0F10);
    dst_gen.update(&payload);
    dst_gen.generate_f32(&mut warm);
    let mut gen_buf = [0.0_f32; 1600];
    dst_gen.generate_f32(&mut gen_buf);

    let ref_rms = (ref_buf
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / ref_buf.len() as f64)
        .sqrt();
    let gen_rms = (gen_buf
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / gen_buf.len() as f64)
        .sqrt();
    let db_diff = 20.0 * (gen_rms / ref_rms).log10().abs();
    assert!(
        db_diff < 3.0,
        "RMS parity diff {db_diff:.2} dB exceeded 3 dB"
    );
}

#[test]
fn dtmf_event_bit_layout_and_validation() {
    let ev = DtmfEvent {
        event: 11, // '#'
        end: true,
        reserved: false,
        volume_dbm0: 10,
        duration_ticks: 1600,
    };
    let mut bytes = [0u8; 4];
    ev.encode(&mut bytes).unwrap();
    assert_eq!(bytes[0], 11);
    assert_eq!(bytes[1], 0x80 | 10);
    assert_eq!(u16::from_be_bytes([bytes[2], bytes[3]]), 1600);
    assert_eq!(DtmfEvent::parse(&bytes), ev);

    let mut slice_buf = [0u8; 4];
    assert_eq!(ev.encode_slice(&mut slice_buf).unwrap(), 4);
    assert_eq!(DtmfEvent::parse_slice(&slice_buf).unwrap(), ev);

    assert!(matches!(
        DtmfEvent::parse_slice(&[0u8; 3]),
        Err(Error::InvalidPacket {
            codec: CodecId::TelephoneEvent,
            ..
        })
    ));
    assert!(matches!(
        DtmfEvent::parse_slice(&[0u8; 5]),
        Err(Error::InvalidPacket {
            codec: CodecId::TelephoneEvent,
            ..
        })
    ));

    let bad = DtmfEvent {
        volume_dbm0: 64,
        ..ev
    };
    assert!(matches!(
        bad.encode(&mut bytes),
        Err(Error::InvalidConfig { .. })
    ));
    assert!(matches!(
        ev.encode_slice(&mut [0u8; 3]),
        Err(Error::BufferTooSmall {
            needed: 4,
            provided: 3
        })
    ));
}
