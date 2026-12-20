use voxr_codec::{
    AmrBand, AmrPackingMode, AmrRtpConfig, AmrRtpPacket, AmrTocEntry, CodecId, Error,
    MAX_AMR_FRAMES_PER_PACKET, pack_amr_rtp,
};

const NB_VALID_FTS: [(u8, usize); 10] = [
    (0, 95),
    (1, 103),
    (2, 118),
    (3, 134),
    (4, 148),
    (5, 159),
    (6, 204),
    (7, 244),
    (8, 39),
    (15, 0),
];

const WB_VALID_FTS: [(u8, usize); 12] = [
    (0, 132),
    (1, 177),
    (2, 253),
    (3, 285),
    (4, 317),
    (5, 365),
    (6, 397),
    (7, 461),
    (8, 477),
    (9, 40),
    (14, 0),
    (15, 0),
];

fn fill_pattern(buf: &mut [u8], seed: u8) {
    for (i, b) in buf.iter_mut().enumerate() {
        *b = seed
            .wrapping_mul(37)
            .wrapping_add((i as u8).wrapping_mul(29))
            ^ 0xA5;
    }
}

fn mask_last_byte(buf: &mut [u8], bit_len: usize) {
    let rem = bit_len & 7;
    if rem != 0 && !buf.is_empty() {
        let keep = 0xFFu8 << (8 - rem);
        let last = buf.len() - 1;
        buf[last] &= keep;
    }
}

#[test]
fn bit_length_tables_and_helpers_match_spec() {
    for (ft, bits) in NB_VALID_FTS {
        let toc = AmrTocEntry {
            ft,
            quality_ok: true,
        };
        assert_eq!(toc.frame_bits(AmrBand::Narrowband), Ok(bits));
        assert_eq!(toc.frame_octets(AmrBand::Narrowband), Ok(bits.div_ceil(8)));
        assert_eq!(toc.is_sid(AmrBand::Narrowband), ft == 8);
        assert_eq!(toc.is_no_data(AmrBand::Narrowband), ft == 15);
        assert!(!toc.is_speech_lost(AmrBand::Narrowband));
    }
    for ft in 9..=14 {
        let toc = AmrTocEntry {
            ft,
            quality_ok: true,
        };
        assert!(matches!(
            toc.frame_bits(AmrBand::Narrowband),
            Err(Error::InvalidPacket {
                codec: CodecId::AmrNb,
                ..
            })
        ));
    }

    for (ft, bits) in WB_VALID_FTS {
        let toc = AmrTocEntry {
            ft,
            quality_ok: true,
        };
        assert_eq!(toc.frame_bits(AmrBand::Wideband), Ok(bits));
        assert_eq!(toc.frame_octets(AmrBand::Wideband), Ok(bits.div_ceil(8)));
        assert_eq!(toc.is_sid(AmrBand::Wideband), ft == 9);
        assert_eq!(toc.is_speech_lost(AmrBand::Wideband), ft == 14);
        assert_eq!(toc.is_no_data(AmrBand::Wideband), ft == 15);
    }
    for ft in 10..=13 {
        let toc = AmrTocEntry {
            ft,
            quality_ok: true,
        };
        assert!(matches!(
            toc.frame_bits(AmrBand::Wideband),
            Err(Error::InvalidPacket {
                codec: CodecId::AmrWb,
                ..
            })
        ));
    }
}

#[test]
fn exhaustive_single_frame_roundtrip_nb_and_wb() {
    let packings = [
        AmrPackingMode::OctetAligned,
        AmrPackingMode::BandwidthEfficient,
    ];
    let mut pkt = [0u8; 256];
    let mut out = [0u8; 128];

    for packing in packings {
        let nb_cfg = AmrRtpConfig::narrowband(packing);
        for (ft, bits) in NB_VALID_FTS {
            for q in [false, true] {
                let octets = bits.div_ceil(8);
                let mut payload = vec![0u8; octets];
                // Intentionally leave dirty bits in trailing positions to verify masking.
                fill_pattern(&mut payload, ft ^ u8::from(q));
                if octets > 0 {
                    payload[octets - 1] |= 0x01;
                }
                let mut expected = payload.clone();
                mask_last_byte(&mut expected, bits);

                let toc = AmrTocEntry { ft, quality_ok: q };
                let cmr = ft & 0x0F;
                let written = pack_amr_rtp(nb_cfg, cmr, &[(toc, &payload)], &mut pkt).unwrap();
                let expected_len = match packing {
                    AmrPackingMode::OctetAligned => 2 + octets,
                    AmrPackingMode::BandwidthEfficient => (4 + 6 + bits).div_ceil(8),
                };
                assert_eq!(written, expected_len);

                let parsed = AmrRtpPacket::parse(&pkt[..written], nb_cfg).unwrap();
                assert_eq!(parsed.cmr(), cmr);
                assert_eq!(parsed.frame_count(), 1);
                assert_eq!(parsed.toc(0), Some(toc));
                assert_eq!(parsed.toc(1), None);

                let (got_toc, got_bits) = parsed.copy_frame_bits(0, &mut out[..octets]).unwrap();
                assert_eq!(got_toc, toc);
                assert_eq!(got_bits, bits);
                assert_eq!(&out[..octets], &expected[..]);
            }
        }

        let wb_cfg = AmrRtpConfig::wideband(packing);
        for (ft, bits) in WB_VALID_FTS {
            for q in [false, true] {
                let octets = bits.div_ceil(8);
                let mut payload = vec![0u8; octets];
                fill_pattern(&mut payload, ft.wrapping_add(11) ^ u8::from(q));
                if octets > 0 {
                    payload[octets - 1] |= 0x01;
                }
                let mut expected = payload.clone();
                mask_last_byte(&mut expected, bits);

                let toc = AmrTocEntry { ft, quality_ok: q };
                let cmr = (ft + 3) & 0x0F;
                let written = pack_amr_rtp(wb_cfg, cmr, &[(toc, &payload)], &mut pkt).unwrap();
                let expected_len = match packing {
                    AmrPackingMode::OctetAligned => 2 + octets,
                    AmrPackingMode::BandwidthEfficient => (4 + 6 + bits).div_ceil(8),
                };
                assert_eq!(written, expected_len);

                let parsed = AmrRtpPacket::parse(&pkt[..written], wb_cfg).unwrap();
                assert_eq!(parsed.cmr(), cmr);
                assert_eq!(parsed.frame_count(), 1);
                assert_eq!(parsed.toc(0), Some(toc));

                let (got_toc, got_bits) = parsed.copy_frame_bits(0, &mut out[..octets]).unwrap();
                assert_eq!(got_toc, toc);
                assert_eq!(got_bits, bits);
                assert_eq!(&out[..octets], &expected[..]);
            }
        }
    }
}

#[test]
fn multi_frame_mixed_speech_bad_sid_and_no_data_roundtrip() {
    let packings = [
        AmrPackingMode::OctetAligned,
        AmrPackingMode::BandwidthEfficient,
    ];
    let mut pkt = [0u8; 512];
    let mut out = [0u8; 128];

    let nb_specs: [(u8, bool, u8); 5] = [
        (7, true, 1),
        (0, false, 2),
        (15, true, 3),
        (8, true, 4),
        (3, true, 5),
    ];
    let mut nb_payloads = Vec::new();
    let mut nb_expected = Vec::new();
    for (ft, _, seed) in nb_specs {
        let bits = AmrTocEntry {
            ft,
            quality_ok: true,
        }
        .frame_bits(AmrBand::Narrowband)
        .unwrap();
        let mut data = vec![0u8; bits.div_ceil(8)];
        fill_pattern(&mut data, seed);
        let mut exp = data.clone();
        mask_last_byte(&mut exp, bits);
        nb_payloads.push(data);
        nb_expected.push((bits, exp));
    }
    let nb_frames: Vec<(AmrTocEntry, &[u8])> = nb_specs
        .iter()
        .zip(nb_payloads.iter())
        .map(|(&(ft, q, _), p)| (AmrTocEntry { ft, quality_ok: q }, p.as_slice()))
        .collect();

    for packing in packings {
        let cfg = AmrRtpConfig::narrowband(packing);
        let written = pack_amr_rtp(cfg, 12, &nb_frames, &mut pkt).unwrap();
        let parsed = AmrRtpPacket::parse(&pkt[..written], cfg).unwrap();
        assert_eq!(parsed.cmr(), 12);
        assert_eq!(parsed.frame_count(), nb_frames.len());
        assert_eq!(parsed.iter_frames().len(), nb_frames.len());

        for (idx, view) in parsed.iter_frames().enumerate() {
            let (exp_toc, _) = nb_frames[idx];
            let (exp_bits, ref exp_bytes) = nb_expected[idx];
            assert_eq!(view.toc, exp_toc);
            assert_eq!(view.bit_len(), exp_bits);
            let got_bits = view.copy_payload(&mut out).unwrap();
            assert_eq!(got_bits, exp_bits);
            assert_eq!(&out[..exp_bytes.len()], exp_bytes.as_slice());
        }
    }

    let wb_specs: [(u8, bool, u8); 5] = [
        (8, true, 10),
        (14, false, 11),
        (9, true, 12),
        (15, false, 13),
        (2, false, 14),
    ];
    let mut wb_payloads = Vec::new();
    let mut wb_expected = Vec::new();
    for (ft, _, seed) in wb_specs {
        let bits = AmrTocEntry {
            ft,
            quality_ok: true,
        }
        .frame_bits(AmrBand::Wideband)
        .unwrap();
        let mut data = vec![0u8; bits.div_ceil(8)];
        fill_pattern(&mut data, seed);
        let mut exp = data.clone();
        mask_last_byte(&mut exp, bits);
        wb_payloads.push(data);
        wb_expected.push((bits, exp));
    }
    let wb_frames: Vec<(AmrTocEntry, &[u8])> = wb_specs
        .iter()
        .zip(wb_payloads.iter())
        .map(|(&(ft, q, _), p)| (AmrTocEntry { ft, quality_ok: q }, p.as_slice()))
        .collect();

    for packing in packings {
        let cfg = AmrRtpConfig::wideband(packing);
        let written = pack_amr_rtp(cfg, 8, &wb_frames, &mut pkt).unwrap();
        let parsed = AmrRtpPacket::parse(&pkt[..written], cfg).unwrap();
        assert_eq!(parsed.cmr(), 8);
        assert_eq!(parsed.frame_count(), wb_frames.len());
        for (idx, view) in parsed.iter_frames().enumerate() {
            let (exp_toc, _) = wb_frames[idx];
            let (exp_bits, ref exp_bytes) = wb_expected[idx];
            assert_eq!(view.toc, exp_toc);
            assert_eq!(view.bit_len(), exp_bits);
            let got_bits = view.copy_payload(&mut out).unwrap();
            assert_eq!(got_bits, exp_bits);
            assert_eq!(&out[..exp_bytes.len()], exp_bytes.as_slice());
        }
    }
}

#[test]
fn unsupported_config_flags_are_rejected() {
    let dummy_frame = [0u8; 12];
    let toc = AmrTocEntry {
        ft: 0,
        quality_ok: true,
    };
    let mut out = [0u8; 64];

    for band in [AmrBand::Narrowband, AmrBand::Wideband] {
        let codec = band.codec_id();
        let base = AmrRtpConfig {
            band,
            packing: AmrPackingMode::OctetAligned,
            crc: false,
            interleaving: None,
            robust_sorting: false,
        };

        let crc_cfg = AmrRtpConfig { crc: true, ..base };
        assert_eq!(
            crc_cfg.validate(),
            Err(Error::Unsupported {
                codec,
                feature: "crc"
            })
        );
        assert_eq!(
            AmrRtpPacket::parse(&[0xF0, 0x7C], crc_cfg),
            Err(Error::Unsupported {
                codec,
                feature: "crc"
            })
        );
        assert_eq!(
            pack_amr_rtp(crc_cfg, 0, &[(toc, &dummy_frame)], &mut out),
            Err(Error::Unsupported {
                codec,
                feature: "crc"
            })
        );

        let interleave_cfg = AmrRtpConfig {
            interleaving: Some(2),
            ..base
        };
        assert_eq!(
            interleave_cfg.validate(),
            Err(Error::Unsupported {
                codec,
                feature: "interleaving"
            })
        );
        assert_eq!(
            AmrRtpPacket::parse(&[0xF0, 0x7C], interleave_cfg),
            Err(Error::Unsupported {
                codec,
                feature: "interleaving"
            })
        );
        assert_eq!(
            pack_amr_rtp(interleave_cfg, 0, &[(toc, &dummy_frame)], &mut out),
            Err(Error::Unsupported {
                codec,
                feature: "interleaving"
            })
        );

        let robust_cfg = AmrRtpConfig {
            robust_sorting: true,
            ..base
        };
        assert_eq!(
            robust_cfg.validate(),
            Err(Error::Unsupported {
                codec,
                feature: "robust-sorting"
            })
        );
        assert_eq!(
            AmrRtpPacket::parse(&[0xF0, 0x7C], robust_cfg),
            Err(Error::Unsupported {
                codec,
                feature: "robust-sorting"
            })
        );
        assert_eq!(
            pack_amr_rtp(robust_cfg, 0, &[(toc, &dummy_frame)], &mut out),
            Err(Error::Unsupported {
                codec,
                feature: "robust-sorting"
            })
        );
    }
}

#[test]
fn rejects_malformed_truncated_trailing_and_small_buffers() {
    let nb_oa = AmrRtpConfig::narrowband(AmrPackingMode::OctetAligned);
    let nb_be = AmrRtpConfig::narrowband(AmrPackingMode::BandwidthEfficient);
    let wb_oa = AmrRtpConfig::wideband(AmrPackingMode::OctetAligned);

    // Empty payloads.
    assert!(matches!(
        AmrRtpPacket::parse(&[], nb_oa),
        Err(Error::InvalidPacket { .. })
    ));
    assert!(matches!(
        AmrRtpPacket::parse(&[], nb_be),
        Err(Error::InvalidPacket { .. })
    ));

    // Truncated ToC.
    assert!(matches!(
        AmrRtpPacket::parse(&[0xF0], nb_oa),
        Err(Error::InvalidPacket { .. })
    ));
    assert!(matches!(
        AmrRtpPacket::parse(&[0xF0], nb_be),
        Err(Error::InvalidPacket { .. })
    ));

    // Reserved FT in packet.
    assert!(matches!(
        AmrRtpPacket::parse(&[0xF0, 9 << 3], nb_oa),
        Err(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            ..
        })
    ));
    assert!(matches!(
        AmrRtpPacket::parse(&[0xF0, 10 << 3], wb_oa),
        Err(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            ..
        })
    ));

    // Trailing garbage byte in octet-aligned NO_DATA packet.
    assert!(matches!(
        AmrRtpPacket::parse(&[0xF0, 15 << 3, 0x00], nb_oa),
        Err(Error::InvalidPacket { .. })
    ));

    // Valid NO_DATA packet in bandwidth-efficient mode has 10 bits -> 2 bytes, 6 pad bits.
    let mut pkt = [0u8; 64];
    let n = pack_amr_rtp(
        nb_be,
        15,
        &[(
            AmrTocEntry {
                ft: 15,
                quality_ok: true,
            },
            &[],
        )],
        &mut pkt,
    )
    .unwrap();
    assert_eq!(n, 2);
    assert!(AmrRtpPacket::parse(&pkt[..n], nb_be).is_ok());
    // Flip a trailing padding bit -> must reject.
    pkt[1] |= 0x01;
    assert!(matches!(
        AmrRtpPacket::parse(&pkt[..n], nb_be),
        Err(Error::InvalidPacket { .. })
    ));

    // Truncated speech payload.
    let mut speech = [0xAAu8; 12];
    let n = pack_amr_rtp(
        nb_oa,
        0,
        &[(
            AmrTocEntry {
                ft: 0,
                quality_ok: true,
            },
            &speech,
        )],
        &mut pkt,
    )
    .unwrap();
    assert!(matches!(
        AmrRtpPacket::parse(&pkt[..n - 1], nb_oa),
        Err(Error::InvalidPacket { .. })
    ));

    // BufferTooSmall on pack and copy_frame_bits.
    assert!(matches!(
        pack_amr_rtp(
            nb_oa,
            0,
            &[(
                AmrTocEntry {
                    ft: 0,
                    quality_ok: true
                },
                &speech
            )],
            &mut pkt[..n - 1]
        ),
        Err(Error::BufferTooSmall { .. })
    ));
    let parsed = AmrRtpPacket::parse(&pkt[..n], nb_oa).unwrap();
    assert!(matches!(
        parsed.copy_frame_bits(0, &mut speech[..11]),
        Err(Error::BufferTooSmall {
            needed: 12,
            provided: 11
        })
    ));

    // Invalid CMR > 15.
    assert!(matches!(
        pack_amr_rtp(
            nb_oa,
            16,
            &[(
                AmrTocEntry {
                    ft: 15,
                    quality_ok: true
                },
                &[]
            )],
            &mut pkt
        ),
        Err(Error::InvalidConfig { arg: "cmr", .. })
    ));

    // Too many frames.
    let too_many = vec![
        (
            AmrTocEntry {
                ft: 15,
                quality_ok: true
            },
            &[][..]
        );
        MAX_AMR_FRAMES_PER_PACKET + 1
    ];
    assert!(matches!(
        pack_amr_rtp(nb_oa, 0, &too_many, &mut pkt),
        Err(Error::InvalidPacket { .. })
    ));
}

#[test]
fn adversarial_arbitrary_byte_sweep_never_panics() {
    let configs = [
        AmrRtpConfig::narrowband(AmrPackingMode::OctetAligned),
        AmrRtpConfig::narrowband(AmrPackingMode::BandwidthEfficient),
        AmrRtpConfig::wideband(AmrPackingMode::OctetAligned),
        AmrRtpConfig::wideband(AmrPackingMode::BandwidthEfficient),
    ];
    let mut state = 0x1234_5678_u32;
    let mut buf = [0u8; 256];
    let mut out = [0u8; 128];

    for len in 0..=256 {
        for byte in &mut buf[..len] {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            *byte = state as u8;
        }
        for cfg in configs {
            if let Ok(pkt) = AmrRtpPacket::parse(&buf[..len], cfg) {
                let mut count = 0usize;
                for view in pkt.iter_frames() {
                    let bits = view.copy_payload(&mut out).unwrap();
                    assert_eq!(bits, view.bit_len());
                    count += 1;
                }
                assert_eq!(count, pkt.frame_count());
            }
        }
    }
}
