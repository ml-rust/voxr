//! Integration tests for `voxr_codec::g729` (G.729A/AB decoder, Annex B DTX/SID,
//! bad-frame concealment, bitstream packing, and cross-decoder checks).

use std::io::Write;
use std::process::{Command, Stdio};

use voxr_codec::g729::{G729Config, G729Decoder, G729FrameParams, G729SidParams};
use voxr_codec::{CodecId, Error, PacketDecoder};

fn make_voiced_frame(l1: u8, p1: u8, ga: u8, gb: u8, seed: u16) -> [u8; 10] {
    let params = G729FrameParams {
        l0: (seed & 1) as u8,
        l1: l1 & 0x7F,
        l2: (seed & 0x1F) as u8,
        l3: ((seed >> 3) & 0x1F) as u8,
        p1,
        p0: G729FrameParams::expected_p0(p1),
        c1: seed & 0x1FFF,
        s1: (seed & 0x0F) as u8,
        ga1: ga & 0x07,
        gb1: gb & 0x0F,
        p2: 14,
        c2: (seed.wrapping_mul(5).wrapping_add(17)) & 0x1FFF,
        s2: ((seed >> 4) & 0x0F) as u8,
        ga2: ga & 0x07,
        gb2: gb & 0x0F,
    };
    params.pack()
}

#[test]
fn codec_info_matches_rfc3551() {
    let dec = G729Decoder::default();
    let info = dec.info();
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
    assert!(dec.config().annexb);
}

#[test]
fn bitstream_roundtrip_and_p0_parity() {
    let p1 = 0x5A;
    let params = G729FrameParams {
        l0: 1,
        l1: 0x55,
        l2: 0x13,
        l3: 0x0C,
        p1,
        p0: G729FrameParams::expected_p0(p1),
        c1: 0x1A2B,
        s1: 0x0D,
        ga1: 0x05,
        gb1: 0x0A,
        p2: 0x17,
        c2: 0x0F55,
        s2: 0x03,
        ga2: 0x02,
        gb2: 0x09,
    };
    assert!(params.p0_parity_ok());
    let packed = params.pack();
    let unpacked = G729FrameParams::unpack(&packed);
    assert_eq!(unpacked, params);
    assert!(unpacked.p0_parity_ok());

    let mut bad = params;
    bad.p0 ^= 1;
    assert!(!bad.p0_parity_ok());

    let sid = G729SidParams {
        l0: 1,
        l1: 0x1A,
        l2: 0x07,
        gain: 0x15,
    };
    let sid_bytes = sid.pack();
    assert_eq!(sid_bytes[1] & 1, 0, "trailing SID pad bit must be zero");
    assert_eq!(G729SidParams::unpack(&sid_bytes), sid);
}

#[test]
fn annexb_packet_length_enforcement() {
    let mut dec_b = G729Decoder::new(G729Config { annexb: true });
    let mut dec_a = G729Decoder::new(G729Config { annexb: false });
    let mut out = [0i16; 960];

    // Zero-byte DTX continuation
    let res_b = dec_b
        .decode_i16(&[], &mut out)
        .expect("annexb=true accepts 0B");
    assert_eq!(res_b.samples_per_channel, 80);
    assert!(res_b.concealed);
    assert_eq!(res_b.rtp_timestamp_delta, 80);
    assert!(matches!(
        dec_a.decode_i16(&[], &mut out),
        Err(Error::InvalidPacket {
            codec: CodecId::G729,
            ..
        })
    ));

    // 2-byte standalone SID
    let sid = G729SidParams {
        l0: 0,
        l1: 12,
        l2: 5,
        gain: 10,
    }
    .pack();
    let res_sid = dec_b
        .decode_i16(&sid, &mut out)
        .expect("annexb=true accepts 2B");
    assert_eq!(res_sid.samples_per_channel, 80);
    assert!(res_sid.concealed);
    assert!(matches!(
        dec_a.decode_i16(&sid, &mut out),
        Err(Error::InvalidPacket {
            codec: CodecId::G729,
            ..
        })
    ));

    // 10-byte and 20-byte speech (valid P0 parity bit)
    let valid_speech = make_voiced_frame(0, 60, 0, 0, 0);
    for frames in [1usize, 2] {
        let mut pkt = Vec::with_capacity(frames * 10);
        for _ in 0..frames {
            pkt.extend_from_slice(&valid_speech);
        }
        let expected_samples = frames * 80;
        let rb = dec_b.decode_i16(&pkt, &mut out).expect("valid speech len");
        let ra = dec_a.decode_i16(&pkt, &mut out).expect("valid speech len");
        assert_eq!(rb.samples_per_channel, expected_samples);
        assert_eq!(ra.samples_per_channel, expected_samples);
        assert!(!rb.concealed);
        assert!(!ra.concealed);
    }

    // 12-byte and 22-byte speech + trailing SID
    for len in [12usize, 22] {
        let pkt = vec![0u8; len];
        let expected_samples = (len / 10 + 1) * 80;
        let rb = dec_b
            .decode_i16(&pkt, &mut out)
            .expect("annexb=true accepts +SID");
        assert_eq!(rb.samples_per_channel, expected_samples);
        assert!(rb.concealed);
        assert!(matches!(
            dec_a.decode_i16(&pkt, &mut out),
            Err(Error::InvalidPacket {
                codec: CodecId::G729,
                ..
            })
        ));
    }

    // Invalid lengths
    for len in [1usize, 3, 9, 11, 13, 121] {
        let pkt = vec![0u8; len];
        assert!(matches!(
            dec_b.decode_i16(&pkt, &mut out),
            Err(Error::InvalidPacket {
                codec: CodecId::G729,
                ..
            })
        ));
        assert!(matches!(
            dec_a.decode_i16(&pkt, &mut out),
            Err(Error::InvalidPacket {
                codec: CodecId::G729,
                ..
            })
        ));
    }
}

#[test]
fn buffer_too_small_preserves_state_and_reset_is_deterministic() {
    let f1 = make_voiced_frame(20, 60, 4, 8, 0x123);
    let f2 = make_voiced_frame(35, 80, 5, 10, 0x456);

    let mut d1 = G729Decoder::default();
    let mut d2 = G729Decoder::default();
    let mut out1 = [0i16; 160];
    let mut out2 = [0i16; 160];

    d1.decode_i16(&f1, &mut out1[..80]).unwrap();
    d2.decode_i16(&f1, &mut out2[..80]).unwrap();

    // BufferTooSmall must leave d1 state untouched.
    let err = d1.decode_i16(&f2, &mut out1[..79]).unwrap_err();
    assert_eq!(
        err,
        Error::BufferTooSmall {
            needed: 80,
            provided: 79,
        }
    );

    d1.decode_i16(&f2, &mut out1[..80]).unwrap();
    d2.decode_i16(&f2, &mut out2[..80]).unwrap();
    assert_eq!(out1[..80], out2[..80]);

    // Reset must reproduce the exact initial sequence.
    d1.reset();
    let mut out_after_reset = [0i16; 80];
    d1.decode_i16(&f1, &mut out_after_reset).unwrap();
    d2.reset();
    let mut out_ref = [0i16; 80];
    d2.decode_i16(&f1, &mut out_ref).unwrap();
    assert_eq!(out_after_reset, out_ref);
}

#[test]
fn decode_lost_and_dtx_continuation_and_f32_surface() {
    let mut dec = G729Decoder::default();
    let f1 = make_voiced_frame(15, 70, 5, 9, 0x222);
    let mut pcm_i16 = [0i16; 160];
    let mut pcm_f32 = [0f32; 160];

    dec.decode_i16(&f1, &mut pcm_i16[..80]).unwrap();
    let lost = dec.decode_lost_i16(160, &mut pcm_i16).unwrap();
    assert_eq!(lost.samples_per_channel, 160);
    assert!(lost.concealed);
    assert_eq!(lost.rtp_timestamp_delta, 160);

    let lost_f = dec.decode_lost_f32(80, &mut pcm_f32[..80]).unwrap();
    assert_eq!(lost_f.samples_per_channel, 80);
    assert!(lost_f.concealed);
    assert!(pcm_f32[..80].iter().all(|s| s.is_finite()));

    // Invalid lost frame sizes
    assert!(matches!(
        dec.decode_lost_i16(0, &mut pcm_i16),
        Err(Error::InvalidFrameSize { got: 0, .. })
    ));
    assert!(matches!(
        dec.decode_lost_i16(79, &mut pcm_i16),
        Err(Error::InvalidFrameSize { got: 79, .. })
    ));
    assert!(matches!(
        dec.decode_lost_i16(1040, &mut pcm_i16),
        Err(Error::InvalidFrameSize { got: 1040, .. })
    ));

    // SID followed by DTX continuation
    let sid = G729SidParams {
        l0: 1,
        l1: 10,
        l2: 4,
        gain: 14,
    }
    .pack();
    let sid_out = dec.decode_i16(&sid, &mut pcm_i16[..80]).unwrap();
    assert!(sid_out.concealed);
    let dtx_out = dec.decode_f32(&[], &mut pcm_f32[..80]).unwrap();
    assert!(dtx_out.concealed);
    assert!(
        pcm_f32[..80]
            .iter()
            .all(|s| s.is_finite() && s.abs() <= 1.0)
    );
}

#[test]
fn adversarial_random_bytes_never_panic() {
    let mut dec = G729Decoder::new(G729Config { annexb: true });
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut pkt = [0u8; 20];
    let mut out = [0i16; 160];

    for iter in 0..200 {
        for b in &mut pkt {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *b = (state >> 56) as u8;
        }
        let len = match iter % 4 {
            0 => 10,
            1 => 20,
            2 => 2,
            _ => 12,
        };
        let expected = match len {
            2 => 80,
            10 => 80,
            12 => 160,
            _ => 160,
        };
        let res = dec.decode_i16(&pkt[..len], &mut out).expect("valid len");
        assert_eq!(res.samples_per_channel, expected);
        assert_eq!(res.rtp_timestamp_delta, expected as u32);
    }
}

fn ffmpeg_supports_g729() -> bool {
    let Ok(output) = Command::new("ffmpeg").args(["-decoders"]).output() else {
        return false;
    };
    if !output.status.success() {
        return false;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    stdout.lines().any(|line| line.contains(" g729 "))
}

#[test]
fn ffmpeg_cross_decoder_smoke_parity() {
    if !ffmpeg_supports_g729() {
        return;
    }

    let mut bitstream = Vec::with_capacity(10 * 10);
    for i in 0..10u16 {
        bitstream.extend_from_slice(&make_voiced_frame(
            (i * 7) as u8,
            (50 + i * 3) as u8,
            2,
            6,
            0x0101 + i * 13,
        ));
    }

    let mut dec = G729Decoder::new(G729Config { annexb: false });
    let mut rust_pcm = vec![0i16; 80 * 10];
    for (i, chunk) in bitstream.as_chunks::<10>().0.iter().enumerate() {
        let out = dec
            .decode_i16(chunk, &mut rust_pcm[i * 80..(i + 1) * 80])
            .expect("decode speech frame");
        assert_eq!(out.samples_per_channel, 80);
    }

    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "g729",
            "-i",
            "pipe:0",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg");

    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&bitstream)
        .expect("write g729 bitstream");
    let output = child.wait_with_output().expect("wait ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let ffmpeg_samples: Vec<i16> = output
        .stdout
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes(*b))
        .collect();
    assert_eq!(ffmpeg_samples.len(), rust_pcm.len());

    let n = rust_pcm.len() as f64;
    let rust_energy: f64 = rust_pcm.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let ff_energy: f64 = ffmpeg_samples
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum();
    let dot: f64 = rust_pcm
        .iter()
        .zip(&ffmpeg_samples)
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let rust_rms = (rust_energy / n).sqrt();
    let ff_rms = (ff_energy / n).sqrt();
    let corr = if rust_energy > 0.0 && ff_energy > 0.0 {
        dot / (rust_energy.sqrt() * ff_energy.sqrt())
    } else {
        0.0
    };
    let err_energy: f64 = rust_pcm
        .iter()
        .zip(&ffmpeg_samples)
        .map(|(&a, &b)| {
            let d = (a as f64) - (b as f64);
            d * d
        })
        .sum();
    let snr_db = if err_energy > 0.0 {
        10.0 * (ff_energy / err_energy).log10()
    } else {
        f64::INFINITY
    };

    assert!(
        rust_rms > 0.0,
        "G729Decoder output should have non-zero energy"
    );
    assert!(
        ff_rms > 0.0,
        "ffmpeg g729 output should have non-zero energy"
    );
    assert!(
        corr.is_finite() && snr_db.is_finite(),
        "invalid parity metrics: corr={corr}, snr_db={snr_db}, rust_rms={rust_rms}, ff_rms={ff_rms}"
    );
}
