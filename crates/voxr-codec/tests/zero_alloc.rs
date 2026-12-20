use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

#[cfg(feature = "amr-nb")]
use voxr_codec::amr_nb::{AmrNbConfig, AmrNbDecoder, AmrNbEncoder, AmrNbMode};
#[cfg(feature = "amr-wb")]
use voxr_codec::amr_wb::{AmrWbConfig, AmrWbDecoder, AmrWbEncoder, AmrWbMode};
use voxr_codec::cng::{CnPayload, CngAnalyzer, CngGenerator, MAX_CN_ORDER};
use voxr_codec::g711::{G711Config, PcmaDecoder, PcmaEncoder, PcmuDecoder, PcmuEncoder};
use voxr_codec::g722::{G722Config, G722Decoder, G722Encoder, G722Mode};
use voxr_codec::g729::{G729Config, G729Decoder, G729Encoder};
use voxr_codec::opus::{OpusApplication, OpusConfig, OpusDecoder, OpusEncoder};
use voxr_codec::resample::{ResampleQuality, StreamingResampler};
use voxr_codec::{
    AmrPackingMode, AmrRtpConfig, AmrRtpPacket, AmrTocEntry, PacketDecoder, PacketEncoder,
    pack_amr_rtp,
};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_ALLOCS.with(|track| {
            if track.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.with(|c| c.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    f();
    TRACK_ALLOCS.with(|t| t.set(false));
    ALLOC_COUNT.with(|c| c.get())
}

#[test]
fn streaming_resampler_zero_alloc_steady_state() {
    let pairs = [
        (16_000, 8_000, ResampleQuality::Voip),
        (48_000, 8_000, ResampleQuality::Voip),
        (24_000, 16_000, ResampleQuality::High),
        (16_000, 16_000, ResampleQuality::Voip),
    ];

    for (from, to, quality) in pairs {
        let mut r_f32 = StreamingResampler::new(from, to, quality).unwrap();
        let mut r_i16 = StreamingResampler::new(from, to, quality).unwrap();
        let frame_len = (from / 50) as usize; // 20 ms
        let in_f32 = vec![0.1_f32; frame_len];
        let in_i16 = vec![3276_i16; frame_len];
        let mut out_f32 = vec![0.0_f32; frame_len * 6];
        let mut out_i16 = vec![0_i16; frame_len * 6];

        let allocs = count_allocs(|| {
            for _ in 0..10_000 {
                let _ = r_f32.process_f32(&in_f32, &mut out_f32).unwrap();
                let _ = r_i16.process_i16(&in_i16, &mut out_i16).unwrap();
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for {from}->{to} {quality:?}, got {allocs}"
        );
    }
}

#[test]
fn g711_and_cng_zero_alloc_steady_state() {
    let mut pcmu_enc = PcmuEncoder::new();
    let mut pcmu_dec = PcmuDecoder::new(G711Config { plc: true });
    let mut pcma_enc = PcmaEncoder::new();
    let mut pcma_dec = PcmaDecoder::new(G711Config { plc: true });
    let pcm = [1024_i16; 160];
    let mut pkt = [0u8; 160];
    let mut out = [0_i16; 160];

    let mut cng_gen = CngGenerator::new();
    let cng_analyzer = CngAnalyzer::new(6);
    let payload = CnPayload {
        noise_level_dbov: 50,
        reflection_coeffs: [0.2; MAX_CN_ORDER],
        order: 6,
    };
    cng_gen.update(&payload);
    let mut cng_out = [0_i16; 160];

    let allocs = count_allocs(|| {
        for i in 0..10_000 {
            let _ = pcmu_enc.encode_i16(&pcm, &mut pkt).unwrap();
            if i % 10 == 0 {
                let _ = pcmu_dec.decode_lost_i16(160, &mut out).unwrap();
            } else {
                let _ = pcmu_dec.decode_i16(&pkt, &mut out).unwrap();
            }
            let _ = pcma_enc.encode_i16(&pcm, &mut pkt).unwrap();
            if i % 10 == 0 {
                let _ = pcma_dec.decode_lost_i16(160, &mut out).unwrap();
            } else {
                let _ = pcma_dec.decode_i16(&pkt, &mut out).unwrap();
            }
            cng_gen.generate_i16(&mut cng_out);
            let analyzed = cng_analyzer.analyze_i16(&cng_out);
            cng_gen.update(&analyzed);
        }
    });
    assert_eq!(
        allocs, 0,
        "expected 0 allocations for G.711 + CNG steady state, got {allocs}"
    );
}

#[test]
fn g722_zero_alloc_steady_state() {
    let modes = [
        G722Mode::Mode1_64kbps,
        G722Mode::Mode2_56kbps,
        G722Mode::Mode3_48kbps,
    ];
    let pcm = [1024_i16; 320];
    let mut pkt = [0u8; 160];
    let mut out = [0_i16; 320];

    for mode in modes {
        let cfg = G722Config { mode, plc: true };
        let mut enc = G722Encoder::new(cfg);
        let mut dec = G722Decoder::new(cfg);

        let allocs = count_allocs(|| {
            for i in 0..5_000 {
                let _ = enc.encode_i16(&pcm, &mut pkt).unwrap();
                if i % 10 == 0 {
                    let _ = dec.decode_lost_i16(320, &mut out).unwrap();
                } else {
                    let _ = dec.decode_i16(&pkt, &mut out).unwrap();
                }
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for G.722 {mode:?} steady state, got {allocs}"
        );
    }
}

#[test]
fn opus_zero_alloc_steady_state() {
    let cfg = OpusConfig {
        sample_rate_hz: 16_000,
        channels: 1,
        application: OpusApplication::Voip,
        bitrate_bps: 24_000,
        use_inband_fec: true,
        packet_loss_perc: 10,
        max_decode_frame_ms: 20,
        ..OpusConfig::default()
    };
    let mut enc = OpusEncoder::new(cfg).unwrap();
    let mut dec = OpusDecoder::new(cfg).unwrap();
    let pcm_i16 = [1024_i16; 320];
    let pcm_f32 = [0.05_f32; 320];
    let mut pkt = [0u8; 1276];
    let mut out_i16 = [0_i16; 320];
    let mut out_f32 = [0.0_f32; 320];

    let allocs = count_allocs(|| {
        for i in 0..200 {
            let e = if i % 2 == 0 {
                enc.encode_i16(&pcm_i16, &mut pkt).unwrap()
            } else {
                enc.encode_f32(&pcm_f32, &mut pkt).unwrap()
            };
            let slice = &pkt[..e.bytes_written];
            if i % 10 == 0 {
                let _ = dec.decode_lost_i16(320, &mut out_i16).unwrap();
            } else if i % 10 == 5 {
                let _ = dec.decode_fec_i16(slice, 320, &mut out_i16).unwrap();
                let _ = dec.decode_i16(slice, &mut out_i16).unwrap();
            } else if i % 2 == 0 {
                let _ = dec.decode_i16(slice, &mut out_i16).unwrap();
            } else {
                let _ = dec.decode_f32(slice, &mut out_f32).unwrap();
            }
        }
    });
    assert_eq!(
        allocs, 0,
        "expected 0 allocations for Opus steady state, got {allocs}"
    );
}

#[test]
fn g729_zero_alloc_steady_state() {
    let cfg = G729Config { annexb: true };
    let mut enc = G729Encoder::new(cfg);
    let mut dec = G729Decoder::new(cfg);
    let mut pcm = [0_i16; 80];
    for (i, s) in pcm.iter_mut().enumerate() {
        *s = ((i as f32 * 0.345).sin() * 12_000.0) as i16;
    }
    let silence = [0_i16; 80];
    let mut pkt = [0u8; 10];
    let mut out = [0_i16; 80];

    let allocs = count_allocs(|| {
        for i in 0..200 {
            let src = if (80..140).contains(&i) {
                &silence
            } else {
                &pcm
            };
            let e = enc.encode_i16(src, &mut pkt).unwrap();
            let slice = &pkt[..e.bytes_written];
            if i % 15 == 0 {
                let _ = dec.decode_lost_i16(80, &mut out).unwrap();
            } else {
                let _ = dec.decode_i16(slice, &mut out).unwrap();
            }
        }
    });
    assert_eq!(
        allocs, 0,
        "expected 0 allocations for G.729 steady state, got {allocs}"
    );
}

#[test]
fn amr_rtp_framing_zero_alloc_steady_state() {
    let configs = [
        AmrRtpConfig::narrowband(AmrPackingMode::OctetAligned),
        AmrRtpConfig::narrowband(AmrPackingMode::BandwidthEfficient),
        AmrRtpConfig::wideband(AmrPackingMode::OctetAligned),
        AmrRtpConfig::wideband(AmrPackingMode::BandwidthEfficient),
    ];
    let nb_frame = [0x5Au8; 31];
    let wb_frame = [0xA5u8; 60];
    let nb_frames = [
        (
            AmrTocEntry {
                ft: 7,
                quality_ok: true,
            },
            &nb_frame[..],
        ),
        (
            AmrTocEntry {
                ft: 15,
                quality_ok: true,
            },
            &[][..],
        ),
    ];
    let wb_frames = [
        (
            AmrTocEntry {
                ft: 8,
                quality_ok: true,
            },
            &wb_frame[..],
        ),
        (
            AmrTocEntry {
                ft: 9,
                quality_ok: true,
            },
            &wb_frame[..5],
        ),
    ];
    let mut pkt = [0u8; 256];
    let mut out = [0u8; 64];

    for (idx, cfg) in configs.iter().enumerate() {
        let frames = if idx < 2 {
            &nb_frames[..]
        } else {
            &wb_frames[..]
        };
        let allocs = count_allocs(|| {
            for _ in 0..5_000 {
                let n = pack_amr_rtp(*cfg, 7, frames, &mut pkt).unwrap();
                let parsed = AmrRtpPacket::parse(&pkt[..n], *cfg).unwrap();
                for view in parsed.iter_frames() {
                    let _ = view.copy_payload(&mut out).unwrap();
                }
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for AMR RTP framing {cfg:?}, got {allocs}"
        );
    }
}

#[cfg(feature = "amr-nb")]
#[test]
fn amr_nb_zero_alloc_steady_state() {
    let modes = [
        AmrNbMode::Mr475,
        AmrNbMode::Mr515,
        AmrNbMode::Mr59,
        AmrNbMode::Mr67,
        AmrNbMode::Mr74,
        AmrNbMode::Mr795,
        AmrNbMode::Mr102,
        AmrNbMode::Mr122,
    ];
    let mut pcm = [0_i16; 160];
    for (i, s) in pcm.iter_mut().enumerate() {
        *s = ((i as f32 * 0.235).sin() * 12_000.0) as i16;
    }
    let mut pkt = [0u8; 32];
    let mut out = [0_i16; 160];

    for mode in modes {
        let mut enc = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let mut dec = AmrNbDecoder::new();

        let allocs = count_allocs(|| {
            for i in 0..100 {
                let e = enc.encode_i16(&pcm, &mut pkt).unwrap();
                let slice = &pkt[..e.bytes_written];
                if i % 15 == 0 {
                    let _ = dec.decode_lost_i16(160, &mut out).unwrap();
                } else {
                    let _ = dec.decode_i16(slice, &mut out).unwrap();
                }
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for AMR-NB {mode:?} steady state, got {allocs}"
        );
    }
}

#[cfg(feature = "amr-wb")]
#[test]
fn amr_wb_zero_alloc_steady_state() {
    let modes = [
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
    let mut pcm = [0_i16; 320];
    for (i, s) in pcm.iter_mut().enumerate() {
        *s = ((i as f32 * 0.195).sin() * 12_000.0) as i16;
    }
    let mut pkt = [0u8; 61];
    let mut out = [0_i16; 320];

    for mode in modes {
        let mut enc = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let mut dec = AmrWbDecoder::new();

        let allocs = count_allocs(|| {
            for i in 0..50 {
                let e = enc.encode_i16(&pcm, &mut pkt).unwrap();
                let slice = &pkt[..e.bytes_written];
                if i % 15 == 0 {
                    let _ = dec.decode_lost_i16(320, &mut out).unwrap();
                } else {
                    let _ = dec.decode_i16(slice, &mut out).unwrap();
                }
            }
        });
        assert_eq!(
            allocs, 0,
            "expected 0 allocations for AMR-WB {mode:?} steady state, got {allocs}"
        );
    }
}
