//! Release benchmark for `voxr-codec` packet codecs, streaming resampler,
//! RFC 3389 CNG, RFC 4867 AMR RTP framing, and 1,000-call full-duplex load.
//!
//! Run with:
//! ```text
//! cargo run --release --example codec_bench --features "std,all-p0,g729,amr-nb,amr-wb"
//! ```

use core::mem::size_of;
use std::f64::consts::TAU;
use std::hint::black_box;
use std::thread;
use std::time::Instant;

use voxr_codec::amr_nb::{AmrNbConfig, AmrNbDecoder, AmrNbEncoder, AmrNbMode};
use voxr_codec::amr_wb::{AmrWbConfig, AmrWbDecoder, AmrWbEncoder, AmrWbMode};
use voxr_codec::cng::{CngAnalyzer, CngGenerator};
use voxr_codec::g711::{G711Config, PcmaDecoder, PcmaEncoder, PcmuDecoder, PcmuEncoder};
use voxr_codec::g722::{G722Config, G722Decoder, G722Encoder};
use voxr_codec::g729::{G729Config, G729Decoder, G729Encoder};
use voxr_codec::opus::{OpusApplication, OpusConfig, OpusDecoder, OpusEncoder};
use voxr_codec::resample::{ResampleQuality, StreamingResampler};
use voxr_codec::rtp::{AmrPackingMode, AmrRtpConfig, AmrRtpPacket, AmrTocEntry, pack_amr_rtp};
use voxr_codec::{PacketDecoder, PacketEncoder};

const FRAME_MS: f64 = 20.0;
const FRAME_US: f64 = FRAME_MS * 1_000.0;
const TARGET_CORES: f64 = 32.0;
const CPU_CEILING: f64 = 0.5;
const LOAD_CALLS: usize = 1_000;
const LOAD_FRAMES_PER_CALL: usize = 50;

const FAST_SAMPLES: usize = 200;
const FAST_BATCH: usize = 64;
const MED_SAMPLES: usize = 200;
const MED_BATCH: usize = 16;
const HEAVY_SAMPLES: usize = 300;
const HEAVY_BATCH: usize = 1;
const WARMUP_FAST: usize = 100;
const WARMUP_HEAVY: usize = 50;

#[derive(Clone, Copy)]
struct BenchResult {
    label: &'static str,
    p50_us: f64,
    p95_us: f64,
    p99_us: f64,
    state_bytes: usize,
}

impl BenchResult {
    fn rtf_1core(&self) -> f64 {
        FRAME_US / self.p50_us.max(1e-6)
    }

    fn capacity_32c_50pct(&self) -> u64 {
        (TARGET_CORES * CPU_CEILING * self.rtf_1core()) as u64
    }
}

/// Generate a realistic voiced speech-like 20 ms multi-tone frame at `sample_rate`.
fn make_speech_frame(sample_rate: u32, samples: usize) -> Vec<i16> {
    let sr = f64::from(sample_rate);
    let f0 = 140.0; // Typical adult pitch fundamental.
    let mut out = Vec::with_capacity(samples);
    for n in 0..samples {
        let t = (n as f64) / sr;
        let env = 0.65 + 0.35 * (TAU * 50.0 * t).sin();
        let voiced = 0.50 * (TAU * f0 * t).sin()
            + 0.28 * (TAU * 2.0 * f0 * t + 0.3).sin()
            + 0.14 * (TAU * 3.0 * f0 * t + 0.9).sin()
            + 0.08 * (TAU * 5.0 * f0 * t + 1.4).sin()
            + 0.05 * (TAU * 1_150.0 * t + 0.5).sin();
        let sample = (voiced * env * 12_000.0).clamp(-32_767.0, 32_767.0);
        out.push(sample as i16);
    }
    out
}

/// Measure per-frame latencies in microseconds across `samples` batches of `batch` frames.
fn measure<F>(
    label: &'static str,
    state_bytes: usize,
    warmup: usize,
    samples: usize,
    batch: usize,
    mut op: F,
) -> BenchResult
where
    F: FnMut(),
{
    for _ in 0..warmup {
        op();
    }

    let mut timings_us = Vec::with_capacity(samples);
    for _ in 0..samples {
        let start = Instant::now();
        for _ in 0..batch {
            op();
        }
        let elapsed_us = start.elapsed().as_nanos() as f64 / (1_000.0 * batch as f64);
        timings_us.push(elapsed_us);
    }
    timings_us.sort_by(f64::total_cmp);

    let pct = |p: f64| -> f64 {
        let idx = ((timings_us.len() - 1) as f64 * p).round() as usize;
        timings_us[idx]
    };

    BenchResult {
        label,
        p50_us: pct(0.50),
        p95_us: pct(0.95),
        p99_us: pct(0.99),
        state_bytes,
    }
}

fn print_table(results: &[BenchResult]) {
    println!(
        "| Workload | P50 (µs) | P95 (µs) | P99 (µs) | 1-core RTF | 32-core @50% calls | Full-duplex state (B) |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for r in results {
        println!(
            "| {} | {:.3} | {:.3} | {:.3} | {:.1}× | {} | {} |",
            r.label,
            r.p50_us,
            r.p95_us,
            r.p99_us,
            r.rtf_1core(),
            r.capacity_32c_50pct(),
            r.state_bytes
        );
    }
}

fn opus_config(sample_rate_hz: u32) -> OpusConfig {
    OpusConfig {
        sample_rate_hz,
        channels: 1,
        application: OpusApplication::Voip,
        bitrate_bps: 24_000,
        complexity: 5,
        ..OpusConfig::default()
    }
}

fn run_load_test<F>(name: &str, threads: usize, make_call: F)
where
    F: Fn(usize) + Sync,
{
    let calls_per_thread = LOAD_CALLS.div_ceil(threads);
    let total_frames = LOAD_CALLS * LOAD_FRAMES_PER_CALL;

    let start = Instant::now();
    thread::scope(|scope| {
        for tid in 0..threads {
            let begin = tid * calls_per_thread;
            let end = (begin + calls_per_thread).min(LOAD_CALLS);
            if begin >= end {
                continue;
            }
            let worker = &make_call;
            scope.spawn(move || {
                for call_idx in begin..end {
                    worker(call_idx);
                }
            });
        }
    });
    let elapsed = start.elapsed();
    let secs = elapsed.as_secs_f64();
    let fps = total_frames as f64 / secs.max(1e-9);
    println!(
        "| {} | {} | {} | {:.3} | {:.0} |",
        name,
        LOAD_CALLS,
        total_frames,
        secs * 1_000.0,
        fps
    );
}

fn main() {
    let pcm_8k = make_speech_frame(8_000, 160);
    let pcm_16k = make_speech_frame(16_000, 320);
    let pcm_48k = make_speech_frame(48_000, 960);

    let mut results = Vec::new();

    // 1. G.711 PCMU encode, decode, and Appendix I PLC erasure (8 kHz, 160 samples).
    {
        let mut enc = PcmuEncoder::new();
        let mut dec = PcmuDecoder::new(G711Config::default());
        let state_bytes = size_of::<PcmuEncoder>() + size_of::<PcmuDecoder>();
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 160];
        results.push(measure(
            "G.711 PCMU encode (8 kHz)",
            state_bytes,
            WARMUP_FAST,
            FAST_SAMPLES,
            FAST_BATCH,
            || {
                let res = enc.encode_i16(black_box(&pcm_8k), &mut pkt).unwrap();
                black_box(res.bytes_written);
            },
        ));
        let pkt_len = enc.encode_i16(&pcm_8k, &mut pkt).unwrap().bytes_written;
        results.push(measure(
            "G.711 PCMU decode (8 kHz)",
            state_bytes,
            WARMUP_FAST,
            FAST_SAMPLES,
            FAST_BATCH,
            || {
                let res = dec
                    .decode_i16(black_box(&pkt[..pkt_len]), &mut out)
                    .unwrap();
                black_box(res.samples_per_channel);
            },
        ));
        results.push(measure(
            "G.711 PCMU PLC erasure (8 kHz)",
            state_bytes,
            WARMUP_FAST,
            FAST_SAMPLES,
            FAST_BATCH,
            || {
                let res = dec.decode_lost_i16(160, &mut out).unwrap();
                black_box(res.samples_per_channel);
            },
        ));
    }

    // 2. G.711 PCMA encode + decode (8 kHz, 160 samples).
    {
        let mut enc = PcmaEncoder::new();
        let mut dec = PcmaDecoder::new(G711Config::default());
        let state_bytes = size_of::<PcmaEncoder>() + size_of::<PcmaDecoder>();
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 160];
        results.push(measure(
            "G.711 PCMA encode+decode (8 kHz)",
            state_bytes,
            WARMUP_FAST,
            FAST_SAMPLES,
            FAST_BATCH,
            || {
                let enc_out = enc.encode_i16(black_box(&pcm_8k), &mut pkt).unwrap();
                let dec_out = dec
                    .decode_i16(black_box(&pkt[..enc_out.bytes_written]), &mut out)
                    .unwrap();
                black_box(dec_out.samples_per_channel);
            },
        ));
    }

    // 3. G.722 64 kbps encode, decode, and Appendix III PLC erasure (16 kHz, 320 samples).
    {
        let cfg = G722Config::default();
        let mut enc = G722Encoder::new(cfg);
        let mut dec = G722Decoder::new(cfg);
        let state_bytes = size_of::<G722Encoder>() + size_of::<G722Decoder>();
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 320];
        results.push(measure(
            "G.722 64 kbps encode (16 kHz)",
            state_bytes,
            WARMUP_FAST,
            MED_SAMPLES,
            MED_BATCH,
            || {
                let res = enc.encode_i16(black_box(&pcm_16k), &mut pkt).unwrap();
                black_box(res.bytes_written);
            },
        ));
        let pkt_len = enc.encode_i16(&pcm_16k, &mut pkt).unwrap().bytes_written;
        results.push(measure(
            "G.722 64 kbps decode (16 kHz)",
            state_bytes,
            WARMUP_FAST,
            MED_SAMPLES,
            MED_BATCH,
            || {
                let res = dec
                    .decode_i16(black_box(&pkt[..pkt_len]), &mut out)
                    .unwrap();
                black_box(res.samples_per_channel);
            },
        ));
        results.push(measure(
            "G.722 PLC erasure (16 kHz)",
            state_bytes,
            WARMUP_FAST,
            MED_SAMPLES,
            MED_BATCH,
            || {
                let res = dec.decode_lost_i16(320, &mut out).unwrap();
                black_box(res.samples_per_channel);
            },
        ));
    }

    // 4. Opus VoIP (48 kHz mono, 24 kbps, complexity 5) encode, decode, and PLC (960 samples).
    {
        let cfg = opus_config(48_000);
        let mut enc = OpusEncoder::new(cfg).unwrap();
        let mut dec = OpusDecoder::new(cfg).unwrap();
        let state_bytes = size_of::<OpusEncoder>() + size_of::<OpusDecoder>();
        let mut pkt = [0u8; 1276];
        let mut out = [0i16; 960];
        let mut last_len = enc.encode_i16(&pcm_48k, &mut pkt).unwrap().bytes_written;
        results.push(measure(
            "Opus VoIP 48 kHz encode (24 kbps, c5)",
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let res = enc.encode_i16(black_box(&pcm_48k), &mut pkt).unwrap();
                last_len = res.bytes_written;
                black_box(last_len);
            },
        ));
        results.push(measure(
            "Opus VoIP 48 kHz decode (24 kbps, c5)",
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let res = dec
                    .decode_i16(black_box(&pkt[..last_len]), &mut out)
                    .unwrap();
                black_box(res.samples_per_channel);
            },
        ));
        results.push(measure(
            "Opus VoIP 48 kHz PLC (960 samples)",
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let res = dec.decode_lost_i16(960, &mut out).unwrap();
                black_box(res.samples_per_channel);
            },
        ));
    }

    // 5. Opus VoIP (16 kHz mono, 24 kbps, complexity 5) encode + decode (320 samples).
    {
        let cfg = opus_config(16_000);
        let mut enc = OpusEncoder::new(cfg).unwrap();
        let mut dec = OpusDecoder::new(cfg).unwrap();
        let state_bytes = size_of::<OpusEncoder>() + size_of::<OpusDecoder>();
        let mut pkt = [0u8; 1276];
        let mut out = [0i16; 320];
        results.push(measure(
            "Opus VoIP 16 kHz encode+decode (24 kbps, c5)",
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let enc_out = enc.encode_i16(black_box(&pcm_16k), &mut pkt).unwrap();
                let dec_out = dec
                    .decode_i16(black_box(&pkt[..enc_out.bytes_written]), &mut out)
                    .unwrap();
                black_box(dec_out.samples_per_channel);
            },
        ));
    }

    // 6. G.729A (2 × 10 ms = 160 samples, annexb: false) encode + decode.
    {
        let cfg = G729Config { annexb: false };
        let mut enc = G729Encoder::new(cfg);
        let mut dec = G729Decoder::new(cfg);
        let state_bytes = size_of::<G729Encoder>() + size_of::<G729Decoder>();
        let mut pkt = [0u8; 20];
        let mut out = [0i16; 160];
        results.push(measure(
            "G.729A encode+decode (2x10 ms, annexb=false)",
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let enc_out = enc.encode_i16(black_box(&pcm_8k), &mut pkt).unwrap();
                let dec_out = dec
                    .decode_i16(black_box(&pkt[..enc_out.bytes_written]), &mut out)
                    .unwrap();
                black_box(dec_out.samples_per_channel);
            },
        ));
    }

    // 7. AMR-NB (Mr122 12.2 kbps and Mr475 4.75 kbps, 160 samples) encode + decode.
    for (mode, label) in [
        (AmrNbMode::Mr122, "AMR-NB Mr122 encode+decode (12.2 kbps)"),
        (AmrNbMode::Mr475, "AMR-NB Mr475 encode+decode (4.75 kbps)"),
    ] {
        let mut enc = AmrNbEncoder::new(AmrNbConfig { mode, dtx: false });
        let mut dec = AmrNbDecoder::new();
        let state_bytes = size_of::<AmrNbEncoder>() + size_of::<AmrNbDecoder>();
        let mut pkt = [0u8; 32];
        let mut out = [0i16; 160];
        results.push(measure(
            label,
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let enc_out = enc.encode_i16(black_box(&pcm_8k), &mut pkt).unwrap();
                let dec_out = dec
                    .decode_i16(black_box(&pkt[..enc_out.bytes_written]), &mut out)
                    .unwrap();
                black_box(dec_out.samples_per_channel);
            },
        ));
    }

    // 8. AMR-WB (Wb1265 12.65 kbps and Wb2385 23.85 kbps, 320 samples) encode + decode.
    for (mode, label) in [
        (
            AmrWbMode::Wb1265,
            "AMR-WB Wb1265 encode+decode (12.65 kbps)",
        ),
        (
            AmrWbMode::Wb2385,
            "AMR-WB Wb2385 encode+decode (23.85 kbps)",
        ),
    ] {
        let mut enc = AmrWbEncoder::new(AmrWbConfig { mode, dtx: false });
        let mut dec = AmrWbDecoder::new();
        let state_bytes = size_of::<AmrWbEncoder>() + size_of::<AmrWbDecoder>();
        let mut pkt = [0u8; 64];
        let mut out = [0i16; 320];
        results.push(measure(
            label,
            state_bytes,
            WARMUP_HEAVY,
            HEAVY_SAMPLES,
            HEAVY_BATCH,
            || {
                let enc_out = enc.encode_i16(black_box(&pcm_16k), &mut pkt).unwrap();
                let dec_out = dec
                    .decode_i16(black_box(&pkt[..enc_out.bytes_written]), &mut out)
                    .unwrap();
                black_box(dec_out.samples_per_channel);
            },
        ));
    }

    // 9. StreamingResampler (Voip and High, bidirectional 48<->16 kHz and 8<->16 kHz).
    for (quality, label_48_16, label_8_16) in [
        (
            ResampleQuality::Voip,
            "StreamingResampler Voip 48<->16 kHz",
            "StreamingResampler Voip 8<->16 kHz",
        ),
        (
            ResampleQuality::High,
            "StreamingResampler High 48<->16 kHz",
            "StreamingResampler High 8<->16 kHz",
        ),
    ] {
        let mut down_48_16 = StreamingResampler::new(48_000, 16_000, quality).unwrap();
        let mut up_16_48 = StreamingResampler::new(16_000, 48_000, quality).unwrap();
        let mut mid_16k = [0i16; 320];
        let mut back_48k = [0i16; 960];
        let state_bytes = size_of::<StreamingResampler>() * 2;
        results.push(measure(
            label_48_16,
            state_bytes,
            WARMUP_FAST,
            MED_SAMPLES,
            MED_BATCH,
            || {
                let n1 = down_48_16
                    .process_i16(black_box(&pcm_48k), &mut mid_16k)
                    .unwrap();
                let n2 = up_16_48
                    .process_i16(black_box(&mid_16k[..n1]), &mut back_48k)
                    .unwrap();
                black_box(n2);
            },
        ));

        let mut up_8_16 = StreamingResampler::new(8_000, 16_000, quality).unwrap();
        let mut down_16_8 = StreamingResampler::new(16_000, 8_000, quality).unwrap();
        let mut mid_16k_b = [0i16; 320];
        let mut back_8k = [0i16; 160];
        results.push(measure(
            label_8_16,
            state_bytes,
            WARMUP_FAST,
            MED_SAMPLES,
            MED_BATCH,
            || {
                let n1 = up_8_16
                    .process_i16(black_box(&pcm_8k), &mut mid_16k_b)
                    .unwrap();
                let n2 = down_16_8
                    .process_i16(black_box(&mid_16k_b[..n1]), &mut back_8k)
                    .unwrap();
                black_box(n2);
            },
        ));
    }

    // 10. RFC 3389 CNG (CngAnalyzer + CngGenerator, 160 samples) & RFC 4867 AMR RTP pack+parse (OA + BE).
    {
        let analyzer = CngAnalyzer::new(10);
        let mut cng_gen = CngGenerator::new();
        let state_bytes = size_of::<CngAnalyzer>() + size_of::<CngGenerator>();
        let mut cn_out = [0i16; 160];
        results.push(measure(
            "RFC 3389 CNG analyze+generate (160 samples)",
            state_bytes,
            WARMUP_FAST,
            FAST_SAMPLES,
            FAST_BATCH,
            || {
                let payload = analyzer.analyze_i16(black_box(&pcm_8k));
                cng_gen.update(&payload);
                cng_gen.generate_i16(&mut cn_out);
                black_box(cn_out[0]);
            },
        ));
    }
    {
        let mut enc = AmrNbEncoder::new(AmrNbConfig {
            mode: AmrNbMode::Mr122,
            dtx: false,
        });
        let mut raw = [0u8; 32];
        let enc_out = enc.encode_i16(&pcm_8k, &mut raw).unwrap();
        let toc = AmrTocEntry {
            ft: AmrNbMode::Mr122.frame_type(),
            quality_ok: true,
        };
        let frame_slice = &raw[1..enc_out.bytes_written];
        let frames = [(toc, frame_slice)];
        let mut rtp_buf = [0u8; 64];

        for (packing, label) in [
            (
                AmrPackingMode::OctetAligned,
                "RFC 4867 AMR-NB RTP pack+parse (OA)",
            ),
            (
                AmrPackingMode::BandwidthEfficient,
                "RFC 4867 AMR-NB RTP pack+parse (BE)",
            ),
        ] {
            let cfg = AmrRtpConfig::narrowband(packing);
            results.push(measure(
                label,
                size_of::<AmrRtpPacket<'_>>(),
                WARMUP_FAST,
                FAST_SAMPLES,
                FAST_BATCH,
                || {
                    let len = pack_amr_rtp(cfg, 15, black_box(&frames), &mut rtp_buf).unwrap();
                    let parsed = AmrRtpPacket::parse(black_box(&rtp_buf[..len]), cfg).unwrap();
                    black_box(parsed.frame_count());
                },
            ));
        }
    }

    let hw_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);

    println!("# `voxr-codec` CPU Benchmark");
    println!();
    println!("- Available CPU threads: `{hw_threads}`");
    println!("- Frame duration: `20 ms` (1-core RTF = `20_000 / P50 µs`)");
    println!(
        "- Note: `OpusDecoder` full-duplex state bytes report inline struct size (`size_of`), excluding the heap-allocated `f32_scratch` slice."
    );
    println!();
    println!("## Per-Frame Latency & Capacity");
    println!();
    print_table(&results);
    println!();
    println!(
        "## 1,000-Call Full-Duplex Load Test (50 frames = 1 s audio/call, {hw_threads} threads)"
    );
    println!();
    println!("| Codec | Calls | Total frames | Wall time (ms) | Aggregate frames/s |");
    println!("| --- | ---: | ---: | ---: | ---: |");

    run_load_test("G.711 PCMU (8 kHz)", hw_threads, |_| {
        let mut enc = PcmuEncoder::new();
        let mut dec = PcmuDecoder::new(G711Config::default());
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 160];
        for _ in 0..LOAD_FRAMES_PER_CALL {
            let e = enc.encode_i16(black_box(&pcm_8k), &mut pkt).unwrap();
            let d = dec
                .decode_i16(black_box(&pkt[..e.bytes_written]), &mut out)
                .unwrap();
            black_box(d.samples_per_channel);
        }
    });

    run_load_test("G.722 64 kbps (16 kHz)", hw_threads, |_| {
        let cfg = G722Config::default();
        let mut enc = G722Encoder::new(cfg);
        let mut dec = G722Decoder::new(cfg);
        let mut pkt = [0u8; 160];
        let mut out = [0i16; 320];
        for _ in 0..LOAD_FRAMES_PER_CALL {
            let e = enc.encode_i16(black_box(&pcm_16k), &mut pkt).unwrap();
            let d = dec
                .decode_i16(black_box(&pkt[..e.bytes_written]), &mut out)
                .unwrap();
            black_box(d.samples_per_channel);
        }
    });

    run_load_test("Opus VoIP 48 kHz (24 kbps, c5)", hw_threads, |_| {
        let cfg = opus_config(48_000);
        let mut enc = OpusEncoder::new(cfg).unwrap();
        let mut dec = OpusDecoder::new(cfg).unwrap();
        let mut pkt = [0u8; 1276];
        let mut out = [0i16; 960];
        for _ in 0..LOAD_FRAMES_PER_CALL {
            let e = enc.encode_i16(black_box(&pcm_48k), &mut pkt).unwrap();
            let d = dec
                .decode_i16(black_box(&pkt[..e.bytes_written]), &mut out)
                .unwrap();
            black_box(d.samples_per_channel);
        }
    });
}
