//! Benchmark Moonshine v2 Streaming TTFT and full transcription latency on CPU.
//!
//! ```text
//! cargo run --release --features moonshine --example moonshine_bench -- \
//!     --model-dir /path/to/moonshine [--audio file.wav] [--runs 5] \
//!     [--chunk-ms 100] [--max-tokens 128]
//! ```

use std::path::PathBuf;
use std::time::{Duration, Instant};

use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use voxr::{MoonshineBundle, decode_audio, extension_hint, to_mono_at_rate};

const SAMPLE_RATE: u32 = 16_000;

struct Args {
    model_dir: PathBuf,
    audio: Option<PathBuf>,
    runs: usize,
    chunk_ms: usize,
    max_tokens: usize,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut model_dir: Option<PathBuf> = std::env::var_os("MOONSHINE_DIR").map(PathBuf::from);
    let mut audio: Option<PathBuf> = None;
    let mut runs = 5usize;
    let mut chunk_ms = 100usize;
    let mut max_tokens = 128usize;

    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "--model-dir" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--model-dir requires a path".to_string())?;
                model_dir = Some(PathBuf::from(val));
            }
            "--audio" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--audio requires a path".to_string())?;
                audio = Some(PathBuf::from(val));
            }
            "--runs" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--runs requires a positive integer".to_string())?;
                runs = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --runs '{val}': {e}"))?;
                if runs == 0 {
                    return Err("--runs must be >= 1".to_string());
                }
            }
            "--chunk-ms" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--chunk-ms requires a positive integer".to_string())?;
                chunk_ms = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --chunk-ms '{val}': {e}"))?;
                if chunk_ms == 0 {
                    return Err("--chunk-ms must be >= 1".to_string());
                }
            }
            "--max-tokens" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--max-tokens requires a positive integer".to_string())?;
                max_tokens = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens '{val}': {e}"))?;
                if max_tokens == 0 {
                    return Err("--max-tokens must be >= 1".to_string());
                }
            }
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| {
        "missing model directory: pass --model-dir PATH or set MOONSHINE_DIR".to_string()
    })?;
    Ok(Args {
        model_dir,
        audio,
        runs,
        chunk_ms,
        max_tokens,
    })
}

fn load_or_synthesize_pcm(audio: Option<&PathBuf>) -> Result<Vec<f32>, String> {
    if let Some(path) = audio {
        let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let hint = path.to_str().and_then(extension_hint);
        let decoded =
            decode_audio(&bytes, hint).map_err(|e| format!("decoding {}: {e}", path.display()))?;
        return to_mono_at_rate(&decoded, SAMPLE_RATE)
            .map_err(|e| format!("resampling {}: {e}", path.display()));
    }
    let len = (SAMPLE_RATE as usize) * 3 / 2;
    let pcm: Vec<f32> = (0..len)
        .map(|i| {
            let t = i as f32 / SAMPLE_RATE as f32;
            let env = (std::f32::consts::PI * t / 1.5).sin().max(0.0);
            env * (0.3 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 440.0 * t).sin())
        })
        .collect();
    Ok(pcm)
}

fn percentile_ms(samples: &mut [Duration], p: f64) -> f64 {
    samples.sort();
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx].as_secs_f64() * 1000.0
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;
    let pcm = load_or_synthesize_pcm(args.audio.as_ref())?;
    let chunk_samples = (SAMPLE_RATE as usize * args.chunk_ms / 1000).max(1);

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let load_start = Instant::now();
    let bundle = MoonshineBundle::<CpuRuntime>::from_dir(&args.model_dir, device)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    let mut ttft_samples = Vec::with_capacity(args.runs);
    let mut stream_total = Vec::with_capacity(args.runs);
    let mut batch_total = Vec::with_capacity(args.runs);
    let mut last_transcript = String::new();

    for _ in 0..args.runs {
        let mut stream = bundle.stream()?;
        let t0 = Instant::now();
        let mut ttft: Option<Duration> = None;
        for chunk in pcm.chunks(chunk_samples) {
            let emitted = stream.push_samples(&client, chunk)?;
            if emitted > 0 && ttft.is_none() {
                let _ = stream.decode_partial(&client, args.max_tokens)?;
                ttft = Some(t0.elapsed());
            }
        }
        let text = stream.finalize(&client, args.max_tokens)?;
        let elapsed = t0.elapsed();
        ttft_samples.push(ttft.unwrap_or(elapsed));
        stream_total.push(elapsed);
        last_transcript = text;

        let b0 = Instant::now();
        let _ = bundle.transcribe(&client, &pcm, args.max_tokens)?;
        batch_total.push(b0.elapsed());
    }

    println!("model_dir: {}", args.model_dir.display());
    println!("load_ms: {load_ms:.1}");
    println!("audio_s: {:.2}", pcm.len() as f64 / SAMPLE_RATE as f64);
    println!("runs: {}", args.runs);
    println!(
        "ttft_ms: p50={:.1} p95={:.1} p99={:.1}",
        percentile_ms(&mut ttft_samples, 0.50),
        percentile_ms(&mut ttft_samples, 0.95),
        percentile_ms(&mut ttft_samples, 0.99),
    );
    println!(
        "stream_total_ms: p50={:.1} p95={:.1} p99={:.1}",
        percentile_ms(&mut stream_total, 0.50),
        percentile_ms(&mut stream_total, 0.95),
        percentile_ms(&mut stream_total, 0.99),
    );
    println!(
        "batch_total_ms: p50={:.1} p95={:.1} p99={:.1}",
        percentile_ms(&mut batch_total, 0.50),
        percentile_ms(&mut batch_total, 0.95),
        percentile_ms(&mut batch_total, 0.99),
    );
    println!("transcript: {last_transcript}");
    Ok(())
}
