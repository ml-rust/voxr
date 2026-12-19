//! Benchmark Smart Turn v3 end-of-turn classification latency on CPU.
//!
//! ```text
//! cargo run --release --features smart-turn --example smart_turn_bench -- \
//!     --model-dir /path/to/smart-turn [--audio file.wav] [--runs 20]
//! ```

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use voxr::{SMART_TURN_SAMPLE_RATE, SmartTurnBundle, decode_wav, to_mono_at_rate};

const WARMUP_RUNS: usize = 3;
const DEFAULT_RUNS: usize = 20;

struct Args {
    model_dir: PathBuf,
    audio: Option<PathBuf>,
    runs: usize,
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut model_dir: Option<PathBuf> = std::env::var_os("SMART_TURN_DIR").map(PathBuf::from);
    let mut audio: Option<PathBuf> = None;
    let mut runs = DEFAULT_RUNS;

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
            other => return Err(format!("unknown flag '{other}'")),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| {
        "missing model directory: pass --model-dir PATH or set SMART_TURN_DIR".to_string()
    })?;
    Ok(Args {
        model_dir,
        audio,
        runs,
    })
}

fn synthesize_pcm(duration_secs: f32) -> Vec<f32> {
    let len = (SMART_TURN_SAMPLE_RATE as f32 * duration_secs).round() as usize;
    (0..len)
        .map(|i| {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            let env = (std::f32::consts::PI * t / duration_secs).sin().max(0.0);
            env * (0.3 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 440.0 * t).sin())
        })
        .collect()
}

fn load_wav_mono_16k(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let decoded = decode_wav(&bytes).map_err(|e| format!("decoding {}: {e}", path.display()))?;
    to_mono_at_rate(&decoded, SMART_TURN_SAMPLE_RATE)
        .map_err(|e| format!("resampling {}: {e}", path.display()))
}

fn percentile_ms(samples: &mut [Duration], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples.sort();
    let idx = ((samples.len() - 1) as f64 * p).round() as usize;
    samples[idx].as_secs_f64() * 1000.0
}

fn bench_clip(
    label: &str,
    bundle: &SmartTurnBundle<CpuRuntime>,
    client: &<CpuRuntime as Runtime>::Client,
    pcm: &[f32],
    runs: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    for _ in 0..WARMUP_RUNS {
        let _ = bundle.predict_probability(client, pcm)?;
    }

    let mut timings = Vec::with_capacity(runs);
    let mut probability = 0.0f32;
    for _ in 0..runs {
        let t0 = Instant::now();
        probability = bundle.predict_probability(client, pcm)?;
        timings.push(t0.elapsed());
    }

    let p50 = percentile_ms(&mut timings, 0.50);
    let p95 = percentile_ms(&mut timings, 0.95);
    let p99 = percentile_ms(&mut timings, 0.99);
    let audio_s = pcm.len() as f64 / SMART_TURN_SAMPLE_RATE as f64;
    println!(
        "{label}: audio_s={audio_s:.2} p50={p50:.2}ms p95={p95:.2}ms p99={p99:.2}ms probability={probability:.4}"
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let load_start = Instant::now();
    let bundle = SmartTurnBundle::<CpuRuntime>::from_dir(&args.model_dir, &device)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;

    println!("model_dir: {}", args.model_dir.display());
    println!("load_ms: {load_ms:.1}");
    println!("warmup: {WARMUP_RUNS}");
    println!("runs: {}", args.runs);

    if let Some(ref audio_path) = args.audio {
        let pcm = load_wav_mono_16k(audio_path)?;
        bench_clip("audio", &bundle, &client, &pcm, args.runs)?;
    } else {
        let pcm_short = synthesize_pcm(1.5);
        bench_clip("clip_1.5s", &bundle, &client, &pcm_short, args.runs)?;
        let pcm_long = synthesize_pcm(8.0);
        bench_clip("clip_8.0s", &bundle, &client, &pcm_long, args.runs)?;
    }

    Ok(())
}
