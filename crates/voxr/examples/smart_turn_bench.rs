//! Benchmark Smart Turn v3 end-of-turn classification latency on CPU.
//!
//! ```text
//! cargo run --release --features smart-turn --example smart_turn_bench -- \
//!     --model-dir /path/to/smart-turn [--gguf model.gguf] [--quant q8_0|q4_0|q4_k] \
//!     [--audio file.wav] [--runs 20]
//! ```

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use boostr::quant::QuantFormat;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use voxr::{SMART_TURN_SAMPLE_RATE, SmartTurnBundle, decode_wav, to_mono_at_rate};

const WARMUP_RUNS: usize = 3;
const DEFAULT_RUNS: usize = 20;

const SAFETENSORS_CANDIDATES: [&str; 5] = [
    "model.safetensors",
    "smart-turn-v3.2.safetensors",
    "smart-turn-v3.1.safetensors",
    "smart-turn-v3.0.safetensors",
    "smart-turn-v3.safetensors",
];

struct Args {
    model_dir: Option<PathBuf>,
    gguf: Option<PathBuf>,
    quant: Option<QuantFormat>,
    audio: Option<PathBuf>,
    runs: usize,
}

fn parse_quant_format(raw: &str) -> Result<QuantFormat, String> {
    match raw.to_ascii_lowercase().as_str() {
        "q8_0" => Ok(QuantFormat::Q8_0),
        "q4_0" => Ok(QuantFormat::Q4_0),
        "q4_k" | "q4k" => Ok(QuantFormat::Q4K),
        other => Err(format!(
            "unsupported --quant '{other}': expected q8_0, q4_0, or q4_k"
        )),
    }
}

fn parse_args() -> Result<Args, String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut model_dir: Option<PathBuf> = std::env::var_os("SMART_TURN_DIR").map(PathBuf::from);
    let mut gguf: Option<PathBuf> = None;
    let mut quant: Option<QuantFormat> = None;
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
            "--gguf" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--gguf requires a path".to_string())?;
                gguf = Some(PathBuf::from(val));
            }
            "--quant" => {
                i += 1;
                let val = argv
                    .get(i)
                    .ok_or_else(|| "--quant requires one of q8_0, q4_0, q4_k".to_string())?;
                quant = Some(parse_quant_format(val)?);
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

    if model_dir.is_none() && quant.is_some() {
        return Err(
            "--quant requires --model-dir PATH (or SMART_TURN_DIR) pointing to a SafeTensors checkpoint"
                .to_string(),
        );
    }
    if model_dir.is_none() && gguf.is_none() {
        return Err(
            "missing model path: pass --model-dir PATH (or SMART_TURN_DIR) and/or --gguf PATH"
                .to_string(),
        );
    }

    Ok(Args {
        model_dir,
        gguf,
        quant,
        audio,
        runs,
    })
}

fn is_extension(path: &Path, ext: &str) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn dir_has_safetensors(dir: &Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|entries| {
        entries
            .flatten()
            .map(|e| e.path())
            .any(|p| p.is_file() && is_extension(&p, "safetensors"))
    })
}

fn baseline_tag(model_dir: &Path, bundle: &SmartTurnBundle<CpuRuntime>) -> String {
    let is_gguf = if model_dir.is_file() {
        is_extension(model_dir, "gguf")
    } else {
        !dir_has_safetensors(model_dir)
    };
    if is_gguf {
        "gguf".to_string()
    } else {
        format!("{:?}", bundle.mel_dtype()).to_ascii_lowercase()
    }
}

fn resolve_safetensors(path: &Path) -> Result<PathBuf, String> {
    if path.is_file() {
        if is_extension(path, "gguf") {
            return Err(format!(
                "--quant requires a .safetensors checkpoint, got {}",
                path.display()
            ));
        }
        return Ok(path.to_path_buf());
    }
    if !path.is_dir() {
        return Err(format!(
            "SafeTensors path does not exist: {}",
            path.display()
        ));
    }
    for name in SAFETENSORS_CANDIDATES {
        let candidate = path.join(name);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let mut matches = Vec::new();
    let entries =
        std::fs::read_dir(path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    for entry in entries {
        let entry_path = entry
            .map_err(|e| format!("reading {}: {e}", path.display()))?
            .path();
        if entry_path.is_file() && is_extension(&entry_path, "safetensors") {
            matches.push(entry_path);
        }
    }
    matches.sort();
    match matches.as_slice() {
        [single] => Ok(single.clone()),
        [] => Err(format!(
            "no *.safetensors checkpoint found in {}",
            path.display()
        )),
        many => Err(format!(
            "multiple *.safetensors files found in {} ({}); pass the file directly",
            path.display(),
            many.iter()
                .filter_map(|p| p.file_name().and_then(|n| n.to_str()))
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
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
    baseline_prob: Option<f32>,
) -> Result<f32, Box<dyn std::error::Error>> {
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
    if let Some(ref_prob) = baseline_prob {
        let abs_diff = (probability - ref_prob).abs();
        println!(
            "{label}: audio_s={audio_s:.2} p50={p50:.2}ms p95={p95:.2}ms p99={p99:.2}ms probability={probability:.4} abs_diff={abs_diff:.6}"
        );
    } else {
        println!(
            "{label}: audio_s={audio_s:.2} p50={p50:.2}ms p95={p95:.2}ms p99={p99:.2}ms probability={probability:.4}"
        );
    }
    Ok(probability)
}

fn bench_variants(
    clip_label: &str,
    baseline: Option<(&str, &SmartTurnBundle<CpuRuntime>)>,
    quant: Option<(QuantFormat, &SmartTurnBundle<CpuRuntime>)>,
    gguf: Option<&SmartTurnBundle<CpuRuntime>>,
    client: &<CpuRuntime as Runtime>::Client,
    pcm: &[f32],
    runs: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let baseline_prob = match baseline {
        Some((tag, bundle)) => Some(bench_clip(
            &format!("{clip_label} [{tag}]"),
            bundle,
            client,
            pcm,
            runs,
            None,
        )?),
        None => None,
    };
    if let Some((fmt, bundle)) = quant {
        bench_clip(
            &format!("{clip_label} [quant:{}]", fmt.name()),
            bundle,
            client,
            pcm,
            runs,
            baseline_prob,
        )?;
    }
    if let Some(bundle) = gguf {
        bench_clip(
            &format!("{clip_label} [gguf]"),
            bundle,
            client,
            pcm,
            runs,
            baseline_prob,
        )?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args()?;

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    println!("warmup: {WARMUP_RUNS}");
    println!("runs: {}", args.runs);

    let (baseline, quant_st_path) = if let Some(ref model_dir) = args.model_dir {
        if args.quant.is_some() {
            let st_path = resolve_safetensors(model_dir)?;
            let load_start = Instant::now();
            let bundle = SmartTurnBundle::<CpuRuntime>::from_safetensors(&st_path, &device)?;
            let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            let tag = format!("{:?}", bundle.mel_dtype()).to_ascii_lowercase();
            println!("model_dir: {}", model_dir.display());
            println!("baseline_load_ms: {load_ms:.1}");
            (Some((tag, bundle)), Some(st_path))
        } else {
            let load_start = Instant::now();
            let bundle = SmartTurnBundle::<CpuRuntime>::from_dir(model_dir, &device)?;
            let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            let tag = baseline_tag(model_dir, &bundle);
            println!("model_dir: {}", model_dir.display());
            println!("baseline_load_ms: {load_ms:.1}");
            (Some((tag, bundle)), None)
        }
    } else {
        (None, None)
    };

    let quant_bundle = if let Some(format) = args.quant {
        let st_path = quant_st_path
            .as_deref()
            .ok_or("--quant requires --model-dir")?;
        let load_start = Instant::now();
        let bundle = SmartTurnBundle::<CpuRuntime>::from_safetensors_quantized(
            st_path, format, &device, &client,
        )?;
        let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
        println!("quant_format: {}", format.name());
        println!("quant_load_ms: {load_ms:.1}");
        Some((format, bundle))
    } else {
        None
    };

    let gguf_bundle = if let Some(ref gguf_path) = args.gguf {
        let load_start = Instant::now();
        let bundle = SmartTurnBundle::<CpuRuntime>::from_gguf(gguf_path, &device)?;
        let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
        println!("gguf: {}", gguf_path.display());
        println!("gguf_load_ms: {load_ms:.1}");
        Some(bundle)
    } else {
        None
    };

    let baseline_ref = baseline.as_ref().map(|(tag, b)| (tag.as_str(), b));
    let quant_ref = quant_bundle.as_ref().map(|(fmt, b)| (*fmt, b));

    if let Some(ref audio_path) = args.audio {
        let pcm = load_wav_mono_16k(audio_path)?;
        bench_variants(
            "audio",
            baseline_ref,
            quant_ref,
            gguf_bundle.as_ref(),
            &client,
            &pcm,
            args.runs,
        )?;
    } else {
        let pcm_short = synthesize_pcm(1.5);
        bench_variants(
            "clip_1.5s",
            baseline_ref,
            quant_ref,
            gguf_bundle.as_ref(),
            &client,
            &pcm_short,
            args.runs,
        )?;
        let pcm_long = synthesize_pcm(8.0);
        bench_variants(
            "clip_8.0s",
            baseline_ref,
            quant_ref,
            gguf_bundle.as_ref(),
            &client,
            &pcm_long,
            args.runs,
        )?;
    }

    Ok(())
}
