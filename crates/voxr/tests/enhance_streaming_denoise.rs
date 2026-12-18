use std::f64::consts::TAU;
use std::time::Instant;

use voxr::enhance::{HighpassFilter, StreamingDenoiser, StreamingDenoiserOptions};

mod common;
use common::hiss;

const RATE: u32 = 16_000;

fn voiced_at_rate(i: usize, rate: u32, amp: f32) -> f32 {
    let t = (i as f64) / (rate as f64);
    let mut v = 0.0;
    for h in 1..=5 {
        v += (1.0 / (h as f64)) * (TAU * 150.0 * (h as f64) * t).sin();
    }
    (v * (amp as f64) / 2.28) as f32
}

fn voiced_16k(i: usize, amp: f32) -> f32 {
    voiced_at_rate(i, RATE, amp)
}

fn pink_noise(n: usize, target_rms: f64, seed: u64) -> Vec<f32> {
    let white = hiss(n, 1.0, seed);
    let mut raw = Vec::with_capacity(n);
    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) =
        (0.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &w in &white {
        let w = w as f64;
        b0 = 0.99886 * b0 + w * 0.0555179;
        b1 = 0.99332 * b1 + w * 0.0750759;
        b2 = 0.96900 * b2 + w * 0.1538520;
        b3 = 0.86650 * b3 + w * 0.3104856;
        b4 = 0.55000 * b4 + w * 0.5329522;
        b5 = -0.7616 * b5 - w * 0.0168980;
        let pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
        b6 = w * 0.115926;
        raw.push(pink);
    }
    let rms = (raw.iter().map(|&x| x * x).sum::<f64>() / (n as f64)).sqrt();
    let scale = if rms > 0.0 { target_rms / rms } else { 0.0 };
    raw.into_iter().map(|x| (x * scale) as f32).collect()
}

fn fan_noise(n: usize, seed: u64) -> Vec<f32> {
    let white = hiss(n, 1.0, seed);
    let mut out = Vec::with_capacity(n);
    let mut lp = 0.0f64;
    for (i, &w) in white.iter().enumerate() {
        let t = (i as f64) / (RATE as f64);
        lp = 0.96 * lp + 0.04 * (w as f64);
        let hum = 0.045 * (TAU * 60.0 * t).sin()
            + 0.030 * (TAU * 120.0 * t).sin()
            + 0.018 * (TAU * 240.0 * t).sin();
        out.push((lp * 0.25 + hum) as f32);
    }
    out
}

/// Speech active windows: 0.4s pause, 0.8s speech, repeated.
fn is_speech_at_rate(i: usize, rate: u32) -> bool {
    let pause = (rate as usize) * 2 / 5;
    let phrase = (rate as usize) * 4 / 5;
    let cycle = pause + phrase;
    (i % cycle) >= pause
}

fn build_take_at_rate(n: usize, rate: u32, voice_amp: f32, noise: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut clean = Vec::with_capacity(n);
    let mut noisy = Vec::with_capacity(n);
    for (i, &noise_sample) in noise.iter().enumerate().take(n) {
        let v = if is_speech_at_rate(i, rate) {
            voiced_at_rate(i, rate, voice_amp)
        } else {
            0.0
        };
        clean.push(v);
        noisy.push(v + noise_sample);
    }
    (clean, noisy)
}

fn build_take(n: usize, voice_amp: f32, noise: &[f32]) -> (Vec<f32>, Vec<f32>) {
    build_take_at_rate(n, RATE, voice_amp, noise)
}

fn run_chunked(denoiser: &mut StreamingDenoiser, input: &[f32], chunk_size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(input.len());
    for chunk in input.chunks(chunk_size) {
        out.extend_from_slice(&denoiser.process_chunk(chunk));
    }
    out
}

fn rms_db(s: &[f32]) -> f64 {
    let p = s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (s.len().max(1) as f64);
    if p > 0.0 {
        10.0 * p.log10()
    } else {
        f64::NEG_INFINITY
    }
}

fn rms_db_selected_at_rate(
    s: &[f32],
    rate: u32,
    delay: usize,
    pad: usize,
    want_speech: bool,
) -> f64 {
    let sel: Vec<f32> = (pad..(s.len().saturating_sub(delay + pad)))
        .filter(|&i| {
            is_speech_at_rate(i, rate) == want_speech
                && is_speech_at_rate(i - pad, rate) == want_speech
                && is_speech_at_rate(i + pad, rate) == want_speech
        })
        .map(|i| s[i + delay])
        .collect();
    rms_db(&sel)
}

fn rms_db_selected(s: &[f32], delay: usize, pad: usize, want_speech: bool) -> f64 {
    rms_db_selected_at_rate(s, RATE, delay, pad, want_speech)
}

fn tone_amplitude_selected_at_rate(
    s: &[f32],
    rate: u32,
    delay: usize,
    pad: usize,
    freq_hz: f64,
) -> f64 {
    let (mut re, mut im, mut count) = (0.0f64, 0.0f64, 0usize);
    for i in pad..(s.len().saturating_sub(delay + pad)) {
        if is_speech_at_rate(i, rate)
            && is_speech_at_rate(i - pad, rate)
            && is_speech_at_rate(i + pad, rate)
        {
            let th = TAU * freq_hz * (i as f64) / (rate as f64);
            let x = s[i + delay] as f64;
            re += x * th.cos();
            im += x * th.sin();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        (re * re + im * im).sqrt() / (count as f64)
    }
}

fn tone_amplitude_selected(s: &[f32], delay: usize, pad: usize, freq_hz: f64) -> f64 {
    tone_amplitude_selected_at_rate(s, RATE, delay, pad, freq_hz)
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len()) as f64;
    let mean_a = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_b = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let (mut num, mut da, mut db) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = (x as f64) - mean_a;
        let dy = (y as f64) - mean_b;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    num / (da * db).sqrt()
}

#[test]
fn pink_noise_5db_and_10db_suppress_pauses_and_improve_snr() {
    let n = (RATE as usize) * 4; // 4.0 s
    let speech_only: Vec<f32> = (0..n).map(|i| voiced_16k(i, 0.3)).collect();
    let speech_rms = (speech_only
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / (n as f64))
        .sqrt();

    for snr_db in [5.0f64, 10.0f64] {
        let noise_rms = speech_rms / 10.0_f64.powf(snr_db / 20.0);
        let noise = pink_noise(n, noise_rms, 100 + snr_db as u64);
        let (clean, noisy) = build_take(n, 0.3, &noise);

        let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
        let out = run_chunked(&mut denoiser, &noisy, 512);
        assert_eq!(out.len(), noisy.len());

        let delay = denoiser.algorithmic_delay_samples();
        let pad = 1024;
        let quiet_in = rms_db_selected(&noisy, 0, pad, false);
        let quiet_out = rms_db_selected(&out, delay, pad, false);
        let pause_drop = quiet_in - quiet_out;
        assert!(
            pause_drop >= 10.0,
            "pink {snr_db} dB pause drop {pause_drop:.2} dB < 10 dB ({quiet_in:.1} -> {quiet_out:.1})"
        );

        let f0_in = tone_amplitude_selected(&clean, 0, pad, 150.0);
        let f0_out = tone_amplitude_selected(&out, delay, pad, 150.0);
        let f0_loss_db = 20.0 * (f0_in / f0_out).log10();
        assert!(
            f0_loss_db < 3.0,
            "pink {snr_db} dB 150 Hz fundamental loss {f0_loss_db:.2} dB >= 3 dB"
        );

        // Compare residual error against HPF-aligned clean speech to verify SNR gain.
        let mut hp = HighpassFilter::new(RATE, 75.0).expect("hp");
        let clean_hp = hp.process_chunk(&clean);
        let err_before: Vec<f32> = (pad..(n - delay - pad))
            .map(|i| noisy[i] - clean[i])
            .collect();
        let err_after: Vec<f32> = (pad..(n - delay - pad))
            .map(|i| out[i + delay] - clean_hp[i])
            .collect();
        let snr_gain = rms_db(&err_before) - rms_db(&err_after);
        assert!(
            snr_gain > 3.0,
            "pink {snr_db} dB error reduction {snr_gain:.2} dB <= 3 dB"
        );
    }
}

#[test]
fn fan_noise_rumble_and_hum_are_attenuated_while_speech_survives() {
    let n = (RATE as usize) * 4;
    let noise = fan_noise(n, 42);
    let (clean, noisy) = build_take(n, 0.3, &noise);

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &noisy, 512);
    let delay = denoiser.algorithmic_delay_samples();
    let pad = 1024;

    let quiet_in = rms_db_selected(&noisy, 0, pad, false);
    let quiet_out = rms_db_selected(&out, delay, pad, false);
    let pause_drop = quiet_in - quiet_out;
    assert!(
        pause_drop >= 10.0,
        "fan noise pause drop {pause_drop:.2} dB < 10 dB ({quiet_in:.1} -> {quiet_out:.1})"
    );

    for freq in [150.0, 300.0] {
        let amp_in = tone_amplitude_selected(&clean, 0, pad, freq);
        let amp_out = tone_amplitude_selected(&out, delay, pad, freq);
        let loss_db = 20.0 * (amp_in / amp_out).log10();
        assert!(
            loss_db < 3.0,
            "fan noise {freq} Hz speech loss {loss_db:.2} dB >= 3 dB"
        );
    }
}

#[test]
fn keyboard_clicks_during_pauses_do_not_corrupt_speech_or_noise_floor() {
    let n = (RATE as usize) * 4;
    let mut noise = pink_noise(n, 0.03, 99);
    // Inject sharp keyboard clicks inside pauses (0.15 s and 1.35 s).
    for click_start in [(RATE as usize) * 15 / 100, (RATE as usize) * 135 / 100] {
        for k in 0..320 {
            let idx = click_start + k;
            if idx < n {
                let t = (k as f64) / (RATE as f64);
                let click = 0.6 * (-t / 0.003).exp() * (TAU * 2200.0 * t).sin();
                noise[idx] += click as f32;
            }
        }
    }
    let (clean, noisy) = build_take(n, 0.3, &noise);

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &noisy, 512);
    let delay = denoiser.algorithmic_delay_samples();
    let pad = 1024;

    // Speech after the clicks must keep its fundamental.
    let f0_in = tone_amplitude_selected(&clean, 0, pad, 150.0);
    let f0_out = tone_amplitude_selected(&out, delay, pad, 150.0);
    let f0_loss_db = 20.0 * (f0_in / f0_out).log10();
    assert!(
        f0_loss_db < 3.0,
        "post-click speech fundamental loss {f0_loss_db:.2} dB >= 3 dB"
    );

    // Pause region well after the second click (2.55 s .. 2.75 s) must stay quiet.
    let post_click_start = (RATE as usize) * 255 / 100;
    let post_click_end = (RATE as usize) * 275 / 100;
    let in_pause = rms_db(&noisy[post_click_start..post_click_end]);
    let out_pause = rms_db(&out[post_click_start + delay..post_click_end + delay]);
    assert!(
        in_pause - out_pause >= 10.0,
        "post-click pause suppression degraded: {:.2} dB ({in_pause:.1} -> {out_pause:.1})",
        in_pause - out_pause
    );
}

#[test]
fn clean_speech_passthrough_preserves_level_and_waveform() {
    let n = (RATE as usize) * 4;
    let zero_noise = vec![0.0f32; n];
    let (clean, _) = build_take(n, 0.3, &zero_noise);

    // Default options with 75 Hz HPF: compare level and HPF-aligned waveform correlation.
    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &clean, 512);
    let delay = denoiser.algorithmic_delay_samples();
    let pad = 1024;

    let in_rms = rms_db_selected(&clean, 0, pad, true);
    let out_rms = rms_db_selected(&out, delay, pad, true);
    assert!(
        (in_rms - out_rms).abs() < 1.5,
        "clean speech RMS drift {:.2} dB >= 1.5 dB ({in_rms:.2} -> {out_rms:.2})",
        in_rms - out_rms
    );

    let mut hp = HighpassFilter::new(RATE, 75.0).expect("hp");
    let clean_hp = hp.process_chunk(&clean);
    let corr_hp = pearson_corr(&clean_hp[..(n - delay)], &out[delay..]);
    assert!(
        corr_hp > 0.95,
        "clean speech correlation (HPF-aligned) too low: {corr_hp:.4}"
    );

    // With HPF disabled, raw clean waveform correlation must also be near 1.0.
    let mut no_hp = StreamingDenoiser::new(
        RATE,
        StreamingDenoiserOptions {
            highpass_hz: None,
            ..Default::default()
        },
    )
    .expect("no-hp denoiser");
    let out_no_hp = run_chunked(&mut no_hp, &clean, 512);
    let corr_raw = pearson_corr(&clean[..(n - delay)], &out_no_hp[delay..]);
    assert!(
        corr_raw > 0.98,
        "clean speech raw correlation (no HPF) too low: {corr_raw:.4}"
    );
}

#[test]
fn trailing_prosody_decay_is_preserved_without_abrupt_gating() {
    // 0.3 s quiet floor -> 0.5 s steady voiced -> 0.2 s -20 dB exponential decay -> 0.4 s floor.
    let lead = (RATE as usize) * 3 / 10;
    let steady = (RATE as usize) * 5 / 10;
    let decay = (RATE as usize) * 2 / 10; // 3200 samples = 200 ms
    let tail_sil = (RATE as usize) * 4 / 10;
    let n = lead + steady + decay + tail_sil;

    let mut signal = pink_noise(n, 0.002, 77); // ~ -54 dBFS room floor
    for i in 0..steady {
        signal[lead + i] += voiced_16k(i, 0.3);
    }
    for i in 0..decay {
        let frac = (i as f64) / (decay as f64);
        // -20 dB over 200 ms => amplitude * 10^(-frac)
        let amp = 0.3 * 10.0_f64.powf(-frac);
        signal[lead + steady + i] += voiced_16k(steady + i, amp as f32);
    }

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &signal, 512);
    let delay = denoiser.algorithmic_delay_samples();

    // Check the last 60 ms of the decaying prosody tail.
    let check_start = lead + steady + decay - (RATE as usize) * 60 / 1000;
    let check_end = lead + steady + decay;
    let tail_in_db = rms_db(&signal[check_start..check_end]);
    let tail_out_db = rms_db(&out[check_start + delay..check_end + delay]);
    assert!(
        (tail_in_db - tail_out_db).abs() < 3.0,
        "trailing prosody tail attenuated by {:.2} dB ({tail_in_db:.1} -> {tail_out_db:.1})",
        tail_in_db - tail_out_db
    );
}

#[test]
fn edge_cases_silence_short_chunks_empty_clipping_and_reset() {
    // 1. Digital silence stays finite zeros.
    let mut d = StreamingDenoiser::new_16k().expect("denoiser");
    let silence = vec![0.0f32; 4096];
    let sil_out = run_chunked(&mut d, &silence, 512);
    assert_eq!(sil_out.len(), silence.len());
    assert!(sil_out.iter().all(|&x| x.is_finite() && x == 0.0));

    // 2. Empty chunks and process_chunk_into length check.
    assert!(d.process_chunk(&[]).is_empty());
    assert!(d.process_chunk_into(&[], &mut []).is_ok());
    let mut wrong_out = [0.0f32; 3];
    assert!(d.process_chunk_into(&[0.1, 0.2], &mut wrong_out).is_err());

    // 3. Short arbitrary chunks (including 0, 1, 17, 64, 128, 255) match 512-sample output bit-for-bit.
    let n = 4096;
    let noise = pink_noise(n, 0.04, 123);
    let (_, input) = build_take(n, 0.3, &noise);

    let mut d_ref = StreamingDenoiser::new_16k().expect("ref denoiser");
    let ref_out = run_chunked(&mut d_ref, &input, 512);

    let mut d_short = StreamingDenoiser::new_16k().expect("short denoiser");
    let chunk_sizes = [0usize, 1, 17, 64, 128, 255, 1, 3, 19, 256, 7, 512];
    let mut short_out = Vec::with_capacity(n);
    let mut pos = 0usize;
    let mut size_idx = 0usize;
    let mut scratch = vec![0.0f32; 512];
    while pos < n {
        let len = chunk_sizes[size_idx % chunk_sizes.len()].min(n - pos);
        size_idx += 1;
        if len == 0 {
            d_short
                .process_chunk_into(&[], &mut [])
                .expect("empty chunk");
            continue;
        }
        d_short
            .process_chunk_into(&input[pos..pos + len], &mut scratch[..len])
            .expect("short chunk");
        short_out.extend_from_slice(&scratch[..len]);
        pos += len;
    }
    assert_eq!(short_out.len(), ref_out.len());
    for (idx, (&a, &b)) in short_out.iter().zip(ref_out.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "short chunk mismatch at sample {idx}: {a} vs {b}"
        );
    }

    // 4. Reset guarantees bit-exact repeatability.
    d_ref.reset();
    let second_out = run_chunked(&mut d_ref, &input, 512);
    for (idx, (&a, &b)) in ref_out.iter().zip(second_out.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "post-reset mismatch at sample {idx}: {a} vs {b}"
        );
    }

    // 5. Full-scale clipping and non-finite samples remain finite.
    d_ref.reset();
    let mut extreme: Vec<f32> = (0..2048)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    extreme[100] = f32::NAN;
    extreme[200] = f32::INFINITY;
    extreme[300] = f32::NEG_INFINITY;
    let extreme_out = run_chunked(&mut d_ref, &extreme, 512);
    assert!(extreme_out.iter().all(|&x| x.is_finite()));
}

#[test]
fn per_chunk_512_latency_is_under_2ms() {
    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let noise = pink_noise(512, 0.05, 55);
    let chunk: Vec<f32> = (0..512).map(|i| voiced_16k(i, 0.3) + noise[i]).collect();
    let mut out = [0.0f32; 512];

    for _ in 0..10 {
        denoiser
            .process_chunk_into(&chunk, &mut out)
            .expect("warmup");
    }

    let iters = 200usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        denoiser
            .process_chunk_into(&chunk, &mut out)
            .expect("bench chunk");
    }
    let mean_ms = (t0.elapsed().as_secs_f64() * 1000.0) / (iters as f64);
    assert!(
        mean_ms < 2.0,
        "mean 512-sample chunk latency {mean_ms:.3} ms >= 2.0 ms"
    );
}

#[cfg(feature = "vad")]
#[test]
fn silero_vad_fewer_false_triggers_on_noise_without_missing_speech() {
    use numr::runtime::cpu::CpuRuntime;
    use voxr::vad::{VadStreamEvent, VadStreamGate, VadStreamOptions};

    let Some(path) = common::model_fixture(
        "SILERO_VAD_WEIGHTS",
        "silero-vad/silero_vad_16k.safetensors",
    ) else {
        common::skip_notice("Silero VAD weights", "SILERO_VAD_WEIGHTS");
        return;
    };

    let (client, device) = common::cpu_setup();
    let mut vad_raw =
        VadStreamGate::<CpuRuntime>::from_dir(&path, device.clone(), VadStreamOptions::default())
            .expect("load vad_raw");
    let mut vad_clean =
        VadStreamGate::<CpuRuntime>::from_dir(&path, device, VadStreamOptions::default())
            .expect("load vad_clean");

    // 1. 2 seconds of 5 dB-level pink+fan noise only: denoising must not increase false triggers.
    let n_noise = (RATE as usize) * 2;
    let p_noise = pink_noise(n_noise, 0.075, 301);
    let f_noise = fan_noise(n_noise, 302);
    let noise_only: Vec<f32> = p_noise
        .iter()
        .zip(f_noise.iter())
        .map(|(&a, &b)| a + b)
        .collect();

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let mut denoised_buf = [0.0f32; 512];
    let mut raw_speech_chunks = 0usize;
    let mut den_speech_chunks = 0usize;

    for chunk in noise_only.as_chunks::<512>().0 {
        let ev_raw = vad_raw.process_chunk(&client, chunk).expect("vad raw");
        if matches!(
            ev_raw,
            VadStreamEvent::SpeechStart { .. } | VadStreamEvent::SpeechChunk { .. }
        ) {
            raw_speech_chunks += 1;
        }

        denoiser
            .process_chunk_into(chunk, &mut denoised_buf)
            .expect("denoise");
        let ev_den = vad_clean
            .process_chunk(&client, &denoised_buf)
            .expect("vad denoised");
        if matches!(
            ev_den,
            VadStreamEvent::SpeechStart { .. } | VadStreamEvent::SpeechChunk { .. }
        ) {
            den_speech_chunks += 1;
        }
    }
    assert!(
        den_speech_chunks <= raw_speech_chunks,
        "denoising increased VAD false triggers: {den_speech_chunks} > {raw_speech_chunks}"
    );

    // 2. Clean formant-rich speech burst after 0.5 s pause must still trigger SpeechStart.
    denoiser.reset();
    vad_clean.reset().expect("reset vad");
    let n_speech = (RATE as usize) * 2;
    let mut speech_take = vec![0.0f32; n_speech];
    let speech_start = RATE as usize / 2;
    let speech_end = (RATE as usize) * 3 / 2;
    for (offset, slot) in speech_take[speech_start..speech_end].iter_mut().enumerate() {
        let i = speech_start + offset;
        let t = (i as f64) / (RATE as f64);
        let env = 0.5 + 0.5 * (TAU * 3.5 * t).sin();
        let mut s = 0.0;
        for h in 1..=16 {
            let f = 140.0 * (h as f64);
            let formant = (-((f - 600.0) / 250.0).powi(2)).exp()
                + 0.7 * (-((f - 1700.0) / 350.0).powi(2)).exp();
            s += formant * (TAU * f * t).sin();
        }
        *slot = (0.18 * env * s) as f32;
    }

    let mut triggered = false;
    for chunk in speech_take.as_chunks::<512>().0 {
        denoiser
            .process_chunk_into(chunk, &mut denoised_buf)
            .expect("denoise speech");
        let ev = vad_clean
            .process_chunk(&client, &denoised_buf)
            .expect("vad speech");
        if matches!(ev, VadStreamEvent::SpeechStart { .. }) {
            triggered = true;
        }
    }
    assert!(
        triggered,
        "denoised clean speech failed to trigger VAD SpeechStart"
    );
}

#[test]
fn muted_start_recovers_and_attenuates_5db_pink_noise_pauses() {
    let mute_len = RATE as usize; // 1.0 s of digital zeros
    let take_len = (RATE as usize) * 4;
    let speech_only: Vec<f32> = (0..take_len).map(|i| voiced_16k(i, 0.3)).collect();
    let speech_rms = (speech_only
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / (take_len as f64))
        .sqrt();
    let noise_rms = speech_rms / 10.0_f64.powf(5.0 / 20.0);
    let noise = pink_noise(take_len, noise_rms, 501);
    let (clean, noisy) = build_take(take_len, 0.3, &noise);

    let mut full_input = vec![0.0f32; mute_len];
    full_input.extend_from_slice(&noisy);

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &full_input, 512);
    assert_eq!(out.len(), full_input.len());
    assert!(
        out[..mute_len].iter().all(|&x| x.is_finite() && x == 0.0),
        "muted prefix must remain finite digital zeros"
    );

    let delay = denoiser.algorithmic_delay_samples();
    let pad = 1024;
    // Allow 1.5 s after mute ends so the 1.0 s digital-zero mute ages out of min_tracker.
    let settle = (RATE as usize) * 3 / 2;
    let pause_in: Vec<f32> = (settle..(take_len - delay - pad))
        .filter(|&i| {
            !is_speech_at_rate(i, RATE)
                && !is_speech_at_rate(i - pad, RATE)
                && !is_speech_at_rate(i + pad, RATE)
        })
        .map(|i| noisy[i])
        .collect();
    let pause_out: Vec<f32> = (settle..(take_len - delay - pad))
        .filter(|&i| {
            !is_speech_at_rate(i, RATE)
                && !is_speech_at_rate(i - pad, RATE)
                && !is_speech_at_rate(i + pad, RATE)
        })
        .map(|i| out[mute_len + i + delay])
        .collect();
    let quiet_in = rms_db(&pause_in);
    let quiet_out = rms_db(&pause_out);
    let pause_drop = quiet_in - quiet_out;
    assert!(
        pause_drop >= 10.0,
        "post-mute 5 dB pink pause drop {pause_drop:.2} dB < 10 dB ({quiet_in:.1} -> {quiet_out:.1})"
    );

    let f0_in = tone_amplitude_selected(&clean, 0, pad, 150.0);
    let f0_out = tone_amplitude_selected(&out[mute_len..], delay, pad, 150.0);
    let f0_loss_db = 20.0 * (f0_in / f0_out).log10();
    assert!(
        f0_loss_db < 3.0,
        "post-mute 150 Hz fundamental loss {f0_loss_db:.2} dB >= 3 dB"
    );
}

#[test]
fn sudden_plus_10db_noise_step_adapts_and_attenuates_new_floor() {
    let r = RATE as usize;
    let n = r * 5; // 5.0 s
    let step_idx = r * 3 / 2; // 1.5 s: sudden +10 dB stationary pink noise step
    let quiet_rms = 0.01;
    let loud_rms = quiet_rms * 10.0_f64.sqrt(); // +10 dB power
    let base_noise = pink_noise(n, 1.0, 709);

    let mut noisy = vec![0.0f32; n];
    for i in 0..n {
        let scale = if i < step_idx { quiet_rms } else { loud_rms } as f32;
        let in_speech = (i >= r * 4 / 10 && i < r * 12 / 10)
            || (i >= r * 19 / 10 && i < r * 27 / 10)
            || (i >= r * 31 / 10 && i < r * 39 / 10);
        let v = if in_speech { voiced_16k(i, 0.3) } else { 0.0 };
        noisy[i] = v + base_noise[i] * scale;
    }

    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let out = run_chunked(&mut denoiser, &noisy, 512);
    let delay = denoiser.algorithmic_delay_samples();

    // Pause in [4.0 s .. 4.8 s] (2.5 s .. 3.3 s after the +10 dB step).
    let pause_start = r * 4;
    let pause_end = r * 48 / 10;
    let in_pause = rms_db(&noisy[pause_start..pause_end]);
    let out_pause = rms_db(&out[pause_start + delay..pause_end + delay]);
    let pause_drop = in_pause - out_pause;
    assert!(
        pause_drop >= 10.0,
        "post-step +10 dB pause drop {pause_drop:.2} dB < 10 dB ({in_pause:.1} -> {out_pause:.1})"
    );
}

#[test]
fn streaming_48khz_suppresses_pauses_and_preserves_speech() {
    let rate = 48_000u32;
    let n = (rate as usize) * 4;
    let speech_only: Vec<f32> = (0..n).map(|i| voiced_at_rate(i, rate, 0.3)).collect();
    let speech_rms = (speech_only
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / (n as f64))
        .sqrt();
    let noise_rms = speech_rms / 10.0_f64.powf(5.0 / 20.0);
    let noise = pink_noise(n, noise_rms, 4800);
    let (clean, noisy) = build_take_at_rate(n, rate, 0.3, &noise);

    let mut denoiser =
        StreamingDenoiser::new(rate, StreamingDenoiserOptions::default()).expect("48k denoiser");
    assert_eq!(denoiser.algorithmic_delay_samples(), 1024);
    let out = run_chunked(&mut denoiser, &noisy, 1024);
    assert_eq!(out.len(), noisy.len());

    let delay = denoiser.algorithmic_delay_samples();
    let pad = 3072;
    let quiet_in = rms_db_selected_at_rate(&noisy, rate, 0, pad, false);
    let quiet_out = rms_db_selected_at_rate(&out, rate, delay, pad, false);
    let pause_drop = quiet_in - quiet_out;
    assert!(
        pause_drop >= 10.0,
        "48 kHz pink 5 dB pause drop {pause_drop:.2} dB < 10 dB ({quiet_in:.1} -> {quiet_out:.1})"
    );

    let f0_in = tone_amplitude_selected_at_rate(&clean, rate, 0, pad, 150.0);
    let f0_out = tone_amplitude_selected_at_rate(&out, rate, delay, pad, 150.0);
    let f0_loss_db = 20.0 * (f0_in / f0_out).log10();
    assert!(
        f0_loss_db < 3.0,
        "48 kHz 150 Hz fundamental loss {f0_loss_db:.2} dB >= 3 dB"
    );
}

#[test]
fn flush_drains_algorithmic_delay_and_resets_cleanly() {
    let mut denoiser = StreamingDenoiser::new_16k().expect("denoiser");
    let delay = denoiser.algorithmic_delay_samples();

    // Non-hop-aligned take ending in active speech so tail carries energy.
    let n = (RATE as usize) / 2 + 137;
    let input: Vec<f32> = (0..n).map(|i| voiced_16k(i, 0.3)).collect();

    let out1 = run_chunked(&mut denoiser, &input, 300);
    assert_eq!(out1.len(), input.len());
    let tail1 = denoiser.flush();
    assert_eq!(tail1.len(), delay);
    assert!(tail1.iter().all(|x| x.is_finite()));
    let tail_peak = tail1.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    assert!(
        tail_peak > 0.05,
        "flushed tail failed to carry trailing speech energy: peak={tail_peak}"
    );

    // flush() reset the denoiser cleanly, so a second identical run is bit-exact.
    let out2 = run_chunked(&mut denoiser, &input, 300);
    let tail2 = denoiser.flush();
    for (i, (&a, &b)) in out1
        .iter()
        .chain(tail1.iter())
        .zip(out2.iter().chain(tail2.iter()))
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "post-flush repeatability mismatch at sample {i}: {a} vs {b}"
        );
    }
}
