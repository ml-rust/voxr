//! Tests for `voxr::track_pitch`.
//!
//! Every signal is built here from a known pitch curve, so the expected value
//! is the curve itself.

use voxr::{TrackOptions, track_pitch};

const RATE: u32 = 24_000;

fn noise(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// Ten harmonics following `hz(seconds)`; silent where it returns 0.
fn voice(seconds: f64, breath: f32, hz: impl Fn(f64) -> f64) -> Vec<f32> {
    let (mut phase, mut state) = (0.0f64, 0x9E37_79B9_7F4A_7C15u64);
    (0..(seconds * f64::from(RATE)) as usize)
        .map(|i| {
            let f = hz(i as f64 / f64::from(RATE));
            phase += f / f64::from(RATE);
            let tone: f64 = (1..=10)
                .map(|h| (std::f64::consts::TAU * phase * f64::from(h)).sin() / f64::from(h))
                .sum();
            let tone = if f > 0.0 { 0.2 * tone as f32 } else { 0.0 };
            tone + breath * noise(&mut state)
        })
        .collect()
}

/// Share of frames in `from..to` seconds within 3% of the curve.
fn hits(x: &[f32], from: f64, to: f64, hz: impl Fn(f64) -> f64) -> f64 {
    let p = track_pitch(x, RATE, TrackOptions::default()).expect("track_pitch");
    let frames: Vec<bool> =
        p.f0.iter()
            .enumerate()
            .map(|(t, f)| ((t as f64 + 0.5) * p.hop_s, *f))
            .filter(|(s, _)| *s >= from && *s < to)
            .map(|(s, f)| f.is_some_and(|f| (f / hz(s) - 1.0).abs() < 0.03))
            .collect();
    frames.iter().filter(|x| **x).count() as f64 / frames.len() as f64
}

#[test]
fn follows_steady_voices_without_octave_slips() {
    for f in [75.0, 110.0, 220.0, 330.0, 440.0] {
        let x = voice(0.5, 0.01, |_| f);
        assert!(hits(&x, 0.03, 0.47, |_| f) > 0.98, "{f} Hz");
    }
}

#[test]
fn a_short_high_syllable_is_not_halved() {
    // A low speaker whose voice jumps up for one syllable and glides down in
    // it, so that two periods apart it repeats less well than one.
    let curve = |s: f64| {
        if (0.50..0.56).contains(&s) {
            300.0 * 2f64.powf(-(s - 0.50) * 5.0)
        } else {
            135.0
        }
    };
    let x = voice(1.0, 0.01, curve);
    assert!(hits(&x, 0.505, 0.555, curve) > 0.8);
    assert!(hits(&x, 0.03, 0.49, curve) > 0.98);
}

#[test]
fn follows_a_fast_glide() {
    // An octave and a half in a quarter of a second, a strong sentence accent.
    let curve = |s: f64| 130.0 * 2f64.powf(1.5 * (s / 0.25).min(1.0));
    let x = voice(0.25, 0.01, curve);
    assert!(hits(&x, 0.015, 0.235, curve) > 0.95);
}

#[test]
fn keeps_a_short_voiced_sound() {
    let curve = |s: f64| if (0.2..0.26).contains(&s) { 210.0 } else { 0.0 };
    let x = voice(0.5, 0.004, curve);
    assert!(hits(&x, 0.205, 0.255, |_| 210.0) > 0.85);
}

#[test]
fn does_not_slip_to_a_third_of_the_pitch() {
    // Every third period is louder, as in a creaky ending, so three
    // periods repeat better than one.
    let mut x = voice(1.0, 0.004, |_| 200.0);
    let period = RATE as usize / 200;
    for (i, v) in x.iter_mut().enumerate().skip(RATE as usize * 6 / 10) {
        if (i / period).is_multiple_of(3) {
            *v *= 2.5;
        }
    }
    let free = TrackOptions {
        range: 0.0,
        ..TrackOptions::default()
    };
    let slipped = track_pitch(&x, RATE, free).expect("track_pitch");
    let low = |f: &[Option<f64>]| f[125..195].iter().flatten().filter(|f| **f < 120.0).count();
    assert!(
        low(&slipped.f0) > 20,
        "the case no longer slips without the range"
    );
    assert!(hits(&x, 0.05, 0.97, |_| 200.0) > 0.95);
}

#[test]
fn noise_and_silence_have_no_pitch() {
    let hiss = voice(1.0, 0.2, |_| 0.0);
    let p = track_pitch(&hiss, RATE, TrackOptions::default()).expect("noise");
    let voiced = p.f0.iter().flatten().count();
    assert!(
        voiced * 20 < p.f0.len(),
        "{voiced} of {} noise frames voiced",
        p.f0.len()
    );
    let p = track_pitch(&vec![0.0; 12_000], RATE, TrackOptions::default()).expect("silence");
    assert_eq!(p.f0, vec![None; 100]);
}

#[test]
fn faint_hum_in_a_pause_is_not_voice() {
    let mut x = voice(0.4, 0.0, |_| 200.0);
    x.extend(voice(0.4, 0.0, |_| 100.0).iter().map(|v| v * 0.001));
    let p = track_pitch(&x, RATE, TrackOptions::default()).expect("track_pitch");
    assert!(p.f0[90..150].iter().all(Option::is_none));
}

#[test]
fn rejects_bad_arguments() {
    let (x, d) = (vec![0.1f32; 2400], TrackOptions::default());
    assert!(track_pitch(&[], RATE, d).is_err());
    assert!(track_pitch(&x, 0, d).is_err());
    for bad in [
        TrackOptions { min_hz: 0.0, ..d },
        TrackOptions { max_hz: 50.0, ..d },
        TrackOptions {
            max_hz: 3000.0,
            ..d
        },
        TrackOptions { hop_s: 0.0, ..d },
        TrackOptions {
            hop_s: f64::NAN,
            ..d
        },
    ] {
        assert!(track_pitch(&x, RATE, bad).is_err(), "{bad:?}");
    }
    // Shorter than one period still answers.
    assert!(track_pitch(&x[..150], RATE, d).is_ok());
}

/// Decaying 600 Hz rings at the given moments, seconds.
fn pulses(seconds: f64, at: &[f64], breath: f32) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    (0..(seconds * f64::from(RATE)) as usize)
        .map(|i| {
            let s = i as f64 / f64::from(RATE);
            let v: f64 = at
                .iter()
                .filter(|a| s >= **a)
                .map(|a| (-(s - a) * 500.0).exp() * (std::f64::consts::TAU * 600.0 * (s - a)).sin())
                .sum();
            0.3 * v as f32 + breath * noise(&mut state)
        })
        .collect()
}

#[test]
fn finds_creaky_voice_only_when_asked() {
    // Gaps of 17 to 31 ms, no two neighbours alike.
    let at = [0.10, 0.117, 0.141, 0.160, 0.191, 0.213, 0.240];
    let x = pulses(0.4, &at, 0.0005);
    let plain = track_pitch(&x, RATE, TrackOptions::default()).expect("track_pitch");
    assert!(plain.creak.iter().all(|c| !c));

    let opts = TrackOptions {
        creak: true,
        ..Default::default()
    };
    let p = track_pitch(&x, RATE, opts).expect("track_pitch");
    let inside: Vec<usize> = (21..48).collect();
    let found = inside.iter().filter(|t| p.f0[**t].is_some()).count();
    assert!(
        found * 10 >= inside.len() * 9,
        "{found} of {}",
        inside.len()
    );
    // Between the pulses at 0.160 and 0.191 the rate is their own.
    let f = p.f0[35].expect("creak");
    assert!((f - 1.0 / 0.031).abs() < 2.0, "{f} Hz");
    // Nothing before the first pulse or well after the last.
    assert!((0..18).chain(56..80).all(|t| p.f0[t].is_none()));
}

#[test]
fn creak_is_not_found_in_noise_or_lone_clicks() {
    let opts = TrackOptions {
        creak: true,
        ..Default::default()
    };
    let mut state = 0x1234_5678_9ABC_DEF1u64;
    let hiss: Vec<f32> = (0..RATE).map(|_| 0.2 * noise(&mut state)).collect();
    let p = track_pitch(&hiss, RATE, opts).expect("track_pitch");
    let share = p.creak.iter().filter(|c| **c).count() as f64 / p.creak.len() as f64;
    assert!(share < 0.03, "{share}");

    let clicks = pulses(1.0, &[0.2, 0.5, 0.8], 0.0005);
    let p = track_pitch(&clicks, RATE, opts).expect("track_pitch");
    assert!(p.creak.iter().all(|c| !c));
}
