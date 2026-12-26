//! Edge cases of `voxr::compare`: faults that hide from an average, a gain
//! estimate or a pitch search, and signals that must not raise an alarm.

use voxr::compare::Property;
use voxr::{CompareOptions, Comparison, compare};

const RATE: u32 = 24_000;

fn noise(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// 1.6 s of three "syllables" at `hz(seconds)`.
fn voice(rate: u32, hz: impl Fn(f64) -> f64) -> Vec<f32> {
    let (mut phase, mut state) = (0.0f64, 0x9E37_79B9_7F4A_7C15u64);
    (0..(1.6 * f64::from(rate)) as usize)
        .map(|i| {
            let s = i as f64 / f64::from(rate);
            phase += hz(s) / f64::from(rate);
            let tone: f64 = (1..=30)
                .map(|h| (std::f64::consts::TAU * phase * f64::from(h)).cos() / f64::from(h))
                .sum();
            let swell = (std::f64::consts::PI * s / 0.55).sin().abs().sqrt() as f32;
            swell * (0.12 * tone as f32 + 0.002 * noise(&mut state))
        })
        .collect()
}

fn melody(s: f64) -> f64 {
    140.0 + 30.0 * (s * 5.0).sin()
}

fn run(reference: &[f32], test: &[f32]) -> Comparison {
    compare(reference, test, RATE, CompareOptions::default()).expect("compare")
}

fn at(s: f64) -> usize {
    (s * f64::from(RATE)) as usize
}

/// Largest difference of `property` between two moments, with its sign.
fn peak(c: &Comparison, property: Property, from: f64, to: f64) -> f32 {
    let spots = c.spots.iter().filter(|s| s.property == property);
    spots
        .filter(|s| s.start_s < to && s.end_s > from)
        .map(|s| s.difference)
        .fold(0.0, |m, d| if d.abs() > m.abs() { d } else { m })
}

/// Everything under or over `cut`, by a two-pole filter.
fn split(x: &[f32], cut: f32) -> (Vec<f32>, Vec<f32>) {
    let (mut a, mut b) = (0.0f32, 0.0f32);
    x.iter()
        .map(|v| {
            a += cut * (v - a);
            b += cut * (a - b);
            (b, v - b)
        })
        .unzip()
}

#[test]
fn a_muted_copy_is_quiet_not_turned_down() {
    let x = voice(RATE, melody);
    let c = run(&x, &vec![0.0; x.len()]);
    assert!(
        peak(&c, Property::Loudness, 0.0, 1.6) < -20.0,
        "{:?}",
        c.spots
    );
    assert_eq!(c.gain_db, 0.0);
}

#[test]
fn a_mostly_muted_copy_keeps_its_gain() {
    let x = voice(RATE, melody);
    let mut y = x.clone();
    y[at(0.5)..].fill(0.0);
    let c = run(&x, &y);
    assert!(c.gain_db.abs() < 0.5, "{}", c.gain_db);
    assert!(peak(&c, Property::Loudness, 0.7, 1.0) < -20.0);
}

#[test]
fn an_octave_is_a_wrong_note() {
    let inside = |s: f64| (0.7..1.0).contains(&s);
    for (bend, octave) in [(2.0, 12.0), (0.5, -12.0)] {
        let x = voice(RATE, |_| 160.0);
        let y = voice(RATE, |s| if inside(s) { 160.0 * bend } else { 160.0 });
        let d = peak(&run(&x, &y), Property::Pitch, 0.7, 1.0);
        assert!((d - octave).abs() < 1.0, "{bend}: {d}");
    }
}

#[test]
fn a_moment_is_where_the_click_is() {
    let x = voice(RATE, melody);
    for s in [0.3, 0.8025, 1.3] {
        let mut y = x.clone();
        y[at(s)] += 0.3;
        y[at(s) + 1] -= 0.3;
        let c = run(&x, &y);
        let worst = c.moments.first().expect("a moment");
        assert!((worst.at_s - s).abs() <= 0.01, "{s}: {}", worst.at_s);
    }
}

#[test]
fn a_click_is_as_large_in_a_quiet_recording() {
    let x = voice(RATE, melody);
    let mut y = x.clone();
    y[at(0.8)] += 0.1;
    y[at(0.8) + 1] -= 0.1;
    let size = |g: f32| {
        let turn = |x: &[f32]| x.iter().map(|v| v * g).collect::<Vec<_>>();
        peak(&run(&turn(&x), &turn(&y)), Property::Clicks, 0.78, 0.82)
    };
    let loud = size(1.0);
    assert!(loud > 6.0, "{loud}");
    for g in [0.3, 0.1, 0.03] {
        assert!((size(g) - loud).abs() < 1.0, "{g}: {} {loud}", size(g));
    }
}

#[test]
fn finds_a_thump() {
    let x = voice(RATE, melody);
    let mut y = x.clone();
    for i in 0..at(0.02) {
        let s = i as f32 / at(0.02) as f32;
        y[at(0.8) + i] += 0.5 * (std::f32::consts::TAU * s).sin() * (1.0 - s);
    }
    let c = run(&x, &y);
    let worst = c.moments.first().expect("a moment");
    assert!((worst.at_s - 0.81).abs() < 0.04, "{worst:?}");
}

#[test]
fn finds_flutter() {
    // Too bright and too dull by turns, 15 ms each.
    let x = voice(RATE, melody);
    let (low, high) = split(&x, 0.15);
    let y: Vec<f32> = (0..x.len())
        .map(|i| {
            let s = i as f64 / f64::from(RATE);
            let g = if !(0.7..1.0).contains(&s) {
                1.0
            } else if ((s / 0.015) as usize).is_multiple_of(2) {
                2.5
            } else {
                0.4
            };
            low[i] + g * high[i]
        })
        .collect();
    let c = run(&x, &y);
    let worst = c.moments.first().expect("a moment");
    assert!((0.68..1.02).contains(&worst.at_s), "{worst:?}");
}

#[test]
fn breath_moved_between_bands_does_not_average_out() {
    let x = voice(RATE, melody);
    let mut state = 7u64;
    let hiss: Vec<f32> = x.iter().map(|_| 0.1 * noise(&mut state)).collect();
    let (low, high) = split(&hiss, 0.1);
    let add = |n: &[f32], g: f32| -> Vec<f32> { x.iter().zip(n).map(|(a, b)| a + g * b).collect() };
    let c = run(&add(&high, 1.0), &add(&low, 4.0));
    assert!(
        peak(&c, Property::Clarity, 0.2, 1.4).abs() > 0.25,
        "{:?}",
        c.spots
    );
}

#[test]
fn steady_sounds_raise_no_alarm() {
    for hz in [80.0, 125.0, 200.0, 250.0, 440.0] {
        for rich in [1, 12] {
            let x: Vec<f32> = (0..RATE as usize)
                .map(|i| {
                    let p = std::f64::consts::TAU * hz * i as f64 / f64::from(RATE);
                    (1..=rich)
                        .map(|h| (p * f64::from(h)).sin() / f64::from(h))
                        .sum::<f64>() as f32
                        * 0.2
                })
                .collect();
            let c = run(&x, &x);
            assert!(c.spots.is_empty(), "{hz} {rich} same: {:?}", c.spots);
            let y: Vec<f32> = x
                .iter()
                .map(|v| (v * 0.5 * 32768.0).round() / 32768.0)
                .collect();
            let c = run(&x, &y);
            assert!(c.spots.is_empty(), "{hz} {rich} half: {:?}", c.spots);
        }
    }
}

#[test]
fn an_early_copy_keeps_the_time_of_the_reference() {
    let x = voice(RATE, melody);
    let mut y = x[at(0.03)..].to_vec();
    y[at(0.77)] += 0.3;
    y[at(0.77) + 1] -= 0.3;
    let c = run(&x, &y);
    assert!((c.delay_s + 0.03).abs() < 1e-3, "{}", c.delay_s);
    let spot = c.spots.iter().find(|s| s.property == Property::Clicks);
    assert!(
        spot.is_some_and(|s| (s.start_s - 0.8).abs() < 0.01),
        "{spot:?}"
    );
    assert!((c.moments[0].at_s - 0.8).abs() < 0.06, "{:?}", c.moments[0]);
}

/// A few strong low pulses that come at another moment must not move the whole
/// recording: the other ranges say where it belongs.
#[test]
fn loud_low_pulses_do_not_decide_the_delay() {
    let mut state = 7u64;
    let hiss: Vec<f32> = (0..at(1.6)).map(|_| noise(&mut state)).collect();
    // Quiet hiss in short bursts, the same in both; no waveform is the same.
    let make = |shift: f64, flip: bool| -> Vec<f32> {
        (0..at(1.6))
            .map(|i| {
                let s = i as f64 / f64::from(RATE);
                let burst = (-((s % 0.2 - 0.1) / 0.02).powi(2)).exp() as f32;
                let hz = if flip { 110.0 } else { 170.0 };
                let low: f64 = [0.35, 0.8, 1.25]
                    .iter()
                    .map(|c| {
                        let d = s - c - shift;
                        (-(d / 0.012).powi(2)).exp() * (std::f64::consts::TAU * hz * d).cos()
                    })
                    .sum();
                let h = if flip {
                    hiss[hiss.len() - 1 - i]
                } else {
                    hiss[i]
                };
                0.05 * burst * h + 0.4 * low as f32
            })
            .collect()
    };
    let c = run(&make(0.0, false), &make(0.005, true));
    assert!(c.delay_s.abs() < 0.0025, "{}", c.delay_s);
}

/// One part breath in a hundred or in five hundred: both are a clean voice.
#[test]
fn nearly_clean_voice_counts_as_clean() {
    let x = voice(RATE, melody);
    let mut state = 11u64;
    let mut held = 0.0;
    let y: Vec<f32> = x
        .iter()
        .map(|v| {
            // Kept under 1 kHz or so, where the voice is strong.
            held += 0.2 * (noise(&mut state) - held);
            v + 0.035 * held
        })
        .collect();
    let c = run(&x, &y);
    let low = c.bands.iter().find(|b| b.to_hz == 500.0).expect("range");
    let off = low.breath_error_db.expect("breath");
    assert!(off < 1.0, "{off}");
}

#[test]
fn finds_a_whistle_above_speech() {
    let x = voice(RATE, melody);
    let mut y = x.clone();
    for (i, v) in y.iter_mut().enumerate().take(at(1.0)).skip(at(0.7)) {
        *v += 0.02 * (std::f32::consts::TAU * 9000.0 * i as f32 / RATE as f32).sin();
    }
    let c = run(&x, &y);
    let worst = c.moments.first().expect("nothing was reported");
    assert!((0.65..1.05).contains(&worst.at_s), "{worst:?}");
}

#[test]
fn the_same_click_is_found_at_every_rate() {
    for rate in [16_000, 22_050, 24_000, 44_100, 48_000] {
        let x = voice(rate, melody);
        let mut y = x.clone();
        let i = (0.8 * f64::from(rate)) as usize;
        y[i] += 0.3;
        y[i + 1] -= 0.3;
        let c = compare(&x, &y, rate, CompareOptions::default()).expect("compare");
        let found = c
            .spots
            .iter()
            .any(|s| s.property == Property::Clicks && (s.start_s - 0.8).abs() < 0.01);
        assert!(found, "{rate}: {:?}", c.spots);
    }
}

#[test]
fn a_silence_limit_of_zero_is_refused() {
    let x = voice(RATE, melody);
    let o = CompareOptions {
        silence_db: 0.0,
        ..CompareOptions::default()
    };
    assert!(compare(&x, &x, RATE, o).is_err());
}

#[test]
fn what_cannot_be_measured_is_marked() {
    let x = voice(RATE, melody);
    let mut y = x.clone();
    y[at(0.7)..at(1.0)].fill(0.0);
    let c = run(&x, &y);
    let track = |p: Property| c.tracks.iter().find(|t| t.property == p).expect("track");
    let middle = (0.85 / voxr::compare::HOP_S) as usize;
    assert!(track(Property::Loudness).measured[middle]);
    assert!(!track(Property::Pitch).measured[middle]);
    let voiced = (0.28 / voxr::compare::HOP_S) as usize;
    assert!(track(Property::Pitch).measured[voiced]);
}

#[test]
fn a_hum_far_under_a_hiss_is_not_missed() {
    // The last syllable is a "z": loud hiss with a voice 45 dB under the rest.
    let mut state = 11u64;
    let x = voice(RATE, melody);
    let hiss: Vec<f32> = x.iter().map(|_| noise(&mut state)).collect();
    let (_, hiss) = split(&hiss, 0.8);
    let z = |hum: f32| -> Vec<f32> {
        (0..x.len())
            .map(|i| {
                if i < at(1.1) {
                    x[i]
                } else {
                    hum * x[i] + 0.1 * hiss[i]
                }
            })
            .collect()
    };
    let c = run(&z(0.0056), &z(0.0));
    assert!(c.spots.is_empty(), "{:?}", c.spots);
    let c = run(&z(0.2), &z(0.0));
    assert!(!c.spots.is_empty());
}

/// A voice on one note with a hiss over it: `low` times as loud as usual under
/// about 1.5 kHz and `high` times above.
fn breathy(low: f32, high: f32, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let x = voice(RATE, |_| 140.0);
    let hiss: Vec<f32> = x.iter().map(|_| noise(&mut state)).collect();
    let (under, over) = split(&hiss, 0.3);
    (0..x.len())
        .map(|i| x[i] + 0.01 * (low * under[i] + high * over[i]))
        .collect()
}

#[test]
fn breath_is_measured_in_decibels() {
    for (gain, extra) in [(2.0f32, 6.0), (1.41, 3.0), (0.5, -6.0)] {
        // Loud enough that half of it is still over the -23 dB that can be told.
        let c = run(&breathy(2.0, 2.0, 3), &breathy(2.0 * gain, 2.0 * gain, 5));
        // Under 1 kHz the voice covers this hiss, and it ends at 4 kHz.
        for band in c
            .bands
            .iter()
            .filter(|b| b.from_hz >= 1000.0 && b.to_hz <= 4000.0)
        {
            let found = band.breath_db.expect("voice in this range");
            assert!((found - extra).abs() < 1.0, "{gain}: {band:?}");
        }
    }
}

#[test]
fn breath_is_placed_in_its_range() {
    let c = run(&breathy(1.0, 1.0, 3), &breathy(1.0, 3.0, 5));
    let at = |from: f64| {
        c.bands
            .iter()
            .find(|b| b.from_hz == from)
            .and_then(|b| b.breath_db)
    };
    assert!(at(60.0).expect("voice").abs() < 1.0, "{:?}", c.bands);
    assert!(at(2000.0).expect("voice") > 4.0, "{:?}", c.bands);
}

#[test]
fn another_take_of_the_same_breath_is_no_distortion() {
    let c = run(&breathy(1.0, 1.0, 3), &breathy(1.0, 1.0, 5));
    for band in &c.bands {
        assert!(band.distortion_db.expect("heard") < 1.5, "{band:?}");
        assert!(band.breath_db.expect("voiced").abs() < 1.0, "{band:?}");
        assert!(band.level_db.expect("heard").abs() < 1.0, "{band:?}");
    }
    let wrong = |p| c.spots.iter().any(|s| s.property == p);
    assert!(
        !wrong(Property::Distortion) && !wrong(Property::Breath),
        "{:?}",
        c.spots
    );
}

#[test]
fn a_whistle_is_named_with_its_frequency() {
    for (hz, loud) in [(2500.0f32, 0.05), (5000.0, 0.02), (9000.0, 0.02)] {
        let x = breathy(1.0, 1.0, 3);
        let mut y = x.clone();
        for (i, v) in y.iter_mut().enumerate().take(at(1.0)).skip(at(0.7)) {
            *v += loud * (std::f32::consts::TAU * hz * i as f32 / RATE as f32).sin();
        }
        let c = run(&x, &y);
        let spot = c.spots.iter().find(|s| s.property == Property::Distortion);
        let spot = spot.unwrap_or_else(|| panic!("{hz}: {:?}", c.spots));
        let (from, to) = spot.range_hz.expect("a range");
        assert!((from..to).contains(&f64::from(hz)), "{hz}: {spot:?}");
        assert!(
            (spot.start_s - 0.7).abs() < 0.05 && (spot.end_s - 1.0).abs() < 0.05,
            "{spot:?}"
        );
    }
}

#[test]
fn errors_that_cancel_still_show() {
    let x = breathy(1.0, 1.0, 3);
    let (low, high) = split(&x, 0.3);
    // Louder above 1.5 kHz in the first half, quieter in the second.
    let turn = x.len() / 2;
    let y: Vec<f32> = (0..x.len())
        .map(|i| low[i] + high[i] * if i < turn { 1.41 } else { 0.71 })
        .collect();
    let c = run(&x, &y);
    let band = c
        .bands
        .iter()
        .find(|b| b.from_hz == 2000.0)
        .expect("a range");
    assert!(band.level_db.expect("heard").abs() < 0.7, "{band:?}");
    assert!(
        (band.level_error_db.expect("heard") - 3.0).abs() < 0.7,
        "{band:?}"
    );
    let same = run(&x, &x);
    assert!(
        same.bands.iter().all(|b| b.level_error_db == Some(0.0)),
        "{:?}",
        same.bands
    );
}

#[test]
fn a_blurred_vowel_shows_in_its_notes() {
    let x = breathy(1.0, 1.0, 3);
    // An echo after 0.6 ms digs a hole at 833 Hz and lifts its surroundings.
    let late = (0.0006 * RATE as f32) as usize;
    let y: Vec<f32> = (0..x.len())
        .map(|i| x[i] + 0.4 * i.checked_sub(late).map_or(0.0, |j| x[j]))
        .collect();
    let error = |c: &Comparison, from: f64| {
        let band = c.bands.iter().find(|b| b.from_hz == from);
        band.and_then(|b| b.notes_error_db).expect("clear voice")
    };
    let c = run(&x, &y);
    // From 20 log(1.4) to 20 log(0.6) is 7.4 dB.
    assert!(error(&c, 500.0) > 2.0, "{:?}", c.bands);
    // Another take of the same breath leaves the notes alone.
    let c = run(&x, &breathy(1.0, 1.0, 5));
    assert!(
        error(&c, 60.0) < 0.3 && error(&c, 500.0) < 0.6,
        "{:?}",
        c.bands
    );
}
