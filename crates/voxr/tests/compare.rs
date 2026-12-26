//! Tests for `voxr::compare`.
//!
//! A voice is built here, damaged in one known way at one known place, and the
//! comparison must point there and name the damage.

use voxr::compare::{HOP_S, Property};
use voxr::{CompareOptions, Comparison, compare};

const RATE: u32 = 24_000;
/// Where every planted fault starts and ends, seconds.
const PLACE: (f64, f64) = (0.8, 0.95);

fn noise(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// 1.6 s of three "syllables" with moving pitch, `bend` times the usual pitch
/// and `breath` in place of voice inside [`PLACE`].
fn voice(bend: f64, breath: f32) -> Vec<f32> {
    let (mut phase, mut state) = (0.0f64, 0x9E37_79B9_7F4A_7C15u64);
    (0..(1.6 * f64::from(RATE)) as usize)
        .map(|i| {
            let s = i as f64 / f64::from(RATE);
            let inside = (PLACE.0..PLACE.1).contains(&s);
            let hz = 140.0 + 30.0 * (s * 5.0).sin();
            phase += hz * if inside { bend } else { 1.0 } / f64::from(RATE);
            let tone: f64 = (1..=45)
                .map(|h| (std::f64::consts::TAU * phase * f64::from(h)).cos() / f64::from(h))
                .sum();
            let swell = (std::f64::consts::PI * s / 0.55).sin().abs().sqrt() as f32;
            let hiss = noise(&mut state);
            let share = if inside { breath } else { 0.0 };
            swell * (0.12 * tone as f32 * (1.0 - share) + (0.002 + 0.12 * share) * hiss)
        })
        .collect()
}

fn run(reference: &[f32], test: &[f32]) -> Comparison {
    compare(reference, test, RATE, CompareOptions::default()).expect("compare")
}

/// The worst moment lies in [`PLACE`] and names `property`.
fn points_at(c: &Comparison, property: Property) {
    let worst = c.moments.first().expect("nothing was reported");
    assert!(
        (PLACE.0 - 0.05..PLACE.1 + 0.05).contains(&worst.at_s),
        "worst moment at {} s",
        worst.at_s
    );
    assert!(worst.properties.contains(&property), "{worst:?}");
    assert!(
        c.spots
            .iter()
            .any(|s| s.property == property && s.start_s < PLACE.1 && s.end_s > PLACE.0),
        "no {property:?} spot at the fault"
    );
}

fn samples() -> std::ops::Range<usize> {
    (PLACE.0 * f64::from(RATE)) as usize..(PLACE.1 * f64::from(RATE)) as usize
}

#[test]
fn a_file_against_itself_has_no_difference() {
    let x = voice(1.0, 0.0);
    let c = run(&x, &x);
    assert!(c.spots.is_empty() && c.moments.is_empty());
    assert_eq!((c.delay_s, c.gain_db), (0.0, 0.0));
    assert_eq!(c.tracks.len(), Property::ALL.len());
    for (track, property) in c.tracks.iter().zip(Property::ALL) {
        assert_eq!(track.property, property);
        assert_eq!(track.difference.len(), (1.6 / HOP_S) as usize);
        assert!(
            track.difference.iter().all(|d| d.abs() < 1e-3),
            "{property:?}"
        );
    }
}

#[test]
fn gain_and_delay_are_taken_out_and_reported() {
    let x = voice(1.0, 0.0);
    for delay in [7usize, 300, 1000] {
        let mut y = vec![0.0; delay];
        y.extend(x.iter().map(|v| v * 0.5));
        let c = run(&x, &y);
        assert_eq!((c.delay_s * f64::from(RATE)).round() as usize, delay);
        assert!((c.gain_db + 6.02).abs() < 0.1, "{}", c.gain_db);
        assert!(c.spots.is_empty(), "{:?}", c.spots);
        // The other way round the test signal starts early.
        let c = run(&y, &x);
        assert_eq!(
            (c.delay_s * f64::from(RATE)).round() as isize,
            -(delay as isize)
        );
    }
}

#[test]
fn finds_a_quiet_stretch() {
    let x = voice(1.0, 0.0);
    let mut y = x.clone();
    y[samples()].iter_mut().for_each(|v| *v *= 0.3);
    let c = run(&x, &y);
    points_at(&c, Property::Loudness);
    let spot = c.spots.iter().find(|s| s.property == Property::Loudness);
    assert!(spot.is_some_and(|s| s.difference < -9.0));
}

#[test]
fn finds_a_muffled_stretch() {
    let x = voice(1.0, 0.0);
    let mut y = x.clone();
    let (mut a, mut b) = (0.0f32, 0.0f32);
    for (i, v) in x.iter().enumerate() {
        a += 0.15 * (v - a);
        b += 0.15 * (a - b);
        if samples().contains(&i) {
            y[i] = b;
        }
    }
    let c = run(&x, &y);
    points_at(&c, Property::Brightness);
    let spot = c.spots.iter().find(|s| s.property == Property::Brightness);
    assert!(spot.is_some_and(|s| s.difference < 0.0));
}

#[test]
fn finds_a_click() {
    let x = voice(1.0, 0.0);
    let mut y = x.clone();
    let at = samples().start + 1000;
    y[at] += 0.3;
    y[at + 1] -= 0.3;
    points_at(&run(&x, &y), Property::Clicks);
}

#[test]
fn finds_a_wrong_note() {
    let c = run(&voice(1.0, 0.0), &voice(1.12, 0.0));
    points_at(&c, Property::Pitch);
}

#[test]
fn finds_breath_in_place_of_voice() {
    let c = run(&voice(1.0, 0.0), &voice(1.0, 0.9));
    assert!(
        c.spots
            .iter()
            .any(|s| s.property == Property::Clarity && s.difference < 0.0)
    );
    points_at(&c, Property::Clarity);
}

#[test]
fn a_higher_tolerance_reports_less() {
    let (x, y) = (voice(1.0, 0.0), voice(1.12, 0.0));
    let options = CompareOptions {
        tolerance: 100.0,
        ..CompareOptions::default()
    };
    let c = compare(&x, &y, RATE, options).expect("compare");
    assert!(c.spots.is_empty() && c.moments.is_empty());
}

#[test]
fn silence_is_comparable() {
    let x = voice(1.0, 0.0);
    let c = run(&vec![0.0; x.len()], &vec![0.0; x.len()]);
    assert!(c.spots.is_empty());
    assert!(!run(&x, &vec![0.0; x.len()]).spots.is_empty());
}

#[test]
fn rejects_bad_arguments() {
    let x = voice(1.0, 0.0);
    let o = CompareOptions::default();
    assert!(compare(&x, &x, 8_000, o).is_err());
    assert!(compare(&x[..100], &x, RATE, o).is_err());
    let mut bad = x.clone();
    bad[5] = f32::NAN;
    assert!(compare(&x, &bad, RATE, o).is_err());
    let o = CompareOptions {
        tolerance: -1.0,
        ..o
    };
    assert!(compare(&x, &x, RATE, o).is_err());
}
