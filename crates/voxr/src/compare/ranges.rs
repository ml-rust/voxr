//! Breath and distortion, one frequency range at a time.

use super::bands;
use super::{Band, HOP_S};
use crate::error::Result;

/// Edges of the ranges, Hz. Those the sample rate cannot hold are left out.
const RANGES: [f64; 10] = [
    60.0, 500.0, 1000.0, 2000.0, 4000.0, 6000.0, 8000.0, 12_000.0, 16_000.0, 20_000.0,
];
/// Narrow bands the distortion is measured in.
const NARROW: usize = 40;
/// Window lengths, seconds: short for consonants, long for single tones.
/// Shorter ones would see where each voice pulse lies, which is
/// [`PulseTiming`](super::Property::PulseTiming).
const WINDOWS: [f64; 3] = [0.012, 0.025, 0.05];
/// Breath, and the errors of [`Band`], are judged over this many frames either
/// side: 55 ms in all.
const REACH: usize = 5;

/// One frame: the difference in the range that differs most, and that range.
pub(super) type Found = Option<(f64, usize)>;

/// What [`measure`] is told about the two signals.
pub(super) struct Given<'a> {
    pub rate: f64,
    pub frames: usize,
    pub gain_db: f64,
    /// Pitch of the reference where its voice is heard.
    pub hz: &'a [Option<f64>],
    /// Frames where either signal is heard.
    pub on: &'a [bool],
    /// How much each frame counts.
    pub weight: &'a [f64],
}

pub(super) struct Ranges {
    pub edges: Vec<(f64, f64)>,
    pub breath: Vec<Found>,
    pub distortion: Vec<Found>,
    pub average: Vec<Band>,
}

fn edges(rate: f64) -> Vec<(f64, f64)> {
    let top = 0.46 * rate;
    let all = RANGES.windows(2).map(|w| (w[0], w[1].min(top)));
    all.filter(|(from, to)| *to > from * 1.2).collect()
}

/// Breath against voice in dB, from how well neighbouring periods agree.
/// Above 10 dB there is no voice left. Below -23 dB nothing can be told; in a
/// range that ends at 1 kHz or lower, below -15 dB: the strong voice there
/// covers so little breath, and a change of pitch alone gives as much.
fn breath_db(repeats: f64, range_to_hz: f64) -> f64 {
    let least = if range_to_hz <= 1000.0 { 0.03 } else { 0.005 };
    let breath = (1.0 - repeats).clamp(least, 0.91);
    10.0 * (breath / (1.0 - breath)).log10()
}

/// Mean of the known values within `reach` frames.
fn smooth(x: &[Option<f64>], reach: usize) -> Vec<Option<f64>> {
    (0..x.len())
        .map(|t| {
            x[t]?;
            let near = &x[t.saturating_sub(reach)..(t + reach + 1).min(x.len())];
            let (sum, n) = near
                .iter()
                .flatten()
                .fold((0.0, 0.0), |(s, n), v| (s + v, n + 1.0));
            Some(sum / n)
        })
        .collect()
}

/// The range that differs most at `t`. An average over the ranges would hide
/// a fault that lies in one of them.
fn worst(ranges: &[Vec<Option<f64>>], t: usize) -> Found {
    let known = ranges
        .iter()
        .enumerate()
        .filter_map(|(r, x)| Some((x[t]?, r)));
    known.max_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
}

pub(super) fn measure(a: &[f32], b: &[f32], given: &Given) -> Result<Ranges> {
    let edges = edges(given.rate);
    let mut breath = Vec::with_capacity(edges.len());
    for &(from, to) in &edges {
        breath.push(breath_in(a, b, (from, to), given)?);
    }
    let (level, distortion) = distortion_in(a, b, &edges, given)?;
    let calm = |x: &PerRange| -> PerRange { x.iter().map(|x| smooth(x, REACH)).collect() };
    let (smoothed, steady) = (calm(&breath), calm(&level));
    let average = edges
        .iter()
        .enumerate()
        .map(|(r, &(from_hz, to_hz))| Band {
            from_hz,
            to_hz,
            level_db: mean(&level[r], given.weight),
            breath_db: mean(&breath[r], given.weight),
            distortion_db: mean(&distortion[r], given.weight),
            level_error_db: size(&steady[r], given.weight),
            breath_error_db: size(&smoothed[r], given.weight),
            notes_error_db: None,
        })
        .collect();
    Ok(Ranges {
        edges,
        breath: (0..given.frames).map(|t| worst(&smoothed, t)).collect(),
        distortion: (0..given.frames).map(|t| worst(&distortion, t)).collect(),
        average,
    })
}

fn mean(x: &[Option<f64>], weight: &[f64]) -> Option<f64> {
    let known = x.iter().zip(weight).filter_map(|(v, w)| Some(((*v)?, w)));
    let (sum, n) = known.fold((0.0, 0.0), |(s, n), (v, w)| (s + v * w, n + w));
    (n > 0.0).then_some(sum / n)
}

/// Root mean square of the known values.
fn size(x: &[Option<f64>], weight: &[f64]) -> Option<f64> {
    let square: Vec<Option<f64>> = x.iter().map(|v| v.map(|v| v * v)).collect();
    mean(&square, weight).map(f64::sqrt)
}

/// Extra breath in one range per frame, dB.
fn breath_in(
    a: &[f32],
    b: &[f32],
    (from, to): (f64, f64),
    given: &Given,
) -> Result<Vec<Option<f64>>> {
    let rate = given.rate;
    let (x, y) = (
        bands::band_pass(a, rate, from, to)?,
        bands::band_pass(b, rate, from, to)?,
    );
    let half = (0.015 * rate) as isize;
    let centre = |t: usize| ((t as f64 + 0.5) * HOP_S * rate) as isize;
    let energies = |x: &[f32]| -> Vec<f64> {
        (0..given.frames)
            .map(|t| bands::energy(x, centre(t), half))
            .collect()
    };
    let (u, v) = (energies(&x), energies(&y));
    let top = |e: &[f64]| e.iter().copied().fold(0.0, f64::max);
    // Rounding is no breath: 45 dB under the loudest the range gets, or 65 dB
    // under the loudest of the whole signal.
    let floor =
        |e: &[f64], whole: &[f32]| (top(e) * 3e-5).max(top(&energies(whole)) * 3e-7) + 1e-12;
    let (floor_u, floor_v) = (floor(&u, a), floor(&v, b));
    Ok((0..given.frames)
        .map(|t| {
            let hz = given.hz[t].filter(|_| u[t] > floor_u && v[t] > floor_v)?;
            let look = |x: &[f32]| breath_db(bands::repeats_exactly(x, centre(t), rate / hz), to);
            Some(look(&y) - look(&x))
        })
        .collect())
}

/// Level difference and distortion per range and frame, dB.
type PerRange = Vec<Vec<Option<f64>>>;

fn distortion_in(
    a: &[f32],
    b: &[f32],
    edges: &[(f64, f64)],
    given: &Given,
) -> Result<(PerRange, PerRange)> {
    let span = (60.0, 0.46 * given.rate.min(43_478.0));
    let centres = bands::centres_in::<NARROW>(span);
    let range = centres.map(|hz| edges.iter().position(|e| hz >= e.0 && hz < e.1));
    let mut square = vec![vec![0.0; given.frames]; edges.len()];
    let mut signed = vec![vec![0.0; given.frames]; edges.len()];
    let mut count = vec![0.0f64; edges.len()];
    for r in range.iter().flatten() {
        count[*r] += WINDOWS.len() as f64;
    }
    for seconds in WINDOWS {
        let (x, y) = (
            bands::mel_in::<NARROW>(a, given.rate, given.frames, seconds, span)?,
            bands::mel_in::<NARROW>(b, given.rate, given.frames, seconds, span)?,
        );
        let total = |v: &[f64; NARROW]| v.iter().sum::<f64>();
        let top = x.iter().map(total).fold(0.0, f64::max);
        let gain = 10f64.powf(-given.gain_db / 10.0);
        // Two takes of the same noise differ by chance, less so the more
        // independent values a band holds. That much is no distortion.
        let chance: [f64; NARROW] = std::array::from_fn(|i| {
            let near = |i: usize| centres[i.min(NARROW - 1)];
            let wide = (near(i + 1) - near(i.saturating_sub(1))) / 2.0;
            let n = (wide * seconds * 0.67).max(1.0);
            2.0 * (18.9 / n + 12.0 / (n * n))
        });
        for t in (0..given.frames).filter(|t| given.on[*t]) {
            // Out of hearing: 45 dB under the rest of the frame, or 60 dB
            // under the loudest one.
            let loud = total(&x[t]).max(gain * total(&y[t]));
            let floor = (loud * 3e-5).max(top * 1e-6) + 1e-12;
            for (i, r) in range.iter().enumerate() {
                let Some(r) = *r else { continue };
                let d = 10.0 * ((gain * y[t][i]).max(floor) / x[t][i].max(floor)).log10();
                square[r][t] += if d == 0.0 { 0.0 } else { d * d - chance[i] };
                signed[r][t] += d;
            }
        }
    }
    let per = |x: &[Vec<f64>]| -> PerRange {
        x.iter()
            .zip(&count)
            .map(|(x, n)| {
                (0..given.frames)
                    .map(|t| (given.on[t] && *n > 0.0).then(|| x[t] / n))
                    .collect()
            })
            .collect()
    };
    // Averaged over 25 ms before the root, so that chance cancels out.
    let distortion = per(&square)
        .iter()
        .map(|x| {
            let calm = smooth(x, 2);
            calm.into_iter()
                .map(|v| v.map(|v| v.max(0.0).sqrt()))
                .collect()
        })
        .collect();
    Ok((per(&signed), distortion))
}
