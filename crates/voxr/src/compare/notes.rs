//! The loudness of every note of a clear voice. The notes carry the vowels, and
//! unlike breath nothing in them is left to chance.

use super::HOP_S;
use super::ranges::Found;

/// Highest frequency looked at, Hz. Above it even a clear voice is mostly breath.
const TOP_HZ: f64 = 5000.0;
/// A note this far under the loudest of its frame is not heard, dB.
const HEARD_DB: f64 = 40.0;
/// Differences are averaged over this many frames either side, 25 ms in all.
/// What a trace of breath does to a note averages out, a wrong vowel stays.
const REACH: usize = 2;

pub(super) struct Given<'a> {
    pub rate: f64,
    pub frames: usize,
    pub gain_db: f64,
    /// Pitch of each signal where the voice is clear in both.
    pub hz: &'a [Option<(f64, f64)>],
    pub edges: &'a [(f64, f64)],
    pub weight: &'a [f64],
}

pub(super) struct Notes {
    pub found: Vec<Found>,
    /// Root mean square over the whole signal, by range.
    pub average: Vec<Option<f64>>,
}

/// Level in dB of the first `count` notes around sample `c`, over four periods.
fn levels(x: &[f32], c: isize, period: f64, count: usize) -> Vec<f64> {
    let half = (2.0 * period) as isize;
    let step = std::f64::consts::TAU / period;
    let mut sum = vec![(0.0, 0.0); count];
    let mut all = 0.0;
    for i in -half..=half {
        // Blackman: its sides do not leak into the next note.
        let u = std::f64::consts::PI * i as f64 / half as f64;
        let window = 0.42 + 0.5 * u.cos() + 0.08 * (2.0 * u).cos();
        all += window;
        let Some(v) = usize::try_from(c + i).ok().and_then(|i| x.get(i)) else {
            continue;
        };
        let v = window * f64::from(*v);
        let (sin, cos) = (step * i as f64).sin_cos();
        let (mut re, mut im) = (cos, sin);
        for s in &mut sum {
            s.0 += v * re;
            s.1 += v * im;
            (re, im) = (re * cos - im * sin, re * sin + im * cos);
        }
    }
    sum.iter()
        .map(|(a, b)| 10.0 * ((a * a + b * b) / (all * all) + 1e-14).log10())
        .collect()
}

pub(super) fn measure(a: &[f32], b: &[f32], given: &Given) -> Notes {
    // Difference of every heard note, by frame.
    let raw: Vec<Vec<Option<f64>>> = (0..given.frames)
        .map(|t| {
            let Some((p, q)) = given.hz[t] else {
                return Vec::new();
            };
            let c = ((t as f64 + 0.5) * HOP_S * given.rate) as isize;
            let count = (TOP_HZ.min(0.45 * given.rate) / p.max(q)) as usize;
            let x = levels(a, c, given.rate / p, count);
            let y = levels(b, c, given.rate / q, count);
            let top = x.iter().copied().fold(f64::MIN, f64::max);
            let floor = top - HEARD_DB;
            x.iter()
                .zip(y)
                .map(|(x, y)| {
                    let y = y - given.gain_db;
                    (x.max(y) > floor).then(|| y.max(floor) - x.max(floor))
                })
                .collect()
        })
        .collect();
    let range = |t: usize, h: usize| {
        let hz = given.hz[t]?.0 * (h + 1) as f64;
        given.edges.iter().position(|e| hz >= e.0 && hz < e.1)
    };
    let mut sum = vec![(0.0, 0.0); given.edges.len()];
    let found = (0..given.frames)
        .map(|t| {
            if raw[t].is_empty() {
                return None;
            }
            let near = t.saturating_sub(REACH)..(t + REACH + 1).min(given.frames);
            let mut here = vec![(0.0, 0.0); given.edges.len()];
            for h in 0..raw[t].len() {
                let (Some(r), Some(_)) = (range(t, h), raw[t][h]) else {
                    continue;
                };
                let known = near.clone().filter_map(|u| *raw[u].get(h)?);
                let (s, n) = known.fold((0.0, 0.0), |(s, n), d| (s + d, n + 1.0));
                let d: f64 = s / n;
                here[r].0 += d * d;
                here[r].1 += 1.0;
                sum[r].0 += given.weight[t] * d * d;
                sum[r].1 += given.weight[t];
            }
            let (all, n) = here.iter().fold((0.0, 0.0), |s, x| (s.0 + x.0, s.1 + x.1));
            let worst = (0..here.len()).max_by(|a, b| here[*a].0.total_cmp(&here[*b].0))?;
            (n > 0.0).then(|| ((all / n).sqrt(), worst))
        })
        .collect();
    Notes {
        found,
        average: sum
            .iter()
            .map(|(s, n)| (*n > 0.0).then(|| (s / n).sqrt()))
            .collect(),
    }
}
