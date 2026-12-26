//! Creaky voice: pulses too slow or too uneven to repeat like a pitch.
//!
//! A pitch tracker compares one period with the next, so it calls creak
//! unvoiced. Here the pulses themselves are found in the energy, one by one,
//! and joined when neighbours are a believable distance apart, the sound dies
//! down between them, and they look alike.

/// Shortest and longest distance between two creaky pulses, seconds.
const GAP_S: (f64, f64) = (0.0075, 0.045);
/// Energy at a pulse against the quietest point on the way to the next one.
const DIP: f64 = 4.0;
/// Largest energy ratio between neighbouring pulses.
const UNEVEN: f64 = 30.0;
/// Similarity two neighbouring pulses need.
const ALIKE: f64 = 0.80;
/// Pulses quieter than this below the loudest are ignored, dB.
const FLOOR_DB: f64 = 38.0;

/// One gap between two creaky pulses, in samples.
pub(crate) struct Gap {
    pub from: usize,
    pub to: usize,
}

/// Gaps between creaky pulses in `clean`, speech with its treble taken out.
///
/// `voiced(sample)` says where a pitch is already known. Gaps lying wholly
/// inside such stretches are left out, and a stretch of creak must hold two
/// gaps, or one that touches a voiced stretch.
pub(crate) fn find(clean: &[f32], rate: f64, voiced: impl Fn(usize) -> bool) -> Vec<Gap> {
    // Energy of the change from sample to sample, which peaks where a pulse
    // starts, over 1.5 ms.
    let half = (0.000_75 * rate) as usize;
    let mut sum = Vec::with_capacity(clean.len() + 1);
    let mut acc = 0.0f64;
    sum.push(0.0f64);
    for i in 0..clean.len() {
        let d = f64::from(clean[i]) - f64::from(clean[i.saturating_sub(1)]);
        acc += d * d;
        sum.push(acc);
    }
    let energy: Vec<f64> = (0..clean.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(half), (i + half + 1).min(clean.len()));
            (sum[b] - sum[a]) / (b - a) as f64
        })
        .collect();
    let floor = energy.iter().copied().fold(0.0, f64::max) * 10f64.powf(-FLOOR_DB / 10.0);

    // The loudest point within 6 ms either way: anything closer than the
    // shortest gap is an echo of the pulse, not another one.
    let near = (0.006 * rate) as usize;
    let mut peaks: Vec<usize> = Vec::new();
    for i in 1..energy.len().saturating_sub(1) {
        if energy[i] > floor
            && energy[i] >= energy[i - 1]
            && energy[i] > energy[i + 1]
            && energy[i.saturating_sub(near)..(i + near).min(energy.len())]
                .iter()
                .all(|e| *e <= energy[i])
        {
            peaks.push(i);
        }
    }

    let joined = |a: usize, b: usize| {
        let gap = (b - a) as f64 / rate;
        let (lo, hi) = (energy[a].min(energy[b]), energy[a].max(energy[b]));
        let dip = energy[a..b].iter().copied().fold(f64::INFINITY, f64::min);
        (GAP_S.0..=GAP_S.1).contains(&gap)
            && hi <= UNEVEN * lo
            && lo >= DIP * dip
            && alike(clean, a, b, rate) >= ALIKE
    };
    let mut out = Vec::new();
    let mut run: Vec<Gap> = Vec::new();
    let mut close = |run: &mut Vec<Gap>| {
        let touches = run.iter().any(|g| voiced(g.from) || voiced(g.to));
        if run.len() >= 2 || touches {
            out.extend(
                run.drain(..)
                    .filter(|g| !(voiced(g.from) && voiced(g.to) && voiced((g.from + g.to) / 2))),
            );
        }
        run.clear();
    };
    for p in peaks.windows(2) {
        if joined(p[0], p[1]) {
            run.push(Gap {
                from: p[0],
                to: p[1],
            });
        } else {
            close(&mut run);
        }
    }
    close(&mut run);
    out
}

/// Best similarity of the sound around two pulses, allowing 1.5 ms of slip.
fn alike(x: &[f32], a: usize, b: usize, rate: f64) -> f64 {
    let (before, after) = ((0.0015 * rate) as isize, (0.005 * rate) as isize);
    let slip = (0.0015 * rate) as isize;
    let at = |i: isize| {
        usize::try_from(i)
            .ok()
            .and_then(|i| x.get(i))
            .copied()
            .map_or(0.0, f64::from)
    };
    (-slip..=slip)
        .map(|d| {
            let (mut dot, mut p, mut q) = (0.0f64, 1e-12, 1e-12);
            for i in -before..after {
                let (u, v) = (at(a as isize + i), at(b as isize + i + d));
                dot += u * v;
                p += u * u;
                q += v * v;
            }
            dot / (p * q).sqrt()
        })
        .fold(-1.0, f64::max)
}
