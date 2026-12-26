//! Joining frames that differ too much into stretches with a place and size.

use super::{HOP_S, Property, Track};

/// A stretch where one property differs by more than its tolerance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    /// What differs.
    pub property: Property,
    /// Start in the reference, seconds.
    pub start_s: f64,
    /// End in the reference, seconds.
    pub end_s: f64,
    /// Largest difference inside, with its sign, in the property's unit.
    pub difference: f32,
    /// Where most of the difference lies, Hz, for the properties measured by
    /// range: breath, distortion and notes.
    pub range_hz: Option<(f64, f64)>,
    /// How many tolerances the difference is over the stretch, longer
    /// and louder stretches counting more. The order of [`Comparison::spots`](super::Comparison::spots).
    pub severity: f64,
}

/// Gap between two stretches that still counts as one, frames.
const BRIDGE: usize = 6;

/// Largest ordinary difference, and the frames a stretch needs.
///
/// Set where 95% of the frames of close copies of read speech lie, rebuilt
/// by a source-filter synthesiser that a listener found very hard to tell from
/// the recordings. Resampling, faint hiss, 10-bit rounding and a small tone
/// change stay well inside. Clicks are rare, so theirs sits above 99.5%.
fn tolerance(p: Property) -> (f64, usize) {
    match p {
        Property::Loudness => (3.5, 3),
        Property::Voicing => (0.5, 3),
        Property::Pitch => (0.75, 3),
        Property::Timbre => (2.5, 3),
        Property::Brightness => (3.0, 3),
        Property::Clarity => (0.25, 3),
        Property::PulseTiming => (0.65, 3),
        Property::Clicks => (6.0, 1),
        Property::Breath => (7.5, 3),
        Property::Distortion => (4.8, 3),
        Property::Notes => (3.5, 3),
    }
}

pub(super) fn find(tracks: &[Track], weight: &[f64], scale: f64) -> Vec<Spot> {
    let mut out = Vec::new();
    for track in tracks {
        let (limit, least) = tolerance(track.property);
        let limit = (limit * scale).max(1e-9);
        let size = |t: usize| f64::from(track.difference[t].abs()) / limit;
        let mut t = 0;
        while t < weight.len() {
            if size(t) <= 1.0 {
                t += 1;
                continue;
            }
            let (from, mut last) = (t, t);
            while t < weight.len() && t - last <= BRIDGE {
                if size(t) > 1.0 {
                    last = t;
                }
                t += 1;
            }
            let over: Vec<usize> = (from..=last).filter(|t| size(*t) > 1.0).collect();
            if over.len() < least {
                continue;
            }
            let peak = over
                .iter()
                .copied()
                .fold(from, |m, t| if size(t) > size(m) { t } else { m });
            let mean = over.iter().map(|t| size(*t) * weight[*t]).sum::<f64>() / over.len() as f64;
            out.push(Spot {
                property: track.property,
                start_s: from as f64 * HOP_S,
                end_s: (last + 1) as f64 * HOP_S,
                difference: track.difference[peak],
                range_hz: track.range_hz.get(peak).copied().flatten(),
                severity: mean * (over.len() as f64 / least as f64).sqrt(),
            });
        }
    }
    out.sort_by(|a, b| b.severity.total_cmp(&a.severity));
    out
}

/// Seconds around a moment that belong to it.
const MOMENT_S: f64 = 0.1;

/// A place where the test signal goes wrong, over all properties together.
///
/// Unlike a [`Spot`] it needs no least length, so that several short
/// differences in one place add up. One alone gets a low severity.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    /// Centre in the reference, seconds.
    pub at_s: f64,
    /// Total of all properties around it, in tolerances. The order of
    /// [`Comparison::moments`](super::Comparison::moments).
    pub severity: f64,
    /// What differs there, the largest share first.
    pub properties: Vec<Property>,
}

pub(super) fn moments(tracks: &[Track], weight: &[f64], scale: f64) -> Vec<Moment> {
    // Per frame and property: tolerances above the first, so what is within
    // tolerance adds nothing, and no single measure decides alone.
    let excess: Vec<Vec<f64>> = tracks
        .iter()
        .map(|track| {
            let limit = (tolerance(track.property).0 * scale).max(1e-9);
            // A click lasts one frame, the rest at least a few.
            let boost = if track.property == Property::Clicks {
                6.0
            } else {
                1.0
            };
            track
                .difference
                .iter()
                .zip(weight)
                .map(|(d, w)| (f64::from(d.abs()) / limit - 1.0).clamp(0.0, 3.0) * w * boost)
                .collect()
        })
        .collect();
    let half = (MOMENT_S / HOP_S / 2.0) as usize;
    let around = |x: &[f64], t: usize| -> f64 {
        let near = &x[t.saturating_sub(half)..(t + half + 1).min(x.len())];
        near.iter().sum::<f64>() / (2 * half + 1) as f64
    };
    let shares: Vec<Vec<f64>> = excess
        .iter()
        .map(|x| (0..weight.len()).map(|t| around(x, t)).collect())
        .collect();
    let total: Vec<f64> = (0..weight.len())
        .map(|t| shares.iter().map(|s| s[t] * s[t]).sum::<f64>().sqrt())
        .collect();
    let mut order: Vec<usize> = (0..total.len()).filter(|t| total[*t] > 0.0).collect();
    order.sort_by(|a, b| total[*b].total_cmp(&total[*a]));
    let mut out: Vec<Moment> = Vec::new();
    let mut taken = vec![false; total.len()];
    for t in order {
        if taken[t] {
            continue;
        }
        let near = t.saturating_sub(2 * half)..(t + 2 * half + 1).min(taken.len());
        // The slope of a moment already listed is not another one.
        let peak = near.clone().all(|u| total[u] <= total[t]);
        if peak {
            taken[near].fill(true);
            let mut properties: Vec<usize> = (0..shares.len())
                .filter(|p| shares[*p][t] > 0.25 * total[t])
                .collect();
            properties.sort_by(|a, b| shares[*b][t].total_cmp(&shares[*a][t]));
            // A single click fills the whole window evenly: its place is
            // where the evidence lies, not where the window starts.
            let window = t.saturating_sub(half)..(t + half + 1).min(total.len());
            let at = |u: usize| excess.iter().map(|x| x[u] * x[u]).sum::<f64>().sqrt();
            let all: f64 = window.clone().map(at).sum();
            let centre = window.map(|u| at(u) * u as f64).sum::<f64>() / all.max(1e-12);
            out.push(Moment {
                at_s: (centre + 0.5) * HOP_S,
                severity: total[t],
                properties: properties.into_iter().map(|p| tracks[p].property).collect(),
            });
        }
    }
    out
}
