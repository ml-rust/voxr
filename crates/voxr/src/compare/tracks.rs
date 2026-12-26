//! The difference between two lined-up signals, property by property.

use super::bands::{self, EDGES, FINE, MEL};
use super::{HOP_S, Property, Track};
use crate::error::Result;
use crate::pitch_track::{ContinuousPitch, TrackOptions, track_pitch};

/// Everything measured on one signal.
struct Look {
    mel: Vec<[f64; MEL]>,
    level: Vec<f64>,
    pitch: ContinuousPitch,
    clean: [Vec<f32>; 2],
    fine: Vec<[f64; EDGES.len()]>,
}

fn look(x: &[f32], sample_rate: u32) -> Result<Look> {
    let rate = f64::from(sample_rate);
    let frames = (x.len() as f64 / rate / HOP_S) as usize;
    let mel = bands::mel(x, rate, frames)?;
    let level = mel.iter().map(|b| db(b.iter().sum())).collect();
    let mut pitch = track_pitch(
        x,
        sample_rate,
        TrackOptions {
            hop_s: HOP_S,
            creak: true,
            ..TrackOptions::default()
        },
    )?;
    pitch.f0.resize(frames, None);
    pitch.creak.resize(frames, false);
    pitch.strength.resize(frames, 0.0);
    Ok(Look {
        mel,
        level,
        pitch,
        clean: [
            bands::band_pass(x, rate, 60.0, 800.0)?,
            bands::band_pass(x, rate, 800.0, 4500.0)?,
        ],
        fine: bands::fine(x, rate)?,
    })
}

fn db(power: f64) -> f64 {
    10.0 * (power + 1e-12).log10()
}

/// Tracks in the order of [`Property::ALL`], how much each frame counts, and
/// the constant gain in dB.
pub(super) fn measure(
    a: &[f32],
    b: &[f32],
    sample_rate: u32,
    silence_db: f64,
) -> Result<(Vec<Track>, Vec<f64>, f64)> {
    let rate = f64::from(sample_rate);
    let (p, q) = (look(a, sample_rate)?, look(b, sample_rate)?);
    let frames = p.level.len().min(q.level.len());
    let top = |l: &[f64]| l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (floor_a, floor_b) = (top(&p.level) - silence_db, top(&q.level) - silence_db);
    let on = |t: usize| p.level[t] > floor_a || q.level[t] > floor_b;
    let both = |t: usize| p.level[t] > floor_a && q.level[t] > floor_b;
    let gain = median(
        (0..frames)
            .filter(|t| both(*t))
            .map(|t| q.level[t] - p.level[t]),
    );

    // Quiet moments are lifted to what the ear can still hear next to the
    // sound around them, so a faint tail is no difference.
    let covered = covered(&p.level[..frames], top(&p.level) - 35.0);
    let loudness = |t: usize| (q.level[t] - gain).max(covered[t]) - p.level[t].max(covered[t]);
    let shape = |l: &Look, t: usize| -> [f64; MEL] {
        // 40 dB under the frame is out of hearing next to the rest of it.
        let v = l.mel[t].map(|e| db(e).max(l.level[t] - 40.0));
        let mean = v.iter().sum::<f64>() / MEL as f64;
        v.map(|x| x - mean)
    };
    let shapes: Vec<[f64; MEL]> = (0..frames)
        .map(|t| {
            if !both(t) {
                return [0.0; MEL];
            }
            let (x, y) = (shape(&p, t), shape(&q, t));
            std::array::from_fn(|i| y[i] - x[i])
        })
        .collect();
    // Averaged over 25 ms: a single 5 ms frame flickers in any breathy sound.
    let shapes: Vec<[f64; MEL]> = (0..frames)
        .map(|t| {
            let near = &shapes[t.saturating_sub(2)..(t + 3).min(frames)];
            std::array::from_fn(|i| near.iter().map(|s| s[i]).sum::<f64>() / near.len() as f64)
        })
        .collect();
    let timbre = |t: usize| (shapes[t].iter().map(|d| d * d).sum::<f64>() / MEL as f64).sqrt();
    let brightness = |t: usize| {
        let mean = |r: std::ops::Range<usize>| {
            let n = r.len() as f64;
            shapes[t][r].iter().sum::<f64>() / n
        };
        mean(MEL * 2 / 3..MEL) - mean(0..MEL / 3)
    };

    let voiced = |l: &Look, t: usize| f64::from(l.pitch.f0[t].is_some());
    // The tracker must be on the line in one and sure in the other: two
    // borderline frames may fall either way.
    let differs = |t: usize| {
        let d = voiced(&q, t) - voiced(&p, t);
        let sure = (q.pitch.strength[t] - p.pitch.strength[t]).abs() > 0.2;
        if sure && both(t) { d } else { 0.0 }
    };
    let voicing = |t: usize| {
        let near = t.saturating_sub(2)..(t + 3).min(frames);
        let n = near.len() as f64;
        near.map(differs).sum::<f64>() / n
    };
    let centre = |t: usize| ((t as f64 + 0.5) * HOP_S * rate) as isize;
    let pitch = |t: usize| match (p.pitch.f0[t], q.pitch.f0[t]) {
        // The rate of creaky pulses is no melody.
        // A guess in either signal is no melody either.
        (Some(x), Some(y))
            if !p.pitch.creak[t]
                && !q.pitch.creak[t]
                && p.pitch.strength[t].min(q.pitch.strength[t]) > 0.8 =>
        {
            let d = 12.0 * (y / x).log2();
            // Both fit the test signal: the tracker chose another multiple.
            let same = d.abs() > 5.0
                && repeats(&q.clean[0], centre(t), rate / x)
                    > repeats(&q.clean[0], centre(t), rate / y) - 0.15;
            if same { 0.0 } else { d }
        }
        _ => 0.0,
    };
    let clarity = |t: usize| {
        let Some(hz) = p.pitch.f0[t].filter(|_| both(t)) else {
            return 0.0;
        };
        let c = centre(t);
        (0..2)
            .map(|b| repeats(&q.clean[b], c, rate / hz) - repeats(&p.clean[b], c, rate / hz))
            .sum::<f64>()
            / 2.0
    };
    let timing = |t: usize| {
        let Some(hz) = p.pitch.f0[t].filter(|_| both(t)) else {
            return 0.0;
        };
        let c = ((t as f64 + 0.5) * HOP_S * FINE) as isize;
        1.0 - together(&p.fine, &q.fine, c, (0.5 * FINE / hz).ceil() as isize)
    };
    let clicks = |t: usize| {
        let per = (HOP_S * FINE) as usize;
        (t * per..(t + 1) * per)
            .map(|i| {
                // The reference may have its peak a step or two away.
                let there = (i.saturating_sub(3)..i + 4)
                    .map(|j| stands_out(&p.fine, j))
                    .fold(0.0, f64::max);
                (stands_out(&q.fine, i) - there).max(0.0)
            })
            .fold(0.0, f64::max)
    };

    let track = |property| {
        let f: &dyn Fn(usize) -> f64 = match property {
            Property::Loudness => &loudness,
            Property::Voicing => &voicing,
            Property::Pitch => &pitch,
            Property::Timbre => &timbre,
            Property::Brightness => &brightness,
            Property::Clarity => &clarity,
            Property::PulseTiming => &timing,
            Property::Clicks => &clicks,
        };
        Track {
            property,
            difference: (0..frames)
                .map(|t| if on(t) { f(t) as f32 } else { 0.0 })
                .collect(),
        }
    };
    let tracks = Property::ALL.into_iter().map(track).collect();
    // Loud moments are heard best: full weight down to 10 dB under the
    // loudest, none at the silence floor.
    let weight = |t: usize| {
        let under = (top(&p.level) - p.level[t]).min(top(&q.level) - q.level[t]);
        ((silence_db - under) / (silence_db - 10.0).max(1.0)).clamp(0.0, 1.0)
    };
    Ok((tracks, (0..frames).map(weight).collect(), gain))
}

fn median(x: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = x.collect();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// Similarity of two neighbouring periods around `c`, best within 7% of
/// `period` samples.
fn repeats(x: &[f32], c: isize, period: f64) -> f64 {
    let at = |i: isize| {
        usize::try_from(i)
            .ok()
            .and_then(|i| x.get(i))
            .map_or(0.0, |v| f64::from(*v))
    };
    let (from, to) = ((period * 0.93) as isize, (period * 1.07).ceil() as isize);
    (from..=to)
        .map(|lag| {
            let (mut dot, mut u, mut v) = (0.0, 1e-9, 1e-9);
            for i in -lag..lag {
                let (x, y) = (at(c + i - lag / 2), at(c + i - lag / 2 + lag));
                dot += x * y;
                u += x * x;
                v += y * y;
            }
            dot / f64::sqrt(u * v)
        })
        .fold(0.0, f64::max)
}

/// Level under which sound at each frame is covered by louder sound just
/// before it, and to a lesser degree just after it. Never below `floor`.
fn covered(level: &[f64], floor: f64) -> Vec<f64> {
    // 10 dB under a sound, falling 200 dB/s after it and 600 dB/s before it.
    let mut out = vec![floor; level.len()];
    let mut now = floor;
    for (slot, l) in out.iter_mut().zip(level) {
        now = (now - 200.0 * HOP_S).max(l - 10.0);
        *slot = slot.max(now);
    }
    now = floor;
    for (slot, l) in out.iter_mut().zip(level).rev() {
        now = (now - 600.0 * HOP_S).max(l - 10.0);
        *slot = slot.max(now);
    }
    out
}

/// Correlation of the fine envelopes within 15 ms of step `c`, averaged over
/// the bands by their loudness in the reference.
///
/// All bands may slip together by up to `slip` steps, half a period: a whole
/// run of even pulses that comes a little early or late sounds the same.
fn together<const B: usize>(a: &[[f64; B]], b: &[[f64; B]], c: isize, slip: isize) -> f64 {
    let cut = |x: &[[f64; B]], band: usize, c: isize| -> [f64; 31] {
        std::array::from_fn(|i| {
            usize::try_from(c + i as isize - 15)
                .ok()
                .and_then(|i| x.get(i))
                .map_or(0.0, |v| v[band])
        })
    };
    let x: [[f64; 31]; B] = std::array::from_fn(|band| cut(a, band, c));
    let mut loud = x.map(|x| x.iter().sum::<f64>().sqrt());
    // Above 5.4 kHz even clear voice is mostly breath, which never matches.
    loud[B - 1] = 0.0;
    let all = loud.iter().sum::<f64>() + 1e-12;
    (-slip..=slip)
        .map(|d| {
            (0..B)
                .map(|band| loud[band] * correlation(&x[band], &cut(b, band, c + d)))
                .sum::<f64>()
                / all
        })
        .fold(0.0, f64::max)
}

fn correlation(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut dot, mut u, mut v) = (0.0, 1e-12, 1e-12);
    for (x, y) in x.iter().zip(y) {
        dot += (x - mx) * (y - my);
        u += (x - mx).powi(2);
        v += (y - my).powi(2);
    }
    dot / (u * v).sqrt()
}

/// How far step `i` rises over the loudest of what lies 4 to 12 ms either
/// side of it, dB, in the highest band, where a click shows most.
fn stands_out<const B: usize>(x: &[[f64; B]], i: usize) -> f64 {
    let e = |i: usize| x.get(i).map_or(0.0, |v| v[B - 1] * v[B - 1]);
    let around = (4..=12)
        .flat_map(|d| [i.checked_sub(d).map_or(0.0, e), e(i + d)])
        .fold(0.0, f64::max);
    // 60 dB under the loudest treble of a normal recording is silence.
    (10.0 * ((e(i) + 1e-4) / (around + 1e-4)).log10()).max(0.0)
}
