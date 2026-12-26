//! The difference between two lined-up signals, property by property.

use super::bands::{self, EDGES, FINE, MEL, energy, repeats};
use super::notes;
use super::ranges::{self, Found, Given};
use super::{Band, HOP_S, Property, Track};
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

pub(super) struct Measured {
    /// In the order of [`Property::ALL`].
    pub tracks: Vec<Track>,
    /// How much each frame counts.
    pub weight: Vec<f64>,
    pub gain_db: f64,
    pub bands: Vec<Band>,
}

/// The two signals against each other, property by property.
pub(super) fn measure(a: &[f32], b: &[f32], sample_rate: u32, silence_db: f64) -> Result<Measured> {
    let rate = f64::from(sample_rate);
    let (p, q) = (look(a, sample_rate)?, look(b, sample_rate)?);
    let frames = p.level.len().min(q.level.len());
    let top = |l: &[f64]| l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (top_a, top_b) = (top(&p.level), top(&q.level));
    // A signal without any sound has no loudest moment to measure from.
    let (floor_a, floor_b) = (
        (top_a - silence_db).max(NO_SOUND_DB),
        (top_b - silence_db).max(NO_SOUND_DB),
    );
    let on = |t: usize| p.level[t] > floor_a || q.level[t] > floor_b;
    let both = |t: usize| p.level[t] > floor_a && q.level[t] > floor_b;
    let gain = median(
        (0..frames)
            .filter(|t| both(*t))
            .map(|t| q.level[t] - p.level[t]),
    );

    // Quiet moments are lifted to what the ear can still hear next to the
    // sound around them, so a faint tail is no difference.
    // Only sound that is there in both can cover: what is lost in the test
    // signal covers nothing.
    let level_b: Vec<f64> = q.level[..frames].iter().map(|l| l - gain).collect();
    let hidden_a = covered(&p.level[..frames], top_a - 35.0);
    let hidden_b = covered(&level_b, top_a - 35.0);
    let loudness = |t: usize| {
        let hidden = hidden_a[t].min(hidden_b[t]);
        level_b[t].max(hidden) - p.level[t].max(hidden)
    };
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
    // The treble of the voice, not what lies above it: that is mostly breath.
    let centres = bands::mel_centres(rate);
    let brightness = |t: usize| {
        let mean = |r: std::ops::Range<f64>| {
            let near = centres.iter().zip(&shapes[t]);
            let (sum, n) = near
                .filter(|(hz, _)| r.contains(*hz))
                .fold((0.0, 0.0), |(sum, n), (_, d)| (sum + d, n + 1.0));
            sum / f64::max(n, 1.0)
        };
        mean(3000.0..7200.0) - mean(100.0..1000.0)
    };

    // A voice far under its own loudest is not heard, however loud the hiss
    // over it is: the hum inside a "z".
    let hum = |l: &Look| -> Vec<bool> {
        let half = (0.015 * rate) as isize;
        let e: Vec<f64> = (0..frames)
            .map(|t| {
                energy(
                    &l.clean[0],
                    ((t as f64 + 0.5) * HOP_S * rate) as isize,
                    half,
                )
            })
            .collect();
        let floor = top(&e) * 10f64.powf(-VOICE_DB / 10.0);
        e.iter().map(|v| *v > floor).collect()
    };
    let (hum_a, hum_b) = (hum(&p), hum(&q));
    let heard = |t: usize| both(t) && (hum_a[t] || hum_b[t]);
    let voiced = |l: &Look, t: usize| f64::from(l.pitch.f0[t].is_some());
    // The tracker must be on the line in one and sure in the other: two
    // borderline frames may fall either way.
    let differs = |t: usize| {
        let d = voiced(&q, t) - voiced(&p, t);
        let sure = (q.pitch.strength[t] - p.pitch.strength[t]).abs() > 0.2;
        if sure && heard(t) { d } else { 0.0 }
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
            if heard(t)
                && !p.pitch.creak[t]
                && !q.pitch.creak[t]
                && p.pitch.strength[t].min(q.pitch.strength[t]) > 0.8 =>
        {
            let d = 12.0 * (y / x).log2();
            // The tracker may have chosen another multiple in one of them.
            let same = d.abs() > 5.0
                && (slipped(&q.clean[0], centre(t), rate / y, rate / x)
                    || slipped(&p.clean[0], centre(t), rate / x, rate / y));
            (!same).then_some(d)
        }
        _ => None,
    };
    let clarity = |t: usize| {
        let hz = p.pitch.f0[t].filter(|_| heard(t))?;
        let c = centre(t);
        let half = (0.015 * rate) as isize;
        let energy = |l: &Look| [0, 1].map(|b| energy(&l.clean[b], c, half));
        let (x, y) = (energy(&p), energy(&q));
        // A band 50 dB under the other holds rounding noise, not voice.
        let sounds = |b: usize| x[b] > 1e-5 * x[1 - b] || y[b] > 1e-5 * y[1 - b];
        let d = [0, 1].map(|b| {
            if sounds(b) {
                repeats(&q.clean[b], c, rate / hz) - repeats(&p.clean[b], c, rate / hz)
            } else {
                0.0
            }
        });
        Some((d[0] + d[1]) / 2.0)
    };
    let timing = |t: usize| {
        let hz = p.pitch.f0[t].filter(|_| heard(t))?;
        let c = ((t as f64 + 0.5) * HOP_S * FINE) as isize;
        let slip = (0.5 * FINE / hz).ceil() as isize;
        Some(1.0 - together(&p.fine, &q.fine, c, slip))
    };
    let (quiet_a, quiet_b) = (quietest(&p.fine), quietest(&q.fine));
    let clicks = |t: usize| {
        let per = (HOP_S * FINE) as usize;
        (t * per..(t + 1) * per)
            .map(|i| {
                // The reference may have its peak a step or two away.
                let there = (i.saturating_sub(3)..i + 4)
                    .map(|j| stands_out(&p.fine, j, quiet_a))
                    .fold(0.0, f64::max);
                (stands_out(&q.fine, i, quiet_b) - there).max(0.0)
            })
            .fold(0.0, f64::max)
    };

    // Loud moments are heard best: full weight down to 10 dB under the
    // loudest, none at the silence floor.
    let weight = |t: usize| {
        let under = (top_a - p.level[t]).min(top_b - q.level[t]);
        ((silence_db - under) / (silence_db - 10.0).max(1.0)).clamp(0.0, 1.0)
    };
    let weight: Vec<f64> = (0..frames).map(weight).collect();
    let hz: Vec<Option<f64>> = (0..frames)
        .map(|t| p.pitch.f0[t].filter(|_| heard(t)))
        .collect();
    let mut found = ranges::measure(
        a,
        b,
        &Given {
            rate,
            frames,
            gain_db: gain,
            hz: &hz,
            on: &(0..frames).map(on).collect::<Vec<_>>(),
            weight: &weight,
        },
    )?;

    // Clear in both and on the same note, or notes are compared with gaps.
    let clear: Vec<Option<(f64, f64)>> = (0..frames)
        .map(|t| {
            let (x, y) = (p.pitch.f0[t]?, q.pitch.f0[t]?);
            let sure = p.pitch.strength[t].min(q.pitch.strength[t]) > 0.9;
            let creak = p.pitch.creak[t] || q.pitch.creak[t];
            (sure && !creak && heard(t) && (y / x).ln().abs() < 0.03).then_some((x, y))
        })
        .collect();
    let sung = notes::measure(
        a,
        b,
        &notes::Given {
            rate,
            frames,
            gain_db: gain,
            hz: &clear,
            edges: &found.edges,
            weight: &weight,
        },
    );
    for (band, error) in found.average.iter_mut().zip(&sung.average) {
        band.notes_error_db = *error;
    }

    let range_hz = |x: &[Found]| -> Vec<Option<(f64, f64)>> {
        x.iter().map(|v| v.map(|v| found.edges[v.1])).collect()
    };
    let track = |property| {
        let values: Vec<Option<f64>> = (0..frames)
            .map(|t| {
                if !on(t) {
                    return None;
                }
                match property {
                    Property::Loudness => Some(loudness(t)),
                    Property::Voicing => heard(t).then(|| voicing(t)),
                    Property::Pitch => pitch(t),
                    Property::Timbre => both(t).then(|| timbre(t)),
                    Property::Brightness => both(t).then(|| brightness(t)),
                    Property::Clarity => clarity(t),
                    Property::PulseTiming => timing(t),
                    Property::Clicks => Some(clicks(t)),
                    Property::Breath => found.breath[t].map(|v| v.0),
                    Property::Distortion => found.distortion[t].map(|v| v.0),
                    Property::Notes => sung.found[t].map(|v| v.0),
                }
            })
            .collect();
        Track {
            property,
            difference: values.iter().map(|d| d.unwrap_or(0.0) as f32).collect(),
            measured: values.iter().map(Option::is_some).collect(),
            range_hz: match property {
                Property::Breath => range_hz(&found.breath),
                Property::Distortion => range_hz(&found.distortion),
                Property::Notes => range_hz(&sung.found),
                _ => Vec::new(),
            },
        }
    };
    let tracks = Property::ALL.into_iter().map(track).collect();
    Ok(Measured {
        tracks,
        weight,
        gain_db: gain,
        bands: found.average,
    })
}

/// How far under its loudest moment a voice is still heard, dB.
const VOICE_DB: f64 = 35.0;

/// Level of a frame that holds nothing but the last bits of a 24-bit file.
const NO_SOUND_DB: f64 = -100.0;

/// Whether the pitch search took `chosen` for a voice whose period is `other`.
///
/// Every multiple of a period fits as well as the period, so a shorter `other`
/// is the true one if it fits at all, and a longer one only if it fits better.
fn slipped(x: &[f32], c: isize, chosen: f64, other: f64) -> bool {
    let margin = if other < chosen { -0.15 } else { 0.02 };
    repeats(x, c, other) > repeats(x, c, chosen) + margin
}

fn median(x: impl Iterator<Item = f64>) -> f64 {
    let mut v: Vec<f64> = x.collect();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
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
    // Ripple under 1% of the level is a steady sound: two of them agree.
    let (fx, fy) = (0.01 * mx + 1e-9, 0.01 * my + 1e-9);
    let (mut dot, mut u, mut v) = (n * fx * fy, n * fx * fx, n * fy * fy);
    for (x, y) in x.iter().zip(y) {
        dot += (x - mx) * (y - my);
        u += (x - mx).powi(2);
        v += (y - my).powi(2);
    }
    dot / (u * v).sqrt()
}

/// How far step `i` rises over the loudest of what lies 4 to 12 ms either
/// side of it, dB, in the highest band, where a click shows most. Energy under
/// `quiet` counts as silence.
fn stands_out<const B: usize>(x: &[[f64; B]], i: usize, quiet: f64) -> f64 {
    let e = |i: usize| x.get(i).map_or(0.0, |v| v[B - 1] * v[B - 1]);
    let around = (4..=12)
        .flat_map(|d| [i.checked_sub(d).map_or(0.0, e), e(i + d)])
        .fold(0.0, f64::max);
    (10.0 * ((e(i) + quiet) / (around + quiet)).log10()).max(0.0)
}

/// Energy 70 dB under the loudest millisecond, all bands together.
fn quietest<const B: usize>(x: &[[f64; B]]) -> f64 {
    let loudest = x.iter().map(|v| v.iter().map(|e| e * e).sum::<f64>());
    1e-7 * loudest.fold(0.0, f64::max) + 1e-9
}
