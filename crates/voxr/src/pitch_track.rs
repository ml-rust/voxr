//! Continuous pitch tracking for resynthesis.
//!
//! [`estimate_pitch`](crate::estimate_pitch) judges every frame alone over a
//! window long enough for its lowest pitch, which suits averages but reports
//! many onsets, endings and breathy moments of real speech as unvoiced. This tracker compares
//! two stretches about one period long, centred on the frame, for every
//! candidate period, then picks the cheapest path through all frames: a weak
//! frame between two strong ones keeps its pitch, and an octave slip costs more
//! than it gains.
//!
//! **CPU-only.** Each candidate period has its own window length and the path
//! search is serial over frames, so there is no batched structure for a kernel.

use crate::error::{Error, Result};

/// Search range and costs for [`track_pitch`].
#[derive(Debug, Clone, Copy)]
pub struct TrackOptions {
    /// Lowest F0 to search for, Hz. Default 60.
    pub min_hz: f64,
    /// Highest F0 to search for, Hz. Default 500.
    pub max_hz: f64,
    /// Seconds between frames. Default 0.005.
    pub hop_s: f64,
    /// Similarity of neighbouring periods, `[0, 1]`, above which a frame leans
    /// towards voiced. Default 0.5.
    pub voicing: f64,
    /// Frames this far below the loudest one, dB, lean towards unvoiced.
    /// Default 45.
    pub silence_db: f64,
    /// Cost per octave of a jump faster than a voice can glide. Default 0.6.
    pub octave_jump: f64,
    /// Cost of switching between voiced and unvoiced. Default 0.2.
    pub switch: f64,
    /// Cost per octave outside the speaker's own range, which is half an octave
    /// either side of their middle pitch. It stops slips to a half or a third
    /// of the pitch. 0 turns it off. Default 0.2.
    pub range: f64,
    /// Also look for creaky voice, whose pulses are too slow or too uneven to
    /// repeat like a pitch. Those frames get the rate of their own pulses as
    /// `f0`, which may lie below `min_hz`, and are marked in
    /// [`ContinuousPitch::creak`]. Default `false`.
    pub creak: bool,
}

impl Default for TrackOptions {
    fn default() -> Self {
        Self {
            min_hz: 60.0,
            max_hz: 500.0,
            hop_s: 0.005,
            voicing: 0.5,
            silence_db: 45.0,
            octave_jump: 0.6,
            switch: 0.2,
            range: 0.2,
            creak: false,
        }
    }
}

/// Result of [`track_pitch`]. Frame `t` is centred at `(t + 0.5) * hop_s`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContinuousPitch {
    /// Hz per frame; `None` where the frame is unvoiced.
    pub f0: Vec<Option<f64>>,
    /// Similarity of neighbouring periods at the chosen pitch, or at the best
    /// candidate where the frame is unvoiced. `[0, 1]`.
    pub strength: Vec<f64>,
    /// Frames of creaky voice. All `false` unless [`TrackOptions::creak`] is on.
    pub creak: Vec<bool>,
    /// Seconds between frames.
    pub hop_s: f64,
}

/// Candidate periods kept per frame.
const CANDIDATES: usize = 8;
/// Shortest stretch compared, seconds: shorter ones match noise by chance.
const MIN_STRETCH_S: f64 = 1.0 / 150.0;
/// Fastest pitch movement a voice makes, octaves per second. Slower is free.
const FREE_GLIDE: f64 = 10.0;
/// Preference per octave for the shorter of two equally good periods.
const OCTAVE_COST: f64 = 0.03;

/// Two passes of a moving average `width` samples wide, centred.
fn smooth(x: &[f32], width: usize) -> Vec<f32> {
    let half = width / 2;
    let mut out = x.to_vec();
    for _ in 0..2 {
        let mut sum = Vec::with_capacity(out.len() + 1);
        let mut acc = 0.0f64;
        sum.push(0.0f64);
        for &v in &out {
            acc += f64::from(v);
            sum.push(acc);
        }
        let n = out.len();
        for (i, v) in out.iter_mut().enumerate() {
            let (a, b) = (i.saturating_sub(half), (i + half + 1).min(n));
            *v = ((sum[b] - sum[a]) / (b - a) as f64) as f32;
        }
    }
    out
}

/// Normalised similarity of the stretches half a period before and after
/// `centre`. Samples outside the signal count as silence.
fn similarity(x: &[f32], centre: isize, lag: usize, stretch: usize, floor: f64) -> f64 {
    let first = centre - (lag + stretch) as isize / 2;
    let (mut dot, mut a2, mut b2) = (0.0f64, floor, floor);
    let at = |i: isize| {
        usize::try_from(i)
            .ok()
            .and_then(|i| x.get(i))
            .copied()
            .map_or(0.0, f64::from)
    };
    if first >= 0 && first as usize + stretch + lag <= x.len() {
        let first = first as usize;
        for (&a, &b) in x[first..first + stretch].iter().zip(&x[first + lag..]) {
            let (a, b) = (f64::from(a), f64::from(b));
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
    } else {
        for i in first..first + stretch as isize {
            let (a, b) = (at(i), at(i + lag as isize));
            dot += a * b;
            a2 += a * a;
            b2 += b * b;
        }
    }
    dot / (a2 * b2).sqrt()
}

fn invalid(arg: &'static str, reason: String) -> Error {
    Error::InvalidArgument { arg, reason }
}

/// Best path through the candidates. State 0 is unvoiced, state `i + 1` is
/// candidate `i`. `middle` is the speaker's middle period, once known.
fn best_path(
    found: &[Vec<(f64, f64)>],
    level: &[f64],
    silence: f64,
    lag_min: usize,
    middle: Option<f64>,
    opts: &TrackOptions,
) -> Vec<usize> {
    let frames = found.len();
    let per_hop = 0.01 / opts.hop_s;
    let mut score: Vec<f64> = Vec::new();
    let mut from: Vec<Vec<usize>> = Vec::with_capacity(frames);
    for t in 0..frames {
        let quiet = 10.0 * (silence / level[t].max(1e-20)).log10();
        let mut own = vec![opts.voicing + (quiet / 10.0).clamp(0.0, 1.0)];
        own.extend(found[t].iter().map(|&(lag, s)| {
            let away = middle.map_or(0.0, |m| ((lag / m).log2().abs() - 0.5).max(0.0));
            s.min(1.0) - OCTAVE_COST * (lag / lag_min as f64).log2() - opts.range * away
        }));
        if t == 0 {
            score = own;
            from.push(Vec::new());
            continue;
        }
        let mut next = Vec::with_capacity(own.len());
        let mut back = Vec::with_capacity(own.len());
        for (j, &gain) in own.iter().enumerate() {
            let (mut best, mut arg) = (f64::NEG_INFINITY, 0);
            for (i, &s) in score.iter().enumerate() {
                let cost = match (i, j) {
                    (0, 0) => 0.0,
                    (0, _) | (_, 0) => opts.switch * per_hop,
                    _ => {
                        let ratio = found[t][j - 1].0 / found[t - 1][i - 1].0;
                        let jump = ratio.log2().abs() - FREE_GLIDE * opts.hop_s;
                        opts.octave_jump * per_hop * jump.max(0.0)
                    }
                };
                if s - cost > best {
                    (best, arg) = (s - cost, i);
                }
            }
            next.push(best + gain);
            back.push(arg);
        }
        score = next;
        from.push(back);
    }
    let mut state = (0..score.len())
        .max_by(|&a, &b| score[a].total_cmp(&score[b]))
        .unwrap_or(0);
    let mut path = vec![0usize; frames];
    for t in (0..frames).rev() {
        path[t] = state;
        if let Some(&s) = from[t].get(state) {
            state = s;
        }
    }
    path
}

/// Track the pitch of mono `samples` in `[-1, 1]` as one path through the
/// whole signal.
///
/// Yields `samples.len() / (hop_s * sample_rate)` frames.
///
/// Returns [`Error::InvalidArgument`] when `samples` is empty, `hop_s` is
/// shorter than one sample, `min_hz` is not positive, `max_hz` is not above
/// `min_hz`, or `max_hz` is above a twelfth of `sample_rate`.
pub fn track_pitch(
    samples: &[f32],
    sample_rate: u32,
    opts: TrackOptions,
) -> Result<ContinuousPitch> {
    let rate = f64::from(sample_rate);
    if samples.is_empty() {
        return Err(invalid(
            "samples",
            "must be non-empty, got 0 samples".into(),
        ));
    }
    if !(opts.min_hz.is_finite() && opts.min_hz > 0.0) {
        return Err(invalid(
            "opts.min_hz",
            format!("must be > 0, got {}", opts.min_hz),
        ));
    }
    if !(opts.max_hz > opts.min_hz && opts.max_hz <= rate / 12.0) {
        return Err(invalid(
            "opts.max_hz",
            format!(
                "must be in ({}, {}], got {}",
                opts.min_hz,
                rate / 12.0,
                opts.max_hz
            ),
        ));
    }
    if !(opts.hop_s.is_finite() && opts.hop_s * rate >= 1.0) {
        return Err(invalid(
            "opts.hop_s",
            format!("must be at least one sample, got {} s", opts.hop_s),
        ));
    }

    // The search runs on a slowed-down copy without the treble; the winner is
    // refined at the full rate.
    let factor = ((rate / 5500.0) as usize).max(1);
    let clean = smooth(samples, (rate / 1800.0).round() as usize | 1);
    let slow: Vec<f32> = clean.iter().step_by(factor).copied().collect();
    let slow_rate = rate / factor as f64;
    let frames = (samples.len() as f64 / (opts.hop_s * rate)) as usize;
    let centre = |t: usize| (t as f64 + 0.5) * opts.hop_s;

    let half = (0.01 * slow_rate) as usize;
    let level: Vec<f64> = (0..frames)
        .map(|t| {
            let c = (centre(t) * slow_rate) as usize;
            let part = &slow[c.saturating_sub(half).min(slow.len())..(c + half).min(slow.len())];
            part.iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                / part.len().max(1) as f64
        })
        .collect();
    let loudest = level.iter().copied().fold(0.0, f64::max);
    if loudest <= 0.0 {
        return Ok(ContinuousPitch {
            f0: vec![None; frames],
            strength: vec![0.0; frames],
            creak: vec![false; frames],
            hop_s: opts.hop_s,
        });
    }
    let silence = loudest * 10f64.powf(-opts.silence_db / 10.0);

    let lag_min = (slow_rate / opts.max_hz).floor() as usize;
    let lag_max = (slow_rate / opts.min_hz).ceil() as usize;
    let stretch = |lag: usize, rate: f64| lag.max((MIN_STRETCH_S * rate) as usize);
    // `(lag, similarity)` candidates per frame, best first.
    let mut curve = vec![0.0f64; lag_max + 2];
    let found: Vec<Vec<(f64, f64)>> = (0..frames)
        .map(|t| {
            let c = (centre(t) * slow_rate) as isize;
            for (lag, v) in curve.iter_mut().enumerate().skip(lag_min - 1) {
                let n = stretch(lag, slow_rate);
                *v = similarity(&slow, c, lag, n, silence * n as f64 * 0.1);
            }
            let mut peaks: Vec<(f64, f64)> = (lag_min..=lag_max)
                .filter(|&l| curve[l] > 0.25 && curve[l] >= curve[l - 1] && curve[l] > curve[l + 1])
                .map(|l| {
                    let (a, b, c) = (curve[l - 1], curve[l], curve[l + 1]);
                    let d = 0.5 * (a - c) / (a - 2.0 * b + c);
                    (l as f64 + d, b - 0.25 * (a - c) * d)
                })
                .collect();
            // A true period repeats at least as well as any whole fraction of it.
            let all = peaks.clone();
            peaks.retain(|&(l, s)| {
                !all.iter().any(|&(h, better)| {
                    let times = (l / h).round();
                    better > s && times >= 2.0 && (times * h / l - 1.0).abs() < 0.04
                })
            });
            peaks.sort_by(|a, b| b.1.total_cmp(&a.1));
            peaks.truncate(CANDIDATES);
            peaks
        })
        .collect();

    let mut path = best_path(&found, &level, silence, lag_min, None, &opts);
    let mut lags: Vec<f64> = path
        .iter()
        .zip(&found)
        .filter_map(|(&p, f)| p.checked_sub(1).and_then(|i| f.get(i)))
        .filter(|x| x.1 > 0.7)
        .map(|x| x.0)
        .collect();
    // A tenth of a second of clear voice is enough to know the speaker.
    if opts.range > 0.0 && lags.len() as f64 * opts.hop_s >= 0.1 {
        lags.sort_by(f64::total_cmp);
        let middle = lags[lags.len() / 2];
        path = best_path(&found, &level, silence, lag_min, Some(middle), &opts);
    }

    let mut f0 = Vec::with_capacity(frames);
    let mut strength = Vec::with_capacity(frames);
    for (t, &state) in path.iter().enumerate() {
        if state == 0 {
            f0.push(None);
            strength.push(found[t].first().map_or(0.0, |x| x.1.clamp(0.0, 1.0)));
            continue;
        }
        let (lag, s) = found[t][state - 1];
        strength.push(s.clamp(0.0, 1.0));
        // Refine at the full rate, within one slow sample.
        let guess = (lag * factor as f64).round() as usize;
        let lo = guess.saturating_sub(factor).max(2);
        let c = (centre(t) * rate) as isize;
        let n = stretch(guess, rate);
        let fine: Vec<f64> = (lo - 1..=guess + factor + 1)
            .map(|l| similarity(&clean, c, l, n, 1e-9))
            .collect();
        let k = (1..fine.len() - 1)
            .max_by(|&a, &b| fine[a].total_cmp(&fine[b]))
            .unwrap_or(1);
        let bend = fine[k - 1] - 2.0 * fine[k] + fine[k + 1];
        let shift = if bend < 0.0 {
            (0.5 * (fine[k - 1] - fine[k + 1]) / bend).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        f0.push(Some(rate / ((lo - 1 + k) as f64 + shift)));
    }
    let mut creak = vec![false; frames];
    if opts.creak {
        let hop = opts.hop_s * rate;
        let known: Vec<bool> = f0.iter().map(Option::is_some).collect();
        let voiced = |i: usize| known.get((i as f64 / hop) as usize).is_some_and(|v| *v);
        let gaps = crate::creak::find(&clean, rate, voiced);
        for (k, g) in gaps.iter().enumerate() {
            // The last pulse of a stretch rings on for half its gap.
            let last = gaps.get(k + 1).is_none_or(|n| n.from != g.to);
            let end = g.to + if last { (g.to - g.from) / 2 } else { 0 };
            for t in (g.from as f64 / hop) as usize..=(end as f64 / hop) as usize {
                if t < frames && !known[t] {
                    f0[t] = Some(rate / (g.to - g.from) as f64);
                    creak[t] = true;
                }
            }
        }
    }
    Ok(ContinuousPitch {
        f0,
        strength,
        creak,
        hop_s: opts.hop_s,
    })
}
