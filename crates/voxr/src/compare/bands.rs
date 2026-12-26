//! Spectra, filtered bands and fine envelopes shared by every property.

use numr::algorithm::fft::{FftAlgorithms, FftNormalization};
use numr::dtype::Complex64;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

use crate::error::Result;

/// Bands of the mel spectrum, 100 Hz to 11 kHz, or to 90% of what the sample
/// rate holds.
pub(super) const MEL: usize = 24;
/// Upper edges, Hz, of the bands whose fine envelope is followed.
/// The last holds everything above speech's strongest treble, where a click
/// stands out most.
pub(super) const EDGES: [f64; 6] = [800.0, 1600.0, 2600.0, 3800.0, 5400.0, f64::INFINITY];
/// Fine envelope steps per second.
pub(super) const FINE: f64 = 1000.0;
/// Frames transformed in one batch.
const BATCH: usize = 256;

/// Power spectra of Hann windows of `len` samples centred on `centres`.
fn spectra(
    x: &[f32],
    centres: &[usize],
    len: usize,
    mut each: impl FnMut(usize, &[Complex64]),
) -> Result<usize> {
    let n = len.next_power_of_two();
    let window: Vec<f32> = (0..len)
        .map(|i| {
            let a = std::f64::consts::TAU * (i as f64 + 0.5) / len as f64;
            (0.5 - 0.5 * a.cos()) as f32
        })
        .collect();
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    for (part, group) in centres.chunks(BATCH).enumerate() {
        let mut frames = vec![0.0f32; group.len() * n];
        for (row, &c) in frames.chunks_exact_mut(n).zip(group) {
            for (i, (slot, w)) in row.iter_mut().zip(&window).enumerate() {
                if let Some(v) = (c + i).checked_sub(len / 2).and_then(|j| x.get(j)) {
                    *slot = v * w;
                }
            }
        }
        let input = Tensor::<CpuRuntime>::from_slice(&frames, &[group.len(), n], &device)?;
        let out: Vec<Complex64> = client
            .rfft(&input, FftNormalization::None)?
            .contiguous()?
            .try_to_vec()?;
        for (i, row) in out.chunks_exact(n / 2 + 1).enumerate() {
            each(part * BATCH + i, row);
        }
    }
    Ok(n)
}

fn power(c: &Complex64) -> f64 {
    f64::from(c.re).powi(2) + f64::from(c.im).powi(2)
}

fn hz_mel(hz: f64) -> f64 {
    1127.0 * (1.0 + hz / 700.0).ln()
}

/// Lowest and highest edge of the bands of [`mel`], Hz.
fn voice_span(rate: f64) -> (f64, f64) {
    (100.0, (0.45 * rate).min(11_000.0))
}

/// Centre of each band of [`mel`], Hz.
pub(super) fn mel_centres(rate: f64) -> [f64; MEL] {
    centres_in(voice_span(rate))
}

/// Centres, Hz, of `N` mel bands between the two ends of `span`.
pub(super) fn centres_in<const N: usize>(span: (f64, f64)) -> [f64; N] {
    let (lo, hi) = (hz_mel(span.0), hz_mel(span.1));
    std::array::from_fn(|i| {
        let mel = lo + (hi - lo) * (i + 1) as f64 / (N + 1) as f64;
        700.0 * ((mel / 1127.0).exp() - 1.0)
    })
}

/// Energy per mel band and 5 ms frame, over 25 ms.
pub(super) fn mel(x: &[f32], rate: f64, frames: usize) -> Result<Vec<[f64; MEL]>> {
    mel_in(x, rate, frames, 0.025, voice_span(rate))
}

/// Energy per frame in `N` mel bands between the two ends of `span`, Hz, over
/// `seconds`.
pub(super) fn mel_in<const N: usize>(
    x: &[f32],
    rate: f64,
    frames: usize,
    seconds: f64,
    span: (f64, f64),
) -> Result<Vec<[f64; N]>> {
    let (lo, hi) = (hz_mel(span.0), hz_mel(span.1));
    let centres = centres(frames, super::HOP_S, rate);
    let len = (seconds * rate) as usize;
    let n = len.next_power_of_two();
    // Triangles: a bin at position `p` shares its energy between the bands
    // below and above it.
    let place: Vec<f64> = (0..=n / 2)
        .map(|k| (hz_mel(k as f64 * rate / n as f64) - lo) / (hi - lo) * (N + 1) as f64)
        .collect();
    let mut out = vec![[0.0; N]; frames];
    spectra(x, &centres, len, |t, row| {
        for (c, p) in row.iter().zip(&place).filter(|(_, p)| **p > 0.0) {
            let (band, share, e) = (*p as usize, p.fract(), power(c));
            if (1..=N).contains(&band) {
                out[t][band - 1] += e * (1.0 - share);
            }
            if band < N {
                out[t][band] += e * share;
            }
        }
    })?;
    Ok(out)
}

/// Loudness inside each of [`EDGES`] every millisecond, over 4 ms.
pub(super) fn fine(x: &[f32], rate: f64) -> Result<Vec<[f64; EDGES.len()]>> {
    let steps = (x.len() as f64 / rate * FINE) as usize;
    let len = (0.004 * rate) as usize;
    let n = len.next_power_of_two();
    let band: Vec<Option<usize>> = (0..=n / 2)
        .map(|k| {
            let hz = k as f64 * rate / n as f64;
            EDGES.iter().position(|e| hz > 0.0 && hz < *e)
        })
        .collect();
    let mut out = vec![[0.0; EDGES.len()]; steps];
    spectra(x, &centres(steps, 1.0 / FINE, rate), len, |t, row| {
        for (c, b) in row.iter().zip(&band) {
            if let Some(b) = b {
                out[t][*b] += power(c);
            }
        }
        out[t].iter_mut().for_each(|v| *v = v.sqrt());
    })?;
    Ok(out)
}

fn centres(count: usize, hop_s: f64, rate: f64) -> Vec<usize> {
    (0..count)
        .map(|t| ((t as f64 + 0.5) * hop_s * rate) as usize)
        .collect()
}

/// `x` between `lo` and `hi` Hz, with soft edges and no delay.
pub(super) fn band_pass(x: &[f32], rate: f64, lo: f64, hi: f64) -> Result<Vec<f32>> {
    let n = (x.len() + rate as usize / 10).next_power_of_two();
    let mut padded = x.to_vec();
    padded.resize(n, 0.0);
    let device = CpuDevice::new();
    let client = CpuClient::new(device.clone());
    let input = Tensor::<CpuRuntime>::from_slice(&padded, &[n], &device)?;
    let mut bins: Vec<Complex64> = client
        .rfft(&input, FftNormalization::None)?
        .contiguous()?
        .try_to_vec()?;
    let soft = 30.0;
    for (k, c) in bins.iter_mut().enumerate() {
        let hz = k as f64 * rate / n as f64;
        let g = 1.0 / (1.0 + ((lo - hz) / soft).exp()) / (1.0 + ((hz - hi) / soft).exp());
        c.re *= g as f32;
        c.im *= g as f32;
    }
    let bins = Tensor::<CpuRuntime>::from_slice(&bins, &[n / 2 + 1], &device)?;
    let mut out: Vec<f32> = client
        .irfft(&bins, Some(n), FftNormalization::Backward)?
        .contiguous()?
        .try_to_vec()?;
    out.truncate(x.len());
    Ok(out)
}

pub(super) fn energy(x: &[f32], c: isize, half: isize) -> f64 {
    let from = usize::try_from(c - half).unwrap_or(0).min(x.len());
    let to = usize::try_from(c + half).unwrap_or(0).min(x.len());
    x[from..to].iter().map(|v| f64::from(*v).powi(2)).sum()
}

/// Similarity of two neighbouring periods around `c` for every whole lag within
/// 7% of `period` samples.
fn similarities(x: &[f32], c: isize, period: f64) -> Vec<f64> {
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
        .collect()
}

/// The best of [`similarities`].
pub(super) fn repeats(x: &[f32], c: isize, period: f64) -> f64 {
    let all = similarities(x, c, period);
    all.into_iter().fold(0.0, f64::max)
}

/// Like [`repeats`], with the best lag between two samples: a period is seldom
/// a whole number of them, and the rest would look like breath.
pub(super) fn repeats_exactly(x: &[f32], c: isize, period: f64) -> f64 {
    let all = similarities(x, c, period);
    let best = (0..all.len()).max_by(|a, b| all[*a].total_cmp(&all[*b]));
    let Some(k) = best else { return 0.0 };
    let bend = match (k.checked_sub(1).map(|k| all[k]), all.get(k + 1)) {
        (Some(before), Some(after)) => {
            let bend = before - 2.0 * all[k] + after;
            if bend < 0.0 {
                (before - after).powi(2) / (-8.0 * bend)
            } else {
                0.0
            }
        }
        _ => 0.0,
    };
    (all[k] + bend).clamp(0.0, 1.0)
}

/// Both signals without the delay between them, cut to one length, and that
/// delay in samples. Last come the whole frames cut off the start of `a`.
///
/// The same waveform is matched to the sample. A rebuilt voice, whose pulses
/// lie elsewhere in their periods, is matched by its loudness alone.
pub(super) fn line_up(
    a: &[f32],
    b: &[f32],
    rate: f64,
    max_s: f64,
) -> Result<(Vec<f32>, Vec<f32>, isize, usize)> {
    let reach = (max_s * FINE) as isize;
    let (p, q) = (fine(a, rate)?, fine(b, rate)?);
    let sharp = agreement(&rises(&p, 0), &rises(&q, 0), reach);
    let best = sharp.iter().fold(0.0, |m: f64, s| m.max(s.1));
    let match_at = |d: isize| -> f64 {
        let (mut dot, mut u, mut v) = (0.0, 1e-12, 1e-12);
        for (i, x) in a.iter().enumerate() {
            if let Some(y) = i.checked_add_signed(d).and_then(|j| b.get(j)) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                dot += x * y;
                u += x * x;
                v += y * y;
            }
        }
        dot / f64::sqrt(u * v)
    };
    // Envelopes a pitch period apart agree nearly as well as the right ones,
    // so every good candidate is tried on the waveform.
    let near = if reach > 0 {
        (0.0005 * rate).ceil() as isize
    } else {
        0
    };
    let mut tried: Vec<isize> = sharp
        .iter()
        .filter(|s| s.1 >= 0.7 * best)
        .map(|s| (s.0 as f64 * rate / FINE).round() as isize)
        .flat_map(|c| c - near..=c + near)
        .collect();
    tried.sort_unstable_by_key(|d| (d.abs(), *d));
    tried.dedup();
    let (exact, fit) = tried
        .into_iter()
        .map(|d| (d, match_at(d)))
        .fold((0, f64::NEG_INFINITY), |m, x| if x.1 > m.1 { x } else { m });
    let shift = if fit > SAME_WAVE {
        exact
    } else {
        let slow = slow_agreement(&p, &q, reach);
        let best = slow.iter().fold(0.0, |m: f64, s| m.max(s.1));
        // The peak is broad: the shortest delay that is as good will do.
        let d = slow.iter().find(|s| s.1 >= 0.98 * best).map_or(0, |s| s.0);
        (d as f64 * rate / FINE).round() as isize
    };
    // Cut `a` by whole frames, so that the rest keeps its place in time.
    let hop = super::HOP_S * rate;
    let skipped = ((-shift).max(0) as f64 / hop).ceil() as usize;
    let from = (skipped as f64 * hop).round() as isize;
    let a = &a[(from as usize).min(a.len())..];
    let b = &b[((from + shift).max(0) as usize).min(b.len())..];
    let n = a.len().min(b.len());
    Ok((a[..n].to_vec(), b[..n].to_vec(), shift, skipped))
}

/// Correlation above which two files hold the same waveform.
const SAME_WAVE: f64 = 0.9;

/// Rises and falls of the loudness, averaged over `half` steps either side: a
/// steady hum says nothing about time.
fn rises(x: &[[f64; EDGES.len()]], half: usize) -> Vec<f64> {
    let mut sum = vec![0.0];
    for v in x {
        sum.push(sum[sum.len() - 1] + v.iter().sum::<f64>());
    }
    let mean = |i: usize| {
        let (from, to) = (i.saturating_sub(half), (i + half + 1).min(x.len()));
        (sum[to] - sum[from]) / (to - from) as f64
    };
    (1..x.len()).map(|i| mean(i) - mean(i - 1)).collect()
}

/// Agreement of the rises and falls in every range, each counting the same and
/// in decibels: by plain loudness the loudest range alone would decide, and a
/// few strong pulses in it move the answer by milliseconds. Smoothed over
/// 20 ms, longer than most voice periods.
fn slow_agreement(
    a: &[[f64; EDGES.len()]],
    b: &[[f64; EDGES.len()]],
    reach: isize,
) -> Vec<(isize, f64)> {
    let one = |x: &[[f64; EDGES.len()]], band: usize| {
        let top = x.iter().map(|v| v[band]).fold(1e-30, f64::max);
        let db: Vec<[f64; EDGES.len()]> = x
            .iter()
            .map(|v| {
                let mut only = [0.0; EDGES.len()];
                // 80 dB under the loudest moment is silence.
                only[band] = (v[band] / top + 1e-4).log10();
                only
            })
            .collect();
        let mut rise = rises(&db, 10);
        let size = rise.iter().map(|v| v * v).sum::<f64>().sqrt();
        // A range without any change says nothing.
        rise.iter_mut().for_each(|v| *v /= size.max(1e-9));
        rise
    };
    (0..EDGES.len())
        .map(|band| agreement(&one(a, band), &one(b, band), reach))
        .reduce(|mut sum, band| {
            sum.iter_mut().zip(band).for_each(|(s, g)| s.1 += g.1);
            sum
        })
        .unwrap_or_default()
}

/// Agreement of `b` moved by each shift within `reach` steps, nearest first.
fn agreement(a: &[f64], b: &[f64], reach: isize) -> Vec<(isize, f64)> {
    let mut shifts: Vec<isize> = (-reach..=reach).collect();
    shifts.sort_unstable_by_key(|d| (d.abs(), *d));
    shifts
        .into_iter()
        .map(|d| {
            let pairs = a
                .iter()
                .enumerate()
                .filter_map(|(i, v)| Some(v * b.get(i.checked_add_signed(d)?)?));
            (d, pairs.sum())
        })
        .collect()
}
