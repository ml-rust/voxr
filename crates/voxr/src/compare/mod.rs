//! Side-by-side comparison of two recordings of the same performance: where
//! they differ, in what, and by how much.
//!
//! [`compare`] is for a copy that keeps the reference's timing, such as a
//! vocoder, a codec, a voice rebuilt from measurements, or an edited take. It
//! follows each [`Property`] along both signals and reports each stretch
//! where one leaves the range that harmless processing produces, as a
//! [`Spot`]. It does not align two different readings of a sentence, and it
//! does not say whether a voice sounds natural.
//!
//! For one number over a whole file, see
//! [`multi_resolution_stft_distance`](crate::spectral::multi_resolution_stft_distance).
//!
//! **CPU-only.** The transforms run batched through numr's CPU client. What
//! follows them is a different, short search per frame.

mod bands;
mod notes;
mod ranges;
mod spots;
mod tracks;

use crate::error::{Error, Result};
pub use spots::{Moment, Spot};

/// Seconds between the frames of a [`Track`].
pub const HOP_S: f64 = 0.005;

/// What is compared. Every value is test minus reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Property {
    /// Level, dB, after the constant gain between the files is taken out.
    Loudness,
    /// Voice where the reference has none (positive), or none where it has
    /// voice (negative), as a share of the frames nearby.
    Voicing,
    /// Pitch, semitones. 0 where either signal has no pitch.
    Pitch,
    /// Distance between the two spectral shapes, dB over mel bands, whatever
    /// their level. Never negative.
    Timbre,
    /// Treble against bass, dB. Negative is muffled.
    Brightness,
    /// How exactly the voice repeats from one period to the next. Negative is
    /// breath or static where the reference has clean voice.
    Clarity,
    /// How far the rises and falls inside each voice period, 1 ms at a time,
    /// miss those of the reference. 0 is the same moments, 1 is unrelated.
    /// Never negative.
    PulseTiming,
    /// Height of a sudden peak that the reference does not have, dB over what
    /// surrounds it. Never negative.
    Clicks,
    /// Breath against voice, dB, in the one of [`Comparison::bands`] that
    /// differs most. Positive is more breath than the reference, negative is
    /// too clean, as in a buzzing copy. A fast glide of the pitch hides part of
    /// it above 2 kHz.
    Breath,
    /// Distance between the two spectra, dB, in the range that differs most,
    /// beyond what two takes of the same noise differ by. Reaches as high as the
    /// sample rate does, and finds whistles, holes and ringing that a coarse
    /// shape hides. Never negative.
    Distortion,
    /// How far the notes of a clear voice are off in loudness, dB: the root mean
    /// square over all notes up to 5 kHz. Finds blurred vowels and weak words
    /// that fade into each other, which [`Property::Timbre`] is too coarse for and
    /// [`Property::Distortion`] takes for chance. Never negative.
    Notes,
}

impl Property {
    /// Every property, in the order [`Comparison::tracks`] holds them.
    pub const ALL: [Self; 11] = [
        Self::Loudness,
        Self::Voicing,
        Self::Pitch,
        Self::Timbre,
        Self::Brightness,
        Self::Clarity,
        Self::PulseTiming,
        Self::Clicks,
        Self::Breath,
        Self::Distortion,
        Self::Notes,
    ];
}

/// One property over time.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// What was measured.
    pub property: Property,
    /// Test minus reference per frame, in the unit of the property. Frame `t`
    /// is centred at `(t + 0.5) * HOP_S` in the reference.
    pub difference: Vec<f32>,
    /// Whether the property could be measured in the frame. Where it is
    /// `false`, `difference` is 0 because nothing is known, not because the
    /// signals agree: pitch where one has no clear voice, for example.
    pub measured: Vec<bool>,
    /// The frequencies that differ most per frame, Hz. Empty for properties
    /// that are not measured by range.
    pub range_hz: Vec<Option<(f64, f64)>>,
}

/// Averages over everything heard, for one range of frequencies.
///
/// They show a small difference that lasts the whole file, such as a voice
/// that is a little too thin or too clean, which no single [`Spot`] does. No
/// tolerance is applied, so they also serve to tune a synthesiser. `None` is
/// where nothing could be measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Band {
    /// Lower end, Hz.
    pub from_hz: f64,
    /// Upper end, Hz.
    pub to_hz: f64,
    /// Level of the test signal over the reference, dB.
    pub level_db: Option<f64>,
    /// Breath against voice, dB. Positive is more breath than the reference.
    /// Breath more than 23 dB under the voice counts as 23 dB under it.
    pub breath_db: Option<f64>,
    /// Size of [`Property::Distortion`], dB.
    pub distortion_db: Option<f64>,
    /// How far the level strays from the reference at a time, dB: the root mean
    /// square over 55 ms stretches. Too much in one place does not make up for
    /// too little in another, as it does in `level_db`.
    pub level_error_db: Option<f64>,
    /// The same for `breath_db`.
    pub breath_error_db: Option<f64>,
    /// Size of [`Property::Notes`], dB: the root mean square over clear voice.
    pub notes_error_db: Option<f64>,
}

/// Result of [`compare`].
#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    /// One track per [`Property::ALL`].
    pub tracks: Vec<Track>,
    /// Stretches that differ by more than their tolerance, worst first.
    pub spots: Vec<Spot>,
    /// Places where the test signal goes wrong, all properties taken together,
    /// worst first.
    pub moments: Vec<Moment>,
    /// The whole file, range by range, from low to high.
    pub bands: Vec<Band>,
    /// How much later the test signal runs, seconds. Taken out before
    /// comparing.
    pub delay_s: f64,
    /// Constant gain of the test signal, dB. Taken out before comparing. 0
    /// where the two are never heard at the same time.
    pub gain_db: f64,
}

/// Settings for [`compare`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompareOptions {
    /// Largest delay between the files to look for, seconds. Default 0.05.
    pub max_delay_s: f64,
    /// Moments this far below the loudest one, dB, are not compared.
    /// Default 40.
    pub silence_db: f64,
    /// Multiplies every tolerance. Above 1 reports only larger differences.
    /// Default 1.
    pub tolerance: f64,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            max_delay_s: 0.05,
            silence_db: 40.0,
            tolerance: 1.0,
        }
    }
}

/// Compare `test` against `reference`, both mono at `sample_rate`.
///
/// Only the length the two share is compared.
///
/// # Errors
/// [`Error::InvalidArgument`] when `sample_rate` is below 16 kHz, a signal is
/// shorter than 0.1 s, a sample is not finite, an option is negative, or
/// `silence_db` is 0.
pub fn compare(
    reference: &[f32],
    test: &[f32],
    sample_rate: u32,
    options: CompareOptions,
) -> Result<Comparison> {
    let bad = |arg, reason| Err(Error::InvalidArgument { arg, reason });
    if sample_rate < 16_000 {
        return bad(
            "sample_rate",
            format!("needs 16000 or more, got {sample_rate}"),
        );
    }
    let least = sample_rate as usize / 10;
    if reference.len() < least || test.len() < least {
        return bad(
            "reference",
            format!(
                "both signals need 0.1 s, got {} and {} samples",
                reference.len(),
                test.len()
            ),
        );
    }
    if reference.iter().chain(test).any(|v| !v.is_finite()) {
        return bad("test", "a sample is not finite".to_string());
    }
    let o = options;
    if [o.max_delay_s, o.silence_db, o.tolerance]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return bad("options", format!("values must be 0 or more: {o:?}"));
    }
    if o.silence_db == 0.0 {
        return bad("options.silence_db", "0 leaves nothing to compare".into());
    }
    let rate = f64::from(sample_rate);
    let (a, b, delay, skipped) = bands::line_up(reference, test, rate, o.max_delay_s)?;
    let tracks::Measured {
        mut tracks,
        mut weight,
        gain_db,
        bands,
    } = tracks::measure(&a, &b, sample_rate, o.silence_db)?;
    // The test signal starts later in the performance: nothing is known about
    // the frames before.
    weight.splice(0..0, std::iter::repeat_n(0.0, skipped));
    for track in &mut tracks {
        track
            .difference
            .splice(0..0, std::iter::repeat_n(0.0, skipped));
        track
            .measured
            .splice(0..0, std::iter::repeat_n(false, skipped));
        if !track.range_hz.is_empty() {
            track
                .range_hz
                .splice(0..0, std::iter::repeat_n(None, skipped));
        }
    }
    let spots = spots::find(&tracks, &weight, o.tolerance);
    let moments = spots::moments(&tracks, &weight, o.tolerance);
    Ok(Comparison {
        tracks,
        spots,
        moments,
        bands,
        delay_s: delay as f64 / rate,
        gain_db,
    })
}
