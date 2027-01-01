//! Compressed-audio decoding via symphonia, with Opus registered beside its
//! own codecs, and every file trimmed as ffmpeg trims it: Opus pre-skip,
//! an MP4 audio track's edit list, and the gapless trims a demuxer reads
//! (an MP3's LAME header). A video file decodes its first audio track.
//!
//! Complements [`crate::wav::decode`], which parses uncompressed RIFF/WAVE bytes
//! directly. This module hands the same job — and any container symphonia can
//! probe — to symphonia's decoders, and returns the same [`WavData`] shape at
//! the file's native rate. Downmix and rate conversion are NOT done here: the
//! caller reaches for [`crate::resample::to_mono_at_rate`], so there is exactly
//! one downmix implementation and one resampler in the crate.
//!
//! **CPU-only, one decode pass.** Every sample format symphonia can hand back
//! (float, signed/unsigned integer, 8 through 32 bits) is converted to `f32` in
//! [`push_frame`](super::frames) as each packet arrives, so the whole file is visited once.

use std::ops::Range;
use std::sync::OnceLock;

use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioCodecParameters;
use symphonia::core::codecs::audio::well_known::CODEC_ID_FLAC;
use symphonia::core::codecs::registry::CodecRegistry;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, Track};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::error::{Error, Result};

use super::frames::IntScale;
use super::opus::OpusDecoder;
use super::part::{Part, Step};
use super::trims::Trims;
use crate::wav::decode::WavData;

/// symphonia's codecs, with Opus.
pub(super) fn codecs() -> &'static CodecRegistry {
    static CODECS: OnceLock<CodecRegistry> = OnceLock::new();
    CODECS.get_or_init(|| {
        let mut registry = CodecRegistry::new();
        symphonia::default::register_enabled_codecs(&mut registry);
        registry.register_audio_decoder::<OpusDecoder>();
        registry
    })
}

/// The highest AAC core rate SBR doubles: an HE-AAC stream codes its
/// low band at half its output rate, at most 24 kHz.
pub(super) const SBR_CORE_MAX: u32 = 24_000;

/// The most samples one packet can hold, all channels counted. The largest
/// real packet, a FLAC block of 65535 frames in 8 channels, is an eighth of it.
const MAX_PACKET_SAMPLES: u64 = 1 << 22;

/// An error when `params` declares a packet no real file has. Decoders reserve
/// a whole packet up front, so a damaged header would cost gigabytes.
pub(super) fn refuse_huge_packet(params: &AudioCodecParameters) -> Result<()> {
    let frames = params.max_frames_per_packet.unwrap_or(0);
    let channels = params.channels.as_ref().map_or(1, |c| c.count().max(1)) as u64;
    if frames.saturating_mul(channels) > MAX_PACKET_SAMPLES {
        return Err(bad(format!(
            "the header declares packets of {frames} frames in {channels} channel(s), which no audio file has"
        )));
    }
    Ok(())
}

/// An error for 32-bit stereo FLAC. It can code the difference of its channels
/// in 33 bits, which symphonia reads as noise.
pub(super) fn refuse_wide_flac(params: &AudioCodecParameters) -> Result<()> {
    let stereo = params.channels.as_ref().map_or(2, |c| c.count()) == 2;
    if params.codec == CODEC_ID_FLAC && stereo && params.bits_per_sample.unwrap_or(0) >= 32 {
        return Err(unsupported(
            "32-bit stereo FLAC, which symphonia does not decode".to_string(),
        ));
    }
    Ok(())
}

/// A refusal of a well-formed file voxr does not decode, from symphonia's
/// "unsupported" errors and voxr's own checks.
pub(super) fn unsupported(reason: String) -> Error {
    Error::Unsupported { reason }
}

/// `e` as voxr's error for `what`: [`Error::Unsupported`] when symphonia
/// does not support the stream, else a bad input.
pub(super) fn symphonia_error(what: &str, e: SymphoniaError) -> Error {
    match e {
        SymphoniaError::Unsupported(_) => unsupported(format!("{what}: {e}")),
        e => bad(format!("{what}: {e}")),
    }
}

pub(super) fn bad(reason: String) -> Error {
    Error::InvalidArgument {
        arg: "audio bytes",
        reason,
    }
}

/// `track` and its audio codec parameters, when it is audio a registered
/// decoder decodes.
pub(super) fn decodable(track: &Track) -> Option<(&Track, AudioCodecParameters)> {
    track
        .codec_params
        .as_ref()
        .and_then(CodecParameters::audio)
        .filter(|p| codecs().get_audio_decoder(p.codec).is_some())
        .map(|p| (track, p.clone()))
}

/// A demuxer for the file `mss` holds.
pub(super) fn open_format<'a>(
    mss: MediaSourceStream<'a>,
    hint: Option<&str>,
) -> Result<Box<dyn FormatReader + 'a>> {
    let mut probe_hint = Hint::new();
    if let Some(ext) = hint {
        probe_hint.with_extension(ext);
    }
    symphonia::default::get_probe()
        .probe(
            &probe_hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| symphonia_error("probing audio format", e))
}

/// The first audio track of `mss` decoded to interleaved `f32` at its own
/// rate, trimmed by `trims` as ffmpeg trims it. An Ogg file can join several
/// streams end to end: each is decoded and trimmed on its own, and they play
/// one after the other.
pub(super) fn decode_stream(
    mss: MediaSourceStream<'_>,
    hint: Option<&str>,
    trims: Trims,
    int_scale: IntScale,
) -> Result<WavData> {
    let mut format = open_format(mss, hint)?;

    let mut whole: Option<WavData> = None;
    loop {
        let (part, another) = decode_part(format.as_mut(), trims.clone(), int_scale)?;
        if let Some(part) = part {
            if let Some(whole) = &mut whole {
                let was = (whole.sample_rate, usize::from(whole.channels));
                let is = (part.sample_rate, usize::from(part.channels));
                if was != is {
                    return Err(spec_change(was, is));
                }
                whole.samples.extend_from_slice(&part.samples);
            } else {
                whole = Some(part);
            }
        }
        if !another {
            break;
        }
    }
    whole.ok_or_else(|| bad("decoded audio is empty".to_string()))
}

/// The most often an edit list may play a track's media over. A small file
/// can hold a long list, and each edit in it can play the whole track.
const MAX_REPEATS: usize = 4;

/// Keeps only the `parts` of `samples`, frame ranges of its `frames`, in the
/// order given.
fn keep_parts(
    samples: &mut Vec<f32>,
    channels: usize,
    frames: usize,
    parts: &[Range<usize>],
) -> Result<()> {
    if let [only] = parts {
        samples.truncate(only.end * channels);
        samples.drain(..only.start * channels);
        return Ok(());
    }
    let total = parts
        .iter()
        .fold(0usize, |sum, part| sum.saturating_add(part.len()));
    if total > frames.saturating_mul(MAX_REPEATS) {
        return Err(unsupported(format!(
            "the edit list plays {total} frames of a track of {frames}, more than {MAX_REPEATS} times over"
        )));
    }
    let cap = total
        .checked_mul(channels)
        .ok_or_else(|| unsupported("the edit list is too large for memory".to_string()))?;
    let mut kept = Vec::with_capacity(cap);
    for part in parts {
        kept.extend_from_slice(&samples[part.start * channels..part.end * channels]);
    }
    *samples = kept;
    Ok(())
}

/// A refusal of audio that changes its rate or channels from `was` to `is`.
pub(super) fn spec_change(was: (u32, usize), is: (u32, usize)) -> Error {
    unsupported(format!(
        "the audio changes from {} Hz, {} channel(s) to {} Hz, {} channel(s) mid-stream",
        was.0, was.1, is.0, is.1
    ))
}

/// The stream `format` is at, decoded to its end and trimmed, and whether
/// another one follows it. `None` when it holds no audio.
fn decode_part(
    format: &mut dyn FormatReader,
    trims: Trims,
    int_scale: IntScale,
) -> Result<(Option<WavData>, bool)> {
    let mut part = Part::open(format, trims, int_scale, false)?;
    // Interleaved samples at the source rate; the caller downmixes/resamples.
    let mut samples: Vec<f32> = Vec::new();
    let another = loop {
        match part.decode_next(format, &mut samples)? {
            Step::Packet { .. } => {}
            Step::End => break false,
            Step::NextPart => break true,
        }
    };
    let Some((sample_rate, channels)) = part.spec() else {
        return Ok((None, another));
    };
    let frames = samples.len() / usize::from(channels);
    let plays: Vec<Range<usize>> = part
        .windows()
        .iter()
        .map(|window| {
            let to = window.end(frames, true);
            window.skip.min(to)..to
        })
        .collect();
    keep_parts(&mut samples, usize::from(channels), frames, &plays)?;

    if samples.is_empty() {
        return Ok((None, another));
    }

    let whole = WavData {
        samples,
        sample_rate,
        channels,
        layout: part.layout(),
    };
    Ok((Some(whole), another))
}
