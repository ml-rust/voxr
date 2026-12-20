//! WebM, Matroska (MKV), and MP4 Opus audio muxing via `containr`.

use std::io::Cursor;

use containr::matroska::MatroskaAudio;
use containr::mkv::{self, DocType, MkvOptions};
use containr::mp4;
use containr::{EditEntry, EditList, Timebase, TrackKind};

use super::encode::{FRAME_SAMPLES_48K, OPUS_CLOCK_RATE_HZ, OpusFileOptions, encode_opus_packets};
use super::ogg::build_opus_head;
use crate::error::{Error, Result};

/// Duration of one 20 ms Opus packet in nanoseconds.
const FRAME_DURATION_NS: u64 = 20_000_000;

/// Duration of one 20 ms Opus packet in Matroska millisecond ticks.
const FRAME_DURATION_MS: u64 = 20;

/// Nanoseconds of pre-roll recommended for Opus seeking in Matroska/WebM (80 ms).
const SEEK_PRE_ROLL_NS: u64 = 80_000_000;

/// Nanoseconds per second.
const NANOS_PER_SEC: u64 = 1_000_000_000;

/// Encode interleaved mono or stereo `f32` PCM samples as an Opus audio WebM file.
///
/// Writes `A_OPUS` packets with an RFC 7845 `OpusHead` `CodecPrivate`, sets
/// `CodecDelay` and `SeekPreRoll`, and marks trailing padding on the final block
/// with `DiscardPadding` so decoders trim both priming and trailing pad.
pub fn encode_webm_opus(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<Vec<u8>> {
    encode_matroska_opus(samples, sample_rate, channels, options, DocType::WebM)
}

/// Encode interleaved mono or stereo `f32` PCM samples as an Opus audio Matroska (`.mkv`) file.
///
/// Writes `A_OPUS` packets with an RFC 7845 `OpusHead` `CodecPrivate`, sets
/// `CodecDelay` and `SeekPreRoll`, and marks trailing padding on the final block
/// with `DiscardPadding` so decoders trim both priming and trailing pad.
pub fn encode_mkv_opus(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<Vec<u8>> {
    encode_matroska_opus(samples, sample_rate, channels, options, DocType::Matroska)
}

/// Encode interleaved mono or stereo `f32` PCM samples as an Opus audio MP4 file.
///
/// Writes an `Opus` sample entry carrying an 11-byte big-endian `dOps` box
/// (channel mapping family 0), uses a 48 kHz movie and track timescale, and
/// emits an edit list that skips encoder priming and trims trailing padding.
pub fn encode_mp4_opus(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<Vec<u8>> {
    let stream = encode_opus_packets(samples, sample_rate, channels, options)?;

    let mux_options = mp4::MuxOptions {
        movie_timescale: OPUS_CLOCK_RATE_HZ,
        ..mp4::MuxOptions::default()
    };
    let mut muxer = mp4::Muxer::new(Cursor::new(Vec::new()), mux_options).map_err(map_containr)?;

    let dops = build_opus_dops(
        stream.channels,
        stream.pre_skip_48k,
        stream.input_sample_rate,
    );
    let mut spec = mp4::TrackSpec::new(
        TrackKind::Audio,
        OPUS_CLOCK_RATE_HZ,
        mp4::SampleEntrySpec::Audio {
            codec: mp4::AudioCodec::Opus,
            config: dops.to_vec(),
            channels: u16::from(stream.channels),
            sample_rate: OPUS_CLOCK_RATE_HZ,
        },
    );
    spec.edit_list = EditList {
        movie_timescale: OPUS_CLOCK_RATE_HZ,
        entries: vec![EditEntry {
            segment_duration: stream.total_input_48k,
            media_time: i64::from(stream.pre_skip_48k),
            media_rate: EditEntry::NORMAL_RATE,
        }],
    };
    let track = muxer.add_track(spec).map_err(map_containr)?;

    let total_packets = stream.packets().len();
    let total_encoded_48k = total_packets as u64 * FRAME_SAMPLES_48K as u64;
    let keep_48k = u64::from(stream.pre_skip_48k) + stream.total_input_48k;
    let trailing_pad_48k = total_encoded_48k.saturating_sub(keep_48k);
    let frame_ticks = FRAME_SAMPLES_48K as u64;
    let last_idx = total_packets.saturating_sub(1);

    for (idx, packet) in stream.packets().enumerate() {
        let ts = (idx as i64) * (FRAME_SAMPLES_48K as i64);
        let duration = if idx == last_idx && trailing_pad_48k > 0 {
            frame_ticks.saturating_sub(trailing_pad_48k)
        } else {
            frame_ticks
        };
        muxer
            .write_packet(
                track,
                &mp4::PacketIn {
                    data: packet,
                    pts: ts,
                    dts: ts,
                    duration: Some(duration),
                    sync: true,
                },
            )
            .map_err(map_containr)?;
    }

    let cursor = muxer.finish().map_err(map_containr)?;
    Ok(cursor.into_inner())
}

fn encode_matroska_opus(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
    doc_type: DocType,
) -> Result<Vec<u8>> {
    let stream = encode_opus_packets(samples, sample_rate, channels, options)?;

    let mkv_options = MkvOptions {
        doc_type,
        ..MkvOptions::default()
    };
    let mut muxer = mkv::Muxer::new(Cursor::new(Vec::new()), mkv_options).map_err(map_containr)?;

    let mut spec = mkv::TrackSpec::new(TrackKind::Audio, "A_OPUS", Timebase { num: 1, den: 1_000 });
    spec.matroska.codec_private = Some(
        build_opus_head(
            stream.channels,
            stream.pre_skip_48k,
            stream.input_sample_rate,
        )
        .to_vec(),
    );
    spec.matroska.default_duration = Some(FRAME_DURATION_NS);
    spec.matroska.codec_delay =
        u64::from(stream.pre_skip_48k) * NANOS_PER_SEC / u64::from(OPUS_CLOCK_RATE_HZ);
    spec.matroska.seek_pre_roll = SEEK_PRE_ROLL_NS;
    spec.matroska.audio = Some(MatroskaAudio {
        sampling_frequency: f64::from(OPUS_CLOCK_RATE_HZ),
        output_sampling_frequency: None,
        channels: u64::from(stream.channels),
        bit_depth: None,
        extra: Vec::new(),
    });
    let track = muxer.add_track(spec).map_err(map_containr)?;

    let total_packets = stream.packets().len();
    let total_encoded_48k = total_packets as u64 * FRAME_SAMPLES_48K as u64;
    let keep_48k = u64::from(stream.pre_skip_48k) + stream.total_input_48k;
    let trailing_pad_48k = total_encoded_48k.saturating_sub(keep_48k);
    let final_discard_ns =
        i64::try_from(trailing_pad_48k * NANOS_PER_SEC / u64::from(OPUS_CLOCK_RATE_HZ))
            .unwrap_or(i64::MAX);

    let last_idx = total_packets.saturating_sub(1);
    for (idx, packet) in stream.packets().enumerate() {
        let discard_padding = (idx == last_idx && final_discard_ns > 0).then_some(final_discard_ns);
        muxer
            .write_packet(
                track,
                &mkv::PacketIn {
                    data: packet,
                    pts: (idx as i64) * (FRAME_DURATION_MS as i64),
                    duration: Some(FRAME_DURATION_MS),
                    sync: true,
                    discardable: false,
                    discard_padding,
                },
            )
            .map_err(map_containr)?;
    }

    let cursor = muxer.finish().map_err(map_containr)?;
    Ok(cursor.into_inner())
}

/// Build an 11-byte big-endian MP4 `dOps` box body for channel mapping family 0.
fn build_opus_dops(channels: u8, pre_skip_48k: u16, input_sample_rate: u32) -> [u8; 11] {
    let pre_skip = pre_skip_48k.to_be_bytes();
    let input_rate = input_sample_rate.to_be_bytes();
    [
        0,
        channels,
        pre_skip[0],
        pre_skip[1],
        input_rate[0],
        input_rate[1],
        input_rate[2],
        input_rate[3],
        0,
        0,
        0,
    ]
}

fn map_containr(err: containr::Error) -> Error {
    match err {
        containr::Error::Io { source, .. } => Error::Io(source),
        other => Error::DataError {
            reason: format!("container mux error: {other}"),
        },
    }
}
