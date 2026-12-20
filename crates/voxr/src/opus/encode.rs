//! High-level Ogg/Opus (`.opus`) file encoder.

use voxr_codec::PacketEncoder;
use voxr_codec::opus::{OpusApplication, OpusConfig, OpusEncoder};

use super::ogg::{FLAG_BOS, OggWriter, build_opus_head, build_opus_tags};
use crate::error::{Error, Result};
use crate::resample::resample;

/// Internal Opus timing clock rate in Hz (RFC 7845 §4).
pub(super) const OPUS_CLOCK_RATE_HZ: u32 = 48_000;

/// Number of 48 kHz samples in one 20 ms Opus frame.
pub(super) const FRAME_SAMPLES_48K: usize = 960;

/// Maximum encoded bytes in one Opus packet.
const MAX_PACKET_BYTES: usize = 1276;

/// Flush buffered audio packets to a new Ogg page after this many packets (1 s at 20 ms/packet).
const PACKETS_PER_PAGE: usize = 50;

/// Logical bitstream serial number for emitted Ogg/Opus streams.
const DEFAULT_STREAM_SERIAL: u32 = 0x564F_5852;

/// Vendor string written into the RFC 7845 `OpusTags` header.
const OPUS_VENDOR: &str = "voxr";

/// Encoding options for [`encode_opus_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusFileOptions {
    /// Target bitrate in bits per second (`500..=512_000`).
    pub bitrate_bps: i32,
    /// Opus encoder application tuning mode.
    pub application: OpusApplication,
    /// Computational complexity (`0..=10`).
    pub complexity: u8,
}

impl Default for OpusFileOptions {
    fn default() -> Self {
        Self {
            bitrate_bps: 64_000,
            application: OpusApplication::Audio,
            complexity: 5,
        }
    }
}

/// Encode mono `f32` PCM samples as an Ogg/Opus (`.opus`) file using default options.
///
/// Sample rates in `{8000, 12000, 16000, 24000, 48000}` encode directly; any
/// other non-zero rate is resampled to `48_000` Hz before encoding. The original
/// `sample_rate` is recorded in `OpusHead`.
pub fn encode_opus(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    encode_opus_with_options(samples, sample_rate, 1, OpusFileOptions::default())
}

/// Encode interleaved mono or stereo `f32` PCM samples as an Ogg/Opus (`.opus`) file
/// using default options.
///
/// Sample rates in `{8000, 12000, 16000, 24000, 48000}` encode directly; any
/// other non-zero rate is resampled per channel to `48_000` Hz before encoding.
pub fn encode_opus_multichannel(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
) -> Result<Vec<u8>> {
    encode_opus_with_options(samples, sample_rate, channels, OpusFileOptions::default())
}

/// Encoded Opus packet stream with 48 kHz framing and trim metadata.
pub(super) struct EncodedOpusStream {
    /// Concatenated encoded 20 ms Opus packets covering input PCM plus lookahead flush frames.
    data: Vec<u8>,
    /// Exclusive end offset of each packet within `data`.
    ends: Vec<usize>,
    /// Encoder algorithmic delay in 48 kHz samples.
    pub(super) pre_skip_48k: u16,
    /// Total input duration in 48 kHz samples per channel after any resampling.
    pub(super) total_input_48k: u64,
    /// Original caller sample rate in Hz.
    pub(super) input_sample_rate: u32,
    /// Channel count (`1` or `2`).
    pub(super) channels: u8,
}

impl EncodedOpusStream {
    /// Iterate over each encoded packet slice in order.
    pub(super) fn packets(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        let mut start = 0usize;
        self.ends.iter().map(move |&end| {
            let packet = &self.data[start..end];
            start = end;
            packet
        })
    }
}

/// Check inputs, resample when needed, and encode 20 ms Opus packets plus lookahead flush frames.
pub(super) fn encode_opus_packets(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<EncodedOpusStream> {
    validate_inputs(samples, sample_rate, channels, options)?;

    let ch = channels as usize;
    let (enc_rate, enc_pcm) = prepare_pcm(samples, sample_rate, ch)?;
    let total_input_frames = enc_pcm.len() / ch;
    let total_input_48k = total_input_frames as u64 * (OPUS_CLOCK_RATE_HZ / enc_rate) as u64;

    let config = OpusConfig {
        sample_rate_hz: enc_rate,
        channels: channels as u8,
        application: options.application,
        bitrate_bps: options.bitrate_bps as u32,
        complexity: options.complexity,
        ..OpusConfig::default()
    };
    let mut encoder = OpusEncoder::new(config)?;
    let delay_samples = encoder.info().algorithmic_delay_samples as u64;
    let pre_skip_48k = (delay_samples * OPUS_CLOCK_RATE_HZ as u64 / enc_rate as u64) as u16;

    let frame_samples = (enc_rate / 50) as usize; // 20 ms
    let frame_len = frame_samples * ch;
    let total_packets = (total_input_frames + delay_samples as usize).div_ceil(frame_samples);

    let mut frame_buf = vec![0.0f32; frame_len];
    let mut packet_buf = [0u8; MAX_PACKET_BYTES];
    let mut data = Vec::new();
    let mut ends = Vec::with_capacity(total_packets);

    for packet_idx in 0..total_packets {
        let start = packet_idx * frame_len;
        if start < enc_pcm.len() {
            let end = (start + frame_len).min(enc_pcm.len());
            let copy_len = end - start;
            frame_buf[..copy_len].copy_from_slice(&enc_pcm[start..end]);
            if copy_len < frame_len {
                frame_buf[copy_len..].fill(0.0);
            }
        } else {
            frame_buf.fill(0.0);
        }

        let encoded = encoder.encode_f32(&frame_buf, &mut packet_buf)?;
        data.extend_from_slice(&packet_buf[..encoded.bytes_written]);
        ends.push(data.len());
    }

    Ok(EncodedOpusStream {
        data,
        ends,
        pre_skip_48k,
        total_input_48k,
        input_sample_rate: sample_rate,
        channels: channels as u8,
    })
}

/// Encode interleaved mono or stereo `f32` PCM samples as an Ogg/Opus (`.opus`) file.
///
/// Emits RFC 7845 `OpusHead` and `OpusTags` headers, feeds 20 ms frames plus
/// zero-padded flush frames to clear the encoder lookahead, and sets the final
/// EOS granule position to `pre_skip_48k + total_input_samples_at_48k` so
/// compliant decoders trim both priming and trailing padding.
///
/// Returns [`Error::InvalidArgument`] when `sample_rate` is 0, `channels` is not
/// `1` or `2`, `samples` is empty or not divisible by `channels`, or `options`
/// contains an out-of-range bitrate or complexity.
pub fn encode_opus_with_options(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<Vec<u8>> {
    let stream = encode_opus_packets(samples, sample_rate, channels, options)?;

    let mut writer = OggWriter::new(DEFAULT_STREAM_SERIAL);
    let head = build_opus_head(
        stream.channels,
        stream.pre_skip_48k,
        stream.input_sample_rate,
    );
    writer.write_standalone_packet(&head, FLAG_BOS, 0);
    let tags = build_opus_tags(OPUS_VENDOR);
    writer.write_standalone_packet(&tags, 0, 0);

    let mut granule_48k = 0u64;
    let mut packets_on_page = 0usize;
    let total_packets = stream.packets().len();

    for (packet_idx, packet) in stream.packets().enumerate() {
        granule_48k += FRAME_SAMPLES_48K as u64;
        writer.push_packet(packet, granule_48k);
        packets_on_page += 1;

        if packets_on_page >= PACKETS_PER_PAGE && packet_idx + 1 < total_packets {
            writer.flush_page(0, false);
            packets_on_page = 0;
        }
    }

    let final_granule = u64::from(stream.pre_skip_48k) + stream.total_input_48k;
    Ok(writer.finish(final_granule))
}

fn validate_inputs(
    samples: &[f32],
    sample_rate: u32,
    channels: u16,
    options: OpusFileOptions,
) -> Result<()> {
    if sample_rate == 0 {
        return Err(Error::InvalidArgument {
            arg: "sample_rate",
            reason: "sample rate must be non-zero".to_string(),
        });
    }
    if !matches!(channels, 1 | 2) {
        return Err(Error::InvalidArgument {
            arg: "channels",
            reason: format!("channel count {channels} is not supported; expected 1 or 2"),
        });
    }
    if samples.is_empty() {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: "sample buffer is empty".to_string(),
        });
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: format!(
                "sample count {} is not divisible by channel count {channels}",
                samples.len()
            ),
        });
    }
    if !samples.iter().all(|s| s.is_finite()) {
        return Err(Error::InvalidArgument {
            arg: "samples",
            reason: "samples contain non-finite values".to_string(),
        });
    }
    if !(500..=512_000).contains(&options.bitrate_bps) {
        return Err(Error::InvalidArgument {
            arg: "options.bitrate_bps",
            reason: format!(
                "bitrate {} is outside 500..=512000 bps",
                options.bitrate_bps
            ),
        });
    }
    if options.complexity > 10 {
        return Err(Error::InvalidArgument {
            arg: "options.complexity",
            reason: format!("complexity {} is outside 0..=10", options.complexity),
        });
    }
    Ok(())
}

/// Return `(encoding_sample_rate, interleaved_pcm)` using a native Opus rate directly
/// or resampling per channel to 48 kHz otherwise.
fn prepare_pcm(samples: &[f32], sample_rate: u32, channels: usize) -> Result<(u32, Vec<f32>)> {
    if matches!(sample_rate, 8_000 | 12_000 | 16_000 | 24_000 | 48_000) {
        return Ok((sample_rate, samples.to_vec()));
    }
    if channels == 1 {
        let resampled = resample(samples, sample_rate, OPUS_CLOCK_RATE_HZ)?;
        return Ok((OPUS_CLOCK_RATE_HZ, resampled));
    }
    let frames = samples.len() / channels;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    let (pairs, _) = samples.as_chunks::<2>();
    for &[l, r] in pairs {
        left.push(l);
        right.push(r);
    }
    let left_48k = resample(&left, sample_rate, OPUS_CLOCK_RATE_HZ)?;
    let right_48k = resample(&right, sample_rate, OPUS_CLOCK_RATE_HZ)?;
    let out_frames = left_48k.len().min(right_48k.len());
    let mut interleaved = Vec::with_capacity(out_frames * 2);
    for i in 0..out_frames {
        interleaved.push(left_48k[i]);
        interleaved.push(right_48k[i]);
    }
    Ok((OPUS_CLOCK_RATE_HZ, interleaved))
}
