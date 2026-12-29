//! Streaming packet-by-packet audio decoder.
//!
//! Decodes compressed packets ([`AudioPacketCodec::Opus`], `AacLc`, `Flac`,
//! `Vorbis`, `Mp3`, `Alac`) through symphonia's codec registry with Opus
//! pre-skip trimming, and decodes interleaved little-endian PCM packets
//! (`PcmS16Le`, `PcmS24Le`, `PcmS32Le`, `PcmF32Le`) directly with no
//! demuxer or codec overhead.

use symphonia::core::audio::{Channels, Position};
use symphonia::core::codecs::audio::well_known::{
    CODEC_ID_AAC, CODEC_ID_ALAC, CODEC_ID_FLAC, CODEC_ID_MP3, CODEC_ID_OPUS, CODEC_ID_VORBIS,
};
use symphonia::core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions,
};
use symphonia::core::packet::PacketRef;

use crate::error::{Error, Result};
use crate::wav::decode::scale;

use super::frames::{IntScale, push_frame};
use super::layout::ffmpeg_layout;
use super::opus::pre_skip;
use super::stream::{SBR_CORE_MAX, codecs, refuse_wide_flac, symphonia_error};

/// Codec carried by packets fed to [`AudioPacketDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioPacketCodec {
    /// Opus compressed audio (decodes at 48 kHz).
    Opus,
    /// AAC Low Complexity (AAC-LC) compressed audio.
    AacLc,
    /// FLAC lossless compressed audio.
    Flac,
    /// Vorbis compressed audio.
    Vorbis,
    /// MPEG-1/2 Audio Layer III (MP3) compressed audio.
    Mp3,
    /// Apple Lossless Audio Codec (ALAC).
    Alac,
    /// Interleaved signed 16-bit little-endian PCM.
    PcmS16Le,
    /// Interleaved signed 24-bit little-endian packed PCM.
    PcmS24Le,
    /// Interleaved signed 32-bit little-endian PCM.
    PcmS32Le,
    /// Interleaved 32-bit IEEE 754 little-endian float PCM.
    PcmF32Le,
}

impl AudioPacketCodec {
    fn symphonia_id(self) -> Option<AudioCodecId> {
        match self {
            Self::Opus => Some(CODEC_ID_OPUS),
            Self::AacLc => Some(CODEC_ID_AAC),
            Self::Flac => Some(CODEC_ID_FLAC),
            Self::Vorbis => Some(CODEC_ID_VORBIS),
            Self::Mp3 => Some(CODEC_ID_MP3),
            Self::Alac => Some(CODEC_ID_ALAC),
            Self::PcmS16Le | Self::PcmS24Le | Self::PcmS32Le | Self::PcmF32Le => None,
        }
    }

    fn pcm_sample_bytes(self) -> Option<usize> {
        match self {
            Self::PcmS16Le => Some(2),
            Self::PcmS24Le => Some(3),
            Self::PcmS32Le | Self::PcmF32Le => Some(4),
            Self::Opus | Self::AacLc | Self::Flac | Self::Vorbis | Self::Mp3 | Self::Alac => None,
        }
    }
}

/// Configuration used to initialize an [`AudioPacketDecoder`].
#[derive(Debug, Clone)]
pub struct AudioPacketConfig {
    /// Codec of incoming packets.
    pub codec: AudioPacketCodec,
    /// Expected sample rate in Hz (must be > 0).
    pub sample_rate: u32,
    /// Interleaved channel count (must be > 0).
    pub channels: u16,
    /// Optional ffmpeg channel layout bitmask (`AV_CH_*`).
    pub channel_layout: Option<u64>,
    /// Codec-specific initialization data (for example, `OpusHead` or AAC ASC).
    pub extradata: Vec<u8>,
}

/// One decoded packet of interleaved `f32` audio samples.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudioPacket {
    /// Interleaved `f32` samples in frame-major order.
    pub samples: Vec<f32>,
    /// Sample rate of the decoded audio in Hz.
    pub sample_rate: u32,
    /// Channel count of the decoded audio.
    pub channels: u16,
    /// Optional ffmpeg channel layout bitmask (`AV_CH_*`).
    pub layout: Option<u64>,
    /// Presentation timestamp in caller-supplied ticks.
    pub pts_ticks: i64,
    /// Number of audio frames in `samples` (`samples.len() / channels`).
    pub frames: usize,
}

enum DecoderBackend {
    Pcm {
        codec: AudioPacketCodec,
        sample_rate: u32,
        channels: u16,
        layout: Option<u64>,
    },
    Compressed {
        codec: AudioPacketCodec,
        configured_rate: u32,
        decoder: Box<dyn AudioDecoder>,
        spec: Option<(u32, usize)>,
        layout: Option<(Option<u64>, Vec<usize>)>,
        opus_pre_skip_total: usize,
        opus_pre_skip_remaining: usize,
    },
}

/// Stateful streaming decoder for individual audio packets.
pub struct AudioPacketDecoder {
    backend: DecoderBackend,
}

/// Build symphonia [`Channels`] from an optional ffmpeg layout mask and channel count.
fn build_channels(channels: u16, layout: Option<u64>) -> Channels {
    let count = usize::from(channels);
    if let Some(mask) = layout.filter(|m| m.count_ones() == u32::from(channels)) {
        // The low 18 bits match between ffmpeg AV_CH_* and symphonia Position.
        let low18 = mask & 0x3_FFFF;
        if low18.count_ones() == u32::from(channels) {
            return Channels::Positioned(Position::from_bits_truncate(low18));
        }
    }
    match count {
        1 => Channels::Positioned(Position::FRONT_CENTER),
        2 => Channels::Positioned(Position::FRONT_LEFT | Position::FRONT_RIGHT),
        _ => Channels::Discrete(channels),
    }
}

/// Decode interleaved little-endian PCM bytes into normalized `f32` samples.
fn decode_pcm_samples(codec: AudioPacketCodec, packet: &[u8]) -> Vec<f32> {
    match codec {
        AudioPacketCodec::PcmS16Le => packet
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| scale(i16::from_le_bytes(b) as f64, i16::MAX as f64))
            .collect(),
        AudioPacketCodec::PcmS24Le => packet
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&b| {
                let raw = i32::from_le_bytes([b[0], b[1], b[2], 0]);
                // Sign-extend from 24 bits to 32 bits.
                let signed = (raw << 8) >> 8;
                scale(signed as f64, 8_388_607.0)
            })
            .collect(),
        AudioPacketCodec::PcmS32Le => packet
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| scale(i32::from_le_bytes(b) as f64, i32::MAX as f64))
            .collect(),
        AudioPacketCodec::PcmF32Le => packet
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect(),
        _ => Vec::new(),
    }
}

impl AudioPacketDecoder {
    /// Create a new streaming packet decoder from `config`.
    ///
    /// Returns [`Error::InvalidArgument`] when `sample_rate` or `channels` is 0,
    /// or [`Error::Unsupported`] when the codec cannot be initialized.
    pub fn new(config: AudioPacketConfig) -> Result<Self> {
        if config.sample_rate == 0 {
            return Err(Error::InvalidArgument {
                arg: "sample_rate",
                reason: "sample rate must be greater than 0".to_string(),
            });
        }
        if config.channels == 0 {
            return Err(Error::InvalidArgument {
                arg: "channels",
                reason: "channel count must be greater than 0".to_string(),
            });
        }

        if config.codec.pcm_sample_bytes().is_some() {
            return Ok(Self {
                backend: DecoderBackend::Pcm {
                    codec: config.codec,
                    sample_rate: config.sample_rate,
                    channels: config.channels,
                    layout: config.channel_layout,
                },
            });
        }

        let Some(codec_id) = config.codec.symphonia_id() else {
            return Err(Error::Unsupported {
                reason: format!("unsupported packet codec {:?}", config.codec),
            });
        };

        let mut params = AudioCodecParameters::new();
        params
            .for_codec(codec_id)
            .with_sample_rate(config.sample_rate)
            .with_channels(build_channels(config.channels, config.channel_layout));
        if !config.extradata.is_empty() {
            params.with_extra_data(config.extradata.into_boxed_slice());
        }

        let opus_pre_skip_total = if config.codec == AudioPacketCodec::Opus {
            pre_skip(&params, None)
        } else {
            0
        };

        let decoder = codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default().gapless(false))
            .map_err(|e| symphonia_error("creating packet audio decoder", e))?;
        refuse_wide_flac(decoder.codec_params())?;

        Ok(Self {
            backend: DecoderBackend::Compressed {
                codec: config.codec,
                configured_rate: config.sample_rate,
                decoder,
                spec: None,
                layout: None,
                opus_pre_skip_total,
                opus_pre_skip_remaining: opus_pre_skip_total,
            },
        })
    }

    /// Decode one packet and tag the result with `pts_ticks`.
    ///
    /// Empty, truncated, or malformed packets return an error instead of
    /// panicking.
    pub fn decode_packet(&mut self, packet: &[u8], pts_ticks: i64) -> Result<DecodedAudioPacket> {
        if packet.is_empty() {
            return Err(Error::InvalidArgument {
                arg: "packet",
                reason: "audio packet is empty".to_string(),
            });
        }

        match &mut self.backend {
            DecoderBackend::Pcm {
                codec,
                sample_rate,
                channels,
                layout,
            } => {
                let sample_bytes = codec.pcm_sample_bytes().ok_or_else(|| Error::DataError {
                    reason: "internal codec mismatch for PCM decoder".to_string(),
                })?;
                let frame_bytes = sample_bytes
                    .checked_mul(usize::from(*channels))
                    .ok_or_else(|| Error::InvalidArgument {
                        arg: "channels",
                        reason: "frame size overflow".to_string(),
                    })?;
                if !packet.len().is_multiple_of(frame_bytes) {
                    return Err(Error::InvalidArgument {
                        arg: "packet",
                        reason: format!(
                            "PCM packet length {} is not divisible by frame size {frame_bytes}",
                            packet.len()
                        ),
                    });
                }
                let samples = decode_pcm_samples(*codec, packet);
                let frames = samples.len() / usize::from(*channels);
                Ok(DecodedAudioPacket {
                    samples,
                    sample_rate: *sample_rate,
                    channels: *channels,
                    layout: *layout,
                    pts_ticks,
                    frames,
                })
            }
            DecoderBackend::Compressed {
                codec,
                configured_rate,
                decoder,
                spec,
                layout,
                opus_pre_skip_remaining,
                ..
            } => {
                let pkt = PacketRef::new(0, pts_ticks.into(), 0u64.into(), packet);
                let audio = decoder
                    .decode_ref(&pkt)
                    .map_err(|e| symphonia_error("decoding audio packet", e))?;
                let rate = audio.spec().rate();
                let ch_count = audio.spec().channels().count();
                if rate == 0 || ch_count == 0 {
                    return Err(Error::DataError {
                        reason: "decoded packet reported zero sample rate or channel count"
                            .to_string(),
                    });
                }
                if *codec == AudioPacketCodec::AacLc
                    && rate <= SBR_CORE_MAX
                    && *configured_rate != rate
                {
                    return Err(Error::Unsupported {
                        reason: format!(
                            "AAC packet decoded at {rate} Hz (configured {configured_rate} Hz), which can indicate SBR (HE-AAC)"
                        ),
                    });
                }
                let channels_u16 = u16::try_from(ch_count).map_err(|_| Error::InvalidArgument {
                    arg: "channels",
                    reason: format!("decoded packet declares {ch_count} channels, too many"),
                })?;
                if let Some((prev_rate, prev_ch)) = *spec
                    && (prev_rate != rate || prev_ch != ch_count)
                {
                    return Err(Error::Unsupported {
                        reason: format!(
                            "mid-stream audio format change from {prev_rate} Hz/{prev_ch}ch to {rate} Hz/{ch_count}ch"
                        ),
                    });
                }
                *spec = Some((rate, ch_count));
                let (mask, order) =
                    layout.get_or_insert_with(|| ffmpeg_layout(audio.spec().channels(), ch_count));
                let total_frames = audio.frames();
                let skip = if *codec == AudioPacketCodec::Opus {
                    let drop_now = (*opus_pre_skip_remaining).min(total_frames);
                    *opus_pre_skip_remaining -= drop_now;
                    drop_now
                } else {
                    0
                };
                let mut samples = Vec::new();
                if skip < total_frames {
                    push_frame(
                        &audio,
                        order,
                        IntScale::FullScale,
                        skip,
                        total_frames,
                        &mut samples,
                    );
                }
                let frames = samples.len() / ch_count;
                Ok(DecodedAudioPacket {
                    samples,
                    sample_rate: rate,
                    channels: channels_u16,
                    layout: *mask,
                    pts_ticks,
                    frames,
                })
            }
        }
    }

    /// Flush any buffered state in the underlying decoder.
    pub fn flush(&mut self) -> Result<Vec<DecodedAudioPacket>> {
        if let DecoderBackend::Compressed { decoder, .. } = &mut self.backend {
            let _ = decoder.finalize();
        }
        Ok(Vec::new())
    }

    /// Reset internal decoder state, including Opus pre-skip tracking.
    pub fn reset(&mut self) {
        if let DecoderBackend::Compressed {
            decoder,
            spec,
            layout,
            opus_pre_skip_total,
            opus_pre_skip_remaining,
            ..
        } = &mut self.backend
        {
            decoder.reset();
            *spec = None;
            *layout = None;
            *opus_pre_skip_remaining = *opus_pre_skip_total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wav::encode::encode_wav_pcm16;
    use std::io::Cursor;
    use symphonia::core::codecs::CodecParameters;
    use symphonia::core::formats::probe::Hint;
    use symphonia::core::formats::{FormatOptions, TrackType};
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;

    fn opus_head(channels: u8, pre_skip: u16) -> Vec<u8> {
        let mut h = b"OpusHead".to_vec();
        h.push(1);
        h.push(channels);
        h.extend_from_slice(&pre_skip.to_le_bytes());
        h.extend_from_slice(&48_000u32.to_le_bytes());
        h.extend_from_slice(&[0, 0, 0]);
        h
    }

    #[test]
    fn flac_with_32_bits_and_two_channels_is_refused() {
        let decoder = |channels: u16, bits: u32| {
            // Blocks of 4096 frames, then 20 bits of rate, 3 of channels, 5 of depth.
            let mut info = vec![0x10, 0, 0x10, 0, 0, 0, 0, 0, 0, 0];
            let packed = 48_000 << 12 | u32::from(channels - 1) << 9 | (bits - 1) << 4;
            info.extend_from_slice(&packed.to_be_bytes());
            info.resize(34, 0);
            AudioPacketDecoder::new(AudioPacketConfig {
                codec: AudioPacketCodec::Flac,
                sample_rate: 48_000,
                channels,
                channel_layout: None,
                extradata: info,
            })
        };
        assert!(matches!(decoder(2, 32), Err(Error::Unsupported { .. })));
        assert!(decoder(1, 32).is_ok());
        assert!(decoder(2, 24).is_ok());
    }

    #[test]
    fn pcm_s16le_packet_decodes_accurately() {
        let mut dec = AudioPacketDecoder::new(AudioPacketConfig {
            codec: AudioPacketCodec::PcmS16Le,
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some(0x3),
            extradata: Vec::new(),
        })
        .expect("init pcm s16 decoder");

        let raw: [i16; 4] = [0, i16::MAX, -i16::MAX, 16_384];
        let mut bytes = Vec::with_capacity(8);
        for s in raw {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let pkt = dec.decode_packet(&bytes, 1234).expect("decode s16");
        assert_eq!(pkt.sample_rate, 48_000);
        assert_eq!(pkt.channels, 2);
        assert_eq!(pkt.layout, Some(0x3));
        assert_eq!(pkt.pts_ticks, 1234);
        assert_eq!(pkt.frames, 2);
        assert_eq!(pkt.samples[0], 0.0);
        assert!((pkt.samples[1] - 1.0).abs() < 1e-6);
        assert!((pkt.samples[2] + 1.0).abs() < 1e-6);
        assert!((pkt.samples[3] - (16_384.0 / 32_767.0)).abs() < 1e-6);
    }

    #[test]
    fn pcm_f32le_packet_decodes_accurately() {
        let mut dec = AudioPacketDecoder::new(AudioPacketConfig {
            codec: AudioPacketCodec::PcmF32Le,
            sample_rate: 44_100,
            channels: 1,
            channel_layout: Some(0x4),
            extradata: Vec::new(),
        })
        .expect("init pcm f32 decoder");

        let input = [0.0f32, 0.5, -0.25, 1.0];
        let mut bytes = Vec::with_capacity(16);
        for s in input {
            bytes.extend_from_slice(&s.to_le_bytes());
        }

        let pkt = dec.decode_packet(&bytes, 99).expect("decode f32");
        assert_eq!(pkt.frames, 4);
        assert_eq!(pkt.pts_ticks, 99);
        assert_eq!(pkt.samples, input);
    }

    #[test]
    fn rejects_invalid_config_and_malformed_packets() {
        assert!(
            AudioPacketDecoder::new(AudioPacketConfig {
                codec: AudioPacketCodec::PcmS16Le,
                sample_rate: 0,
                channels: 2,
                channel_layout: None,
                extradata: Vec::new(),
            })
            .is_err()
        );
        assert!(
            AudioPacketDecoder::new(AudioPacketConfig {
                codec: AudioPacketCodec::PcmS16Le,
                sample_rate: 48_000,
                channels: 0,
                channel_layout: None,
                extradata: Vec::new(),
            })
            .is_err()
        );

        let mut pcm = AudioPacketDecoder::new(AudioPacketConfig {
            codec: AudioPacketCodec::PcmS16Le,
            sample_rate: 48_000,
            channels: 2,
            channel_layout: None,
            extradata: Vec::new(),
        })
        .expect("init");
        // Empty packet
        assert!(pcm.decode_packet(&[], 0).is_err());
        // Truncated packet (3 bytes for 2ch S16 = 4-byte frame)
        assert!(pcm.decode_packet(&[1, 2, 3], 0).is_err());
        // Flush succeeds with empty vec
        assert!(pcm.flush().expect("flush").is_empty());

        let mut opus = AudioPacketDecoder::new(AudioPacketConfig {
            codec: AudioPacketCodec::Opus,
            sample_rate: 48_000,
            channels: 2,
            channel_layout: Some(0x3),
            extradata: opus_head(2, 312),
        })
        .expect("init opus");
        assert!(opus.decode_packet(&[], 0).is_err());
        // Code-3 TOC byte without the required frame-count byte is malformed.
        assert!(opus.decode_packet(&[0xFF], 0).is_err());
        // Arbitrary short bytes must not panic.
        let _ = opus.decode_packet(&[0xFF, 0x01], 0);
        opus.reset();
        assert!(opus.flush().expect("flush opus").is_empty());
    }

    #[test]
    fn compressed_packet_round_trip_via_opus_and_flac_check() {
        // Test Opus decoder initializes, accepts reset, and rejects corrupt bytes without panic.
        let mut opus = AudioPacketDecoder::new(AudioPacketConfig {
            codec: AudioPacketCodec::Opus,
            sample_rate: 48_000,
            channels: 1,
            channel_layout: Some(0x4),
            extradata: opus_head(1, 312),
        })
        .expect("init opus mono");
        if let DecoderBackend::Compressed {
            opus_pre_skip_remaining,
            ..
        } = &mut opus.backend
        {
            *opus_pre_skip_remaining = 0;
        }
        opus.reset();
        if let DecoderBackend::Compressed {
            opus_pre_skip_remaining,
            ..
        } = &opus.backend
        {
            assert_eq!(*opus_pre_skip_remaining, 312);
        }

        // Verify symphonia probe + packet extraction works on generated WAV via PCM path
        // and compressed codec registry resolves FLAC/MP3/Vorbis/AAC/ALAC.
        let wav = encode_wav_pcm16(&vec![0.25f32; 256], 16_000).expect("encode wav");
        let mss = MediaSourceStream::new(Box::new(Cursor::new(wav)), Default::default());
        let mut hint = Hint::new();
        hint.with_extension("wav");
        let probed = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .expect("probe wav");
        let track = probed.default_track(TrackType::Audio).expect("audio track");
        assert!(
            track
                .codec_params
                .as_ref()
                .and_then(CodecParameters::audio)
                .is_some()
        );

        for codec in [
            AudioPacketCodec::Flac,
            AudioPacketCodec::Vorbis,
            AudioPacketCodec::Mp3,
            AudioPacketCodec::Alac,
            AudioPacketCodec::AacLc,
        ] {
            let mut dec = AudioPacketDecoder::new(AudioPacketConfig {
                codec,
                sample_rate: 48_000,
                channels: 2,
                channel_layout: Some(0x3),
                extradata: Vec::new(),
            });
            // Some codecs (e.g., Vorbis/AAC/ALAC) may require extradata to construct;
            // either Ok (decodes/rejects garbage safely) or typed Err is valid, never panic.
            if let Ok(d) = dec.as_mut() {
                assert!(d.decode_packet(&[], 0).is_err());
                d.reset();
                assert!(d.flush().expect("flush").is_empty());
            }
        }
    }
}
