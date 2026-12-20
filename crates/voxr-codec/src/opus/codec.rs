//! Packet-level IETF Opus encoder and decoder implementing [`PacketEncoder`]
//! and [`PacketDecoder`].

#[cfg(feature = "std")]
use std::boxed::Box;
#[cfg(feature = "std")]
use std::vec;

use crate::opus::OpusToc;
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder, f32_to_i16,
};

const RTP_CLOCK_RATE_HZ: u32 = 48_000;
const DEFAULT_PTIME_MS: u16 = 20;
const MAX_SINGLE_FRAME_SAMPLES_48K: usize = 2880; // 60 ms @ 48 kHz
const MAX_PACKET_BYTES: usize = 1276;
const MIN_ENCODE_OUT_BYTES: usize = 2;
#[cfg(not(feature = "std"))]
const MAX_CHANNELS: usize = 2;
#[cfg(not(feature = "std"))]
const MAX_FRAME_SAMPLES_48K: usize = 5760; // 120 ms @ 48 kHz
#[cfg(not(feature = "std"))]
const NO_STD_SCRATCH_LEN: usize = MAX_FRAME_SAMPLES_48K * MAX_CHANNELS;

/// Opus encoder application tuning mode (RFC 6716 §2.1.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum OpusApplication {
    /// Speech and VoIP with automatic SILK/Hybrid selection.
    #[default]
    Voip,
    /// Broadcast and music fidelity.
    Audio,
    /// Minimal algorithmic delay (CELT-only).
    RestrictedLowDelay,
}

impl OpusApplication {
    const fn to_opus_rs(self) -> opus_rs::Application {
        match self {
            Self::Voip => opus_rs::Application::Voip,
            Self::Audio => opus_rs::Application::Audio,
            Self::RestrictedLowDelay => opus_rs::Application::RestrictedLowDelay,
        }
    }
}

/// Hint for the dominant input signal type.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum OpusSignal {
    /// Let the encoder decide from signal analysis or application mode.
    #[default]
    Auto,
    /// Bias toward speech coding.
    Voice,
    /// Bias toward music coding.
    Music,
}

impl OpusSignal {
    const fn to_opus_rs(self) -> opus_rs::Signal {
        match self {
            Self::Auto => opus_rs::Signal::Auto,
            Self::Voice => opus_rs::Signal::Voice,
            Self::Music => opus_rs::Signal::Music,
        }
    }
}

/// Audio bandwidth ceiling or parsed packet bandwidth (RFC 6716 §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpusBandwidth {
    /// Narrowband (4 kHz audio bandwidth).
    Narrowband,
    /// Mediumband (6 kHz audio bandwidth).
    Mediumband,
    /// Wideband (8 kHz audio bandwidth).
    Wideband,
    /// Superwideband (12 kHz audio bandwidth).
    Superwideband,
    /// Fullband (20 kHz audio bandwidth).
    Fullband,
}

impl OpusBandwidth {
    const fn to_opus_rs(self) -> opus_rs::Bandwidth {
        match self {
            Self::Narrowband => opus_rs::Bandwidth::Narrowband,
            Self::Mediumband => opus_rs::Bandwidth::Mediumband,
            Self::Wideband => opus_rs::Bandwidth::Wideband,
            Self::Superwideband => opus_rs::Bandwidth::Superwideband,
            Self::Fullband => opus_rs::Bandwidth::Fullband,
        }
    }
}

/// Configuration for [`OpusEncoder`] and [`OpusDecoder`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusConfig {
    /// PCM sample rate in Hz (`8000`, `12000`, `16000`, `24000`, or `48000`).
    pub sample_rate_hz: u32,
    /// Channel count (`1` for mono, `2` for stereo).
    pub channels: u8,
    /// Application tuning mode.
    pub application: OpusApplication,
    /// Target bitrate in bits per second (`500..=512_000`).
    pub bitrate_bps: u32,
    /// Computational complexity (`0..=10`).
    pub complexity: u8,
    /// Enable constant bitrate mode instead of VBR.
    pub use_cbr: bool,
    /// Enable SILK/Hybrid in-band LBRR forward error correction.
    pub use_inband_fec: bool,
    /// Expected packet-loss percentage (`0..=100`) used for rate/FEC tuning.
    pub packet_loss_perc: u8,
    /// Enable discontinuous transmission (DTX).
    pub dtx: bool,
    /// Input signal type hint.
    pub signal: OpusSignal,
    /// Maximum coded audio bandwidth.
    pub max_bandwidth: OpusBandwidth,
    /// Enable constrained VBR (applies to VBR CELT-only frames).
    pub vbr_constraint: bool,
    /// Maximum decoded packet duration in milliseconds (`20..=120`).
    ///
    /// Sizes the decoder's pre-allocated `f32` scratch buffer under `std`.
    pub max_decode_frame_ms: u16,
    /// SDP `sprop-stereo` metadata hint for stereo stream negotiation.
    pub sprop_stereo: bool,
}

impl Default for OpusConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            channels: 1,
            application: OpusApplication::Voip,
            bitrate_bps: 32_000,
            complexity: 9,
            use_cbr: false,
            use_inband_fec: false,
            packet_loss_perc: 0,
            dtx: false,
            signal: OpusSignal::Auto,
            max_bandwidth: OpusBandwidth::Fullband,
            vbr_constraint: true,
            max_decode_frame_ms: 20,
            sprop_stereo: false,
        }
    }
}

impl OpusConfig {
    fn validate(&self) -> Result<(), Error> {
        if !matches!(
            self.sample_rate_hz,
            8_000 | 12_000 | 16_000 | 24_000 | 48_000
        ) {
            return Err(Error::InvalidConfig {
                arg: "sample_rate_hz",
                reason: "must be 8000, 12000, 16000, 24000, or 48000",
            });
        }
        if !matches!(self.channels, 1 | 2) {
            return Err(Error::InvalidConfig {
                arg: "channels",
                reason: "must be 1 or 2",
            });
        }
        if self.complexity > 10 {
            return Err(Error::InvalidConfig {
                arg: "complexity",
                reason: "must be in 0..=10",
            });
        }
        if self.packet_loss_perc > 100 {
            return Err(Error::InvalidConfig {
                arg: "packet_loss_perc",
                reason: "must be in 0..=100",
            });
        }
        if !(500..=512_000).contains(&self.bitrate_bps) {
            return Err(Error::InvalidConfig {
                arg: "bitrate_bps",
                reason: "must be in 500..=512000",
            });
        }
        if !(20..=120).contains(&self.max_decode_frame_ms) {
            return Err(Error::InvalidConfig {
                arg: "max_decode_frame_ms",
                reason: "must be in 20..=120",
            });
        }
        Ok(())
    }

    #[inline]
    const fn min_frame_samples(&self) -> usize {
        self.sample_rate_hz as usize / 400
    }

    #[inline]
    const fn max_encode_frame_samples(&self) -> usize {
        self.sample_rate_hz as usize * MAX_SINGLE_FRAME_SAMPLES_48K / RTP_CLOCK_RATE_HZ as usize
    }

    #[inline]
    const fn max_decode_frame_samples(&self) -> usize {
        (self.sample_rate_hz as u64 * self.max_decode_frame_ms as u64 / 1000) as usize
    }

    #[inline]
    const fn rtp_delta(&self, samples_per_channel: usize) -> u32 {
        (samples_per_channel as u64 * RTP_CLOCK_RATE_HZ as u64 / self.sample_rate_hz as u64) as u32
    }
}

fn build_inner_encoder(config: &OpusConfig) -> Result<opus_rs::OpusEncoder, Error> {
    let mut inner = opus_rs::OpusEncoder::new(
        config.sample_rate_hz as i32,
        usize::from(config.channels),
        config.application.to_opus_rs(),
    )
    .map_err(|reason| Error::InvalidConfig {
        arg: "opus_encoder",
        reason,
    })?;
    inner.bitrate_bps = config.bitrate_bps as i32;
    inner.complexity = i32::from(config.complexity);
    inner.use_cbr = config.use_cbr;
    inner.use_inband_fec = config.use_inband_fec;
    inner.packet_loss_perc = i32::from(config.packet_loss_perc);
    inner.set_dtx(config.dtx);
    inner.set_signal(config.signal.to_opus_rs());
    inner.set_max_bandwidth(config.max_bandwidth.to_opus_rs());
    inner.set_vbr_constraint(config.vbr_constraint);
    Ok(inner)
}

fn build_inner_decoder(config: &OpusConfig) -> Result<opus_rs::OpusDecoder, Error> {
    opus_rs::OpusDecoder::new(config.sample_rate_hz as i32, usize::from(config.channels)).map_err(
        |reason| Error::InvalidConfig {
            arg: "opus_decoder",
            reason,
        },
    )
}

fn validate_encode_frame(
    config: &OpusConfig,
    pcm_len: usize,
    out_len: usize,
) -> Result<usize, Error> {
    let ch = usize::from(config.channels);
    if !pcm_len.is_multiple_of(ch) {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "multiple of channel count",
            got: pcm_len,
        });
    }
    let samples = pcm_len / ch;
    let f2_5 = config.min_frame_samples();
    let valid = samples == f2_5
        || samples == f2_5 * 2
        || samples == f2_5 * 4
        || samples == f2_5 * 8
        || samples == f2_5 * 16
        || samples == f2_5 * 24;
    if !valid {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "2.5, 5, 10, 20, 40, or 60 ms frame",
            got: samples,
        });
    }
    if out_len < MIN_ENCODE_OUT_BYTES {
        return Err(Error::BufferTooSmall {
            needed: MIN_ENCODE_OUT_BYTES,
            provided: out_len,
        });
    }
    Ok(samples)
}

fn validate_conceal_frame(
    config: &OpusConfig,
    samples_per_channel: usize,
    out_len: usize,
) -> Result<usize, Error> {
    let f2_5 = config.min_frame_samples();
    let max_samples = config.max_decode_frame_samples();
    if samples_per_channel == 0
        || !samples_per_channel.is_multiple_of(f2_5)
        || samples_per_channel > max_samples
    {
        return Err(Error::InvalidFrameSize {
            expected_multiple_or_range: "non-zero 2.5 ms multiple within max_decode_frame_ms",
            got: samples_per_channel,
        });
    }
    let needed = samples_per_channel * usize::from(config.channels);
    if out_len < needed {
        return Err(Error::BufferTooSmall {
            needed,
            provided: out_len,
        });
    }
    Ok(needed)
}

/// Packet-level IETF Opus encoder.
///
/// Encoding calls allocate no heap memory. Calling [`PacketEncoder::reset`]
/// reconstructs the inner `opus-rs` encoder from the stored [`OpusConfig`] and
/// is intended for cold paths only.
pub struct OpusEncoder {
    config: OpusConfig,
    inner: opus_rs::OpusEncoder,
    lookahead_samples: usize,
}

impl OpusEncoder {
    /// Construct a new Opus encoder from `config`.
    pub fn new(config: OpusConfig) -> Result<Self, Error> {
        config.validate()?;
        let inner = build_inner_encoder(&config)?;
        let lookahead_samples = inner.lookahead();
        Ok(Self {
            config,
            inner,
            lookahead_samples,
        })
    }

    /// Return the encoder configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> OpusConfig {
        self.config
    }

    /// Return the range encoder final state from the last coded packet.
    #[inline]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.inner.final_range()
    }

    #[inline]
    fn finish_encode(&self, bytes_written: usize, samples: usize) -> EncodeOutput {
        let is_dtx = bytes_written == 1 && self.inner.in_dtx();
        EncodeOutput {
            bytes_written,
            is_dtx,
            rtp_timestamp_delta: self.config.rtp_delta(samples),
        }
    }
}

impl PacketEncoder for OpusEncoder {
    fn info(&self) -> CodecInfo {
        CodecInfo {
            id: CodecId::Opus,
            audio_sample_rate_hz: self.config.sample_rate_hz,
            rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
            channels: self.config.channels,
            default_ptime_ms: DEFAULT_PTIME_MS,
            min_frame_samples: self.config.min_frame_samples(),
            max_frame_samples: self.config.max_encode_frame_samples(),
            max_packet_bytes: MAX_PACKET_BYTES,
            algorithmic_delay_samples: self.lookahead_samples,
            static_rtp_pt: None,
        }
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let samples = validate_encode_frame(&self.config, pcm.len(), out.len())?;
        let bytes_written =
            self.inner
                .encode_i16(pcm, samples, out)
                .map_err(|reason| Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason,
                })?;
        Ok(self.finish_encode(bytes_written, samples))
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        let samples = validate_encode_frame(&self.config, pcm.len(), out.len())?;
        let bytes_written =
            self.inner
                .encode(pcm, samples, out)
                .map_err(|reason| Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason,
                })?;
        Ok(self.finish_encode(bytes_written, samples))
    }

    /// Reconstruct the inner encoder from the stored [`OpusConfig`].
    ///
    /// Under `std`, this re-allocates internal boxed state. Call on cold paths
    /// only.
    fn reset(&mut self) {
        if let Ok(inner) = build_inner_encoder(&self.config) {
            self.lookahead_samples = inner.lookahead();
            self.inner = inner;
        }
    }
}

/// Packet-level IETF Opus decoder with PLC and in-band LBRR FEC.
///
/// All decode, concealment, and FEC calls allocate no heap memory. Calling
/// [`PacketDecoder::reset`] reconstructs the inner `opus-rs` decoder from the
/// stored [`OpusConfig`] and is intended for cold paths only.
///
/// Under `no_std` (without the `std` feature), `OpusDecoder` embeds a
/// 46,080-byte inline `f32_scratch` array (`5760 * 2` `f32` samples for
/// 120 ms stereo at 48 kHz) directly in the struct. Place it in static
/// storage or construct it off small stacks.
pub struct OpusDecoder {
    config: OpusConfig,
    inner: opus_rs::OpusDecoder,
    #[cfg(feature = "std")]
    f32_scratch: Box<[f32]>,
    #[cfg(not(feature = "std"))]
    f32_scratch: [f32; NO_STD_SCRATCH_LEN],
}

impl OpusDecoder {
    /// Construct a new Opus decoder from `config`.
    pub fn new(config: OpusConfig) -> Result<Self, Error> {
        config.validate()?;
        let inner = build_inner_decoder(&config)?;
        #[cfg(feature = "std")]
        let f32_scratch = {
            let len = config.max_decode_frame_samples() * usize::from(config.channels);
            vec![0.0f32; len].into_boxed_slice()
        };
        #[cfg(not(feature = "std"))]
        let f32_scratch = [0.0f32; NO_STD_SCRATCH_LEN];
        Ok(Self {
            config,
            inner,
            f32_scratch,
        })
    }

    /// Return the decoder configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> OpusConfig {
        self.config
    }

    /// Return the range decoder final state from the last decoded packet.
    #[inline]
    #[must_use]
    pub fn final_range(&self) -> u32 {
        self.inner.final_range()
    }

    fn parse_decode_target(&self, packet: &[u8], out_len: usize) -> Result<(usize, bool), Error> {
        if packet.is_empty() {
            let default_samples = (self.config.sample_rate_hz as usize / 50)
                .min(self.config.max_decode_frame_samples());
            let needed = default_samples * usize::from(self.config.channels);
            if out_len < needed {
                return Err(Error::BufferTooSmall {
                    needed,
                    provided: out_len,
                });
            }
            return Ok((default_samples, true));
        }
        let toc = OpusToc::parse(packet)?;
        let samples = toc.samples_at_rate(self.config.sample_rate_hz);
        let max_samples = self.config.max_decode_frame_samples();
        if samples == 0 || samples > max_samples {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "decoded packet duration within max_decode_frame_ms",
                got: samples,
            });
        }
        let needed = samples * usize::from(self.config.channels);
        if out_len < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out_len,
            });
        }
        Ok((samples, packet.len() == 1))
    }

    fn decode_into_scratch(
        &mut self,
        packet: &[u8],
        out_len: usize,
    ) -> Result<(usize, bool), Error> {
        let (target_samples, concealed) = self.parse_decode_target(packet, out_len)?;
        let needed = target_samples * usize::from(self.config.channels);
        let decoded = self
            .inner
            .decode(packet, target_samples, &mut self.f32_scratch[..needed])
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        Ok((decoded, concealed))
    }
}

impl PacketDecoder for OpusDecoder {
    fn info(&self) -> CodecInfo {
        let max_samples = self.config.max_decode_frame_samples();
        CodecInfo {
            id: CodecId::Opus,
            audio_sample_rate_hz: self.config.sample_rate_hz,
            rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
            channels: self.config.channels,
            default_ptime_ms: DEFAULT_PTIME_MS,
            min_frame_samples: self.config.min_frame_samples(),
            max_frame_samples: max_samples,
            max_packet_bytes: MAX_PACKET_BYTES,
            algorithmic_delay_samples: 0,
            static_rtp_pt: None,
        }
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        let (decoded, concealed) = self.decode_into_scratch(packet, out.len())?;
        let count = decoded * usize::from(self.config.channels);
        for (dst, &src) in out[..count].iter_mut().zip(&self.f32_scratch[..count]) {
            *dst = f32_to_i16(src);
        }
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        let (target_samples, concealed) = self.parse_decode_target(packet, out.len())?;
        let needed = target_samples * usize::from(self.config.channels);
        let decoded = self
            .inner
            .decode(packet, target_samples, &mut out[..needed])
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        let needed = validate_conceal_frame(&self.config, samples_per_channel, out.len())?;
        let decoded = self
            .inner
            .decode(&[], samples_per_channel, &mut self.f32_scratch[..needed])
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        let count = decoded * usize::from(self.config.channels);
        for (dst, &src) in out[..count].iter_mut().zip(&self.f32_scratch[..count]) {
            *dst = f32_to_i16(src);
        }
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed: true,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        let needed = validate_conceal_frame(&self.config, samples_per_channel, out.len())?;
        let decoded = self
            .inner
            .decode(&[], samples_per_channel, &mut out[..needed])
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed: true,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    fn decode_fec_i16(
        &mut self,
        next_packet: &[u8],
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        let needed = validate_conceal_frame(&self.config, samples_per_channel, out.len())?;
        let decoded = self
            .inner
            .decode_fec(
                next_packet,
                samples_per_channel,
                &mut self.f32_scratch[..needed],
            )
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        let count = decoded * usize::from(self.config.channels);
        for (dst, &src) in out[..count].iter_mut().zip(&self.f32_scratch[..count]) {
            *dst = f32_to_i16(src);
        }
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed: false,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    fn decode_fec_f32(
        &mut self,
        next_packet: &[u8],
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        let needed = validate_conceal_frame(&self.config, samples_per_channel, out.len())?;
        let decoded = self
            .inner
            .decode_fec(next_packet, samples_per_channel, &mut out[..needed])
            .map_err(|reason| Error::InvalidPacket {
                codec: CodecId::Opus,
                reason,
            })?;
        Ok(DecodeOutput {
            samples_per_channel: decoded,
            concealed: false,
            rtp_timestamp_delta: self.config.rtp_delta(decoded),
        })
    }

    /// Reconstruct the inner decoder from the stored [`OpusConfig`].
    ///
    /// Under `std`, this re-allocates internal boxed state. Call on cold paths
    /// only.
    fn reset(&mut self) {
        if let Ok(inner) = build_inner_decoder(&self.config) {
            self.inner = inner;
        }
        self.f32_scratch.fill(0.0);
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<OpusEncoder>();
    assert_send::<OpusDecoder>();
};
