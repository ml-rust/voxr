//! Core packet-level codec identifiers, metadata, and object-safe traits.

use core::fmt;

use crate::Error;

/// Supported VoIP audio codec identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodecId {
    /// ITU-T G.711 mu-law (PCMU, static RTP PT 0).
    Pcmu,
    /// ITU-T G.711 A-law (PCMA, static RTP PT 8).
    Pcma,
    /// ITU-T G.722 SB-ADPCM (static RTP PT 9, 16 kHz audio / 8 kHz RTP clock).
    G722,
    /// IETF Opus (RFC 6716 / RFC 7587, dynamic PT, 48 kHz RTP clock).
    Opus,
    /// ITU-T G.729A/AB CS-ACELP (static RTP PT 18).
    G729,
    /// 3GPP AMR-NB (dynamic PT, 8 kHz).
    AmrNb,
    /// 3GPP AMR-WB / G.722.2 (dynamic PT, 16 kHz).
    AmrWb,
    /// RFC 3389 comfort noise (`CN`, static RTP PT 13).
    Cn,
    /// RFC 4733 DTMF telephone-event (dynamic PT).
    TelephoneEvent,
}

impl fmt::Display for CodecId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Pcmu => "PCMU",
            Self::Pcma => "PCMA",
            Self::G722 => "G.722",
            Self::Opus => "Opus",
            Self::G729 => "G.729",
            Self::AmrNb => "AMR-NB",
            Self::AmrWb => "AMR-WB",
            Self::Cn => "CN",
            Self::TelephoneEvent => "telephone-event",
        };
        f.write_str(name)
    }
}

/// Static properties of a configured encoder or decoder instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodecInfo {
    /// Codec identifier.
    pub id: CodecId,
    /// Actual PCM sample rate in Hz (e.g., G.722 = 16000).
    pub audio_sample_rate_hz: u32,
    /// RFC 3551 / 7587 RTP timestamp clock rate in Hz (e.g., G.722 = 8000, Opus = 48000).
    pub rtp_clock_rate_hz: u32,
    /// Channel count (1 or 2).
    pub channels: u8,
    /// Default SIP packetization time in milliseconds (typically 20).
    pub default_ptime_ms: u16,
    /// Smallest valid frame size in PCM samples per channel.
    pub min_frame_samples: usize,
    /// Largest valid frame size in PCM samples per channel.
    pub max_frame_samples: usize,
    /// Upper bound on encoded packet length in bytes for one packet.
    pub max_packet_bytes: usize,
    /// Algorithmic lookahead, filter, and PLC delay in PCM samples per channel.
    pub algorithmic_delay_samples: usize,
    /// Static RTP payload type (RFC 3551), or `None` for dynamic (96..=127).
    pub static_rtp_pt: Option<u8>,
}

/// Result of encoding one frame or packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOutput {
    /// Number of bytes written into the output slice.
    ///
    /// A value of `0` with `is_dtx == true` marks an untransmitted DTX frame.
    /// A value of `1` with `is_dtx == true` marks an Opus ToC-only DTX frame.
    /// A value of `2` with `is_dtx == true` marks a G.729B SID update frame.
    pub bytes_written: usize,
    /// True when the frame is DTX-suppressed, a SID update, or a ToC-only frame.
    pub is_dtx: bool,
    /// RTP timestamp increment in `rtp_clock_rate_hz` ticks for this input.
    pub rtp_timestamp_delta: u32,
}

/// Result of decoding or concealing one packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeOutput {
    /// Decoded PCM samples per channel written into the output slice.
    pub samples_per_channel: usize,
    /// True when PLC or CNG synthesized the output.
    pub concealed: bool,
    /// RTP timestamp duration in `rtp_clock_rate_hz` ticks for this output.
    pub rtp_timestamp_delta: u32,
}

/// Object-safe packet-level audio encoder.
pub trait PacketEncoder: Send {
    /// Return metadata describing this encoder instance.
    fn info(&self) -> CodecInfo;

    /// Encode interleaved 16-bit PCM samples into `out`.
    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error>;

    /// Encode interleaved normalized `f32` PCM samples into `out`.
    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error>;

    /// Reset internal encoder state to initial values.
    fn reset(&mut self);
}

/// Object-safe packet-level audio decoder with loss concealment and optional FEC.
pub trait PacketDecoder: Send {
    /// Return metadata describing this decoder instance.
    fn info(&self) -> CodecInfo;

    /// Decode an encoded packet into interleaved 16-bit PCM samples.
    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error>;

    /// Decode an encoded packet into interleaved normalized `f32` PCM samples.
    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error>;

    /// Conceal `samples_per_channel` of lost audio into interleaved `i16` PCM.
    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error>;

    /// Conceal `samples_per_channel` of lost audio into interleaved `f32` PCM.
    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error>;

    /// Recover a lost frame from `next_packet` in-band FEC without consuming it.
    ///
    /// Returns [`Error::Unsupported`] for codecs without in-band FEC.
    fn decode_fec_i16(
        &mut self,
        _next_packet: &[u8],
        _samples_per_channel: usize,
        _out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        Err(Error::Unsupported {
            codec: self.info().id,
            feature: "in-band-fec",
        })
    }

    /// Recover a lost frame from `next_packet` in-band FEC without consuming it.
    ///
    /// Returns [`Error::Unsupported`] for codecs without in-band FEC.
    fn decode_fec_f32(
        &mut self,
        _next_packet: &[u8],
        _samples_per_channel: usize,
        _out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        Err(Error::Unsupported {
            codec: self.info().id,
            feature: "in-band-fec",
        })
    }

    /// Reset internal decoder state to initial values.
    fn reset(&mut self);
}
