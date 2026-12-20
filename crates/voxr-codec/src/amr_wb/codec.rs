//! Packet-level 3GPP AMR-WB (G.722.2) encoder and decoder implementing
//! [`PacketEncoder`] and [`PacketDecoder`].

use crate::amr_wb::bitstream::{
    FT_NO_DATA, FT_SID, FT_SPEECH_LOST, FrameHeader, MAX_FRAME_BYTES, pack_no_data_frame,
    pack_sid_frame, pack_speech_frame, payload_len, unpack_sid_payload, unpack_speech_payload,
};
use crate::amr_wb::decoder::AmrWbDecCore;
use crate::amr_wb::encoder::{AmrWbEncCore, EncodedFrame};
use crate::amr_wb::tables::FRAME_SIZE_16K;
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder,
    f32_to_i16, i16_to_f32,
};

const AUDIO_SAMPLE_RATE_HZ: u32 = 16_000;
const RTP_CLOCK_RATE_HZ: u32 = 16_000;
const DEFAULT_PTIME_MS: u16 = 20;
const ALGORITHMIC_DELAY_SAMPLES: usize = 400; // 20 ms frame + 5 ms lookahead @ 16 kHz

/// 3GPP TS 26.171 / TS 26.201 AMR-WB (G.722.2) speech bit-rate modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AmrWbMode {
    /// 6.60 kbit/s (132 bits, 18 bytes with frame header).
    Wb660 = 0,
    /// 8.85 kbit/s (177 bits, 24 bytes with frame header).
    Wb885 = 1,
    /// 12.65 kbit/s (253 bits, 33 bytes with frame header).
    Wb1265 = 2,
    /// 14.25 kbit/s (285 bits, 37 bytes with frame header).
    Wb1425 = 3,
    /// 15.85 kbit/s (317 bits, 41 bytes with frame header).
    Wb1585 = 4,
    /// 18.25 kbit/s (365 bits, 47 bytes with frame header).
    Wb1825 = 5,
    /// 19.85 kbit/s (397 bits, 51 bytes with frame header).
    Wb1985 = 6,
    /// 23.05 kbit/s (461 bits, 59 bytes with frame header).
    Wb2305 = 7,
    /// 23.85 kbit/s (477 bits, 61 bytes with frame header).
    Wb2385 = 8,
}

impl AmrWbMode {
    /// Return the 3GPP TS 26.201 frame type value (`0..=8`).
    #[inline]
    #[must_use]
    pub const fn frame_type(self) -> u8 {
        self as u8
    }

    /// Return the nominal bitrate in bits per second.
    #[inline]
    #[must_use]
    pub const fn bitrate_bps(self) -> u32 {
        match self {
            Self::Wb660 => 6_600,
            Self::Wb885 => 8_850,
            Self::Wb1265 => 12_650,
            Self::Wb1425 => 14_250,
            Self::Wb1585 => 15_850,
            Self::Wb1825 => 18_250,
            Self::Wb1985 => 19_850,
            Self::Wb2305 => 23_050,
            Self::Wb2385 => 23_850,
        }
    }
}

/// Configuration for a 3GPP AMR-WB encoder or decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmrWbConfig {
    /// Active speech coding mode (`Wb660`..`Wb2385`).
    pub mode: AmrWbMode,
    /// Enable DTX / SID comfort-noise emission on the encoder.
    pub dtx: bool,
}

impl Default for AmrWbConfig {
    fn default() -> Self {
        Self {
            mode: AmrWbMode::Wb2385,
            dtx: false,
        }
    }
}

const fn codec_info() -> CodecInfo {
    CodecInfo {
        id: CodecId::AmrWb,
        audio_sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
        rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
        channels: 1,
        default_ptime_ms: DEFAULT_PTIME_MS,
        min_frame_samples: FRAME_SIZE_16K,
        max_frame_samples: FRAME_SIZE_16K,
        max_packet_bytes: MAX_FRAME_BYTES,
        algorithmic_delay_samples: ALGORITHMIC_DELAY_SAMPLES,
        static_rtp_pt: None,
    }
}

/// Pure-Rust, allocation-free 3GPP AMR-WB encoder.
pub struct AmrWbEncoder {
    config: AmrWbConfig,
    core: AmrWbEncCore,
}

impl AmrWbEncoder {
    /// Construct a new AMR-WB encoder with the given config.
    #[must_use]
    pub fn new(config: AmrWbConfig) -> Self {
        Self {
            config,
            core: AmrWbEncCore::new(),
        }
    }

    /// Return the active encoder config.
    #[inline]
    #[must_use]
    pub fn config(&self) -> AmrWbConfig {
        self.config
    }

    /// Switch the active speech mode mid-stream without resetting filter state.
    #[inline]
    pub fn set_mode(&mut self, mode: AmrWbMode) {
        self.config.mode = mode;
    }

    /// Enable or disable DTX/SID emission mid-stream.
    #[inline]
    pub fn set_dtx(&mut self, dtx: bool) {
        self.config.dtx = dtx;
    }

    fn encode_samples(
        &mut self,
        pcm: &[i16; FRAME_SIZE_16K],
        out: &mut [u8],
    ) -> Result<EncodeOutput, Error> {
        let ft = self.config.mode.frame_type();
        let needed = 1 + payload_len(ft).unwrap_or(0);
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }

        let (bytes_written, is_dtx) = match self.core.encode_frame(ft, self.config.dtx, pcm) {
            EncodedFrame::Speech(ref frame) => {
                let n = pack_speech_frame(ft, frame, out)?;
                (n, false)
            }
            EncodedFrame::Sid(ref sid) => {
                let n = pack_sid_frame(sid, out)?;
                (n, true)
            }
            EncodedFrame::NoData => {
                let n = pack_no_data_frame(out)?;
                (n, true)
            }
        };

        Ok(EncodeOutput {
            bytes_written,
            is_dtx,
            rtp_timestamp_delta: FRAME_SIZE_16K as u32,
        })
    }
}

impl PacketEncoder for AmrWbEncoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        if pcm.len() != FRAME_SIZE_16K {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "320",
                got: pcm.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        frame.copy_from_slice(pcm);
        self.encode_samples(&frame, out)
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        if pcm.len() != FRAME_SIZE_16K {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "320",
                got: pcm.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        for (dst, &src) in frame.iter_mut().zip(pcm.iter()) {
            *dst = f32_to_i16(src);
        }
        self.encode_samples(&frame, out)
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

/// Pure-Rust, allocation-free 3GPP AMR-WB decoder.
pub struct AmrWbDecoder {
    core: AmrWbDecCore,
}

impl Default for AmrWbDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrWbDecoder {
    /// Construct a new AMR-WB decoder in its initial reset state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            core: AmrWbDecCore::new(),
        }
    }

    fn decode_inner(
        &mut self,
        packet: &[u8],
        out: &mut [i16; FRAME_SIZE_16K],
    ) -> Result<DecodeOutput, Error> {
        if packet.is_empty() {
            self.core.conceal_frame(out);
            return Ok(DecodeOutput {
                samples_per_channel: FRAME_SIZE_16K,
                concealed: true,
                rtp_timestamp_delta: FRAME_SIZE_16K as u32,
            });
        }

        let header = FrameHeader::from_byte(packet[0])?;
        let expected_payload = payload_len(header.ft).ok_or(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            reason: "reserved AMR-WB frame type",
        })?;
        let payload = &packet[1..];
        if payload.len() != expected_payload {
            return Err(Error::InvalidPacket {
                codec: CodecId::AmrWb,
                reason: "AMR-WB packet length does not match frame type",
            });
        }

        if !header.quality_ok || header.ft == FT_SPEECH_LOST {
            self.core.conceal_frame(out);
            return Ok(DecodeOutput {
                samples_per_channel: FRAME_SIZE_16K,
                concealed: true,
                rtp_timestamp_delta: FRAME_SIZE_16K as u32,
            });
        }

        match header.ft {
            0..=8 => {
                let frame = unpack_speech_payload(header.ft, payload)?;
                self.core.decode_speech(header.ft, &frame, out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE_16K,
                    concealed: false,
                    rtp_timestamp_delta: FRAME_SIZE_16K as u32,
                })
            }
            FT_SID => {
                let sid = unpack_sid_payload(payload)?;
                self.core.decode_sid(&sid, out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE_16K,
                    concealed: true,
                    rtp_timestamp_delta: FRAME_SIZE_16K as u32,
                })
            }
            FT_NO_DATA => {
                self.core.synthesize_cng(out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE_16K,
                    concealed: true,
                    rtp_timestamp_delta: FRAME_SIZE_16K as u32,
                })
            }
            _ => Err(Error::InvalidPacket {
                codec: CodecId::AmrWb,
                reason: "reserved AMR-WB frame type",
            }),
        }
    }
}

impl PacketDecoder for AmrWbDecoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        if out.len() < FRAME_SIZE_16K {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE_16K,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        let res = self.decode_inner(packet, &mut frame)?;
        out[..FRAME_SIZE_16K].copy_from_slice(&frame);
        Ok(res)
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        if out.len() < FRAME_SIZE_16K {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE_16K,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        let res = self.decode_inner(packet, &mut frame)?;
        for (dst, &src) in out[..FRAME_SIZE_16K].iter_mut().zip(frame.iter()) {
            *dst = i16_to_f32(src);
        }
        Ok(res)
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        if samples_per_channel != FRAME_SIZE_16K {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "320",
                got: samples_per_channel,
            });
        }
        if out.len() < FRAME_SIZE_16K {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE_16K,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        self.core.conceal_frame(&mut frame);
        out[..FRAME_SIZE_16K].copy_from_slice(&frame);
        Ok(DecodeOutput {
            samples_per_channel: FRAME_SIZE_16K,
            concealed: true,
            rtp_timestamp_delta: FRAME_SIZE_16K as u32,
        })
    }

    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        if samples_per_channel != FRAME_SIZE_16K {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "320",
                got: samples_per_channel,
            });
        }
        if out.len() < FRAME_SIZE_16K {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE_16K,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE_16K];
        self.core.conceal_frame(&mut frame);
        for (dst, &src) in out[..FRAME_SIZE_16K].iter_mut().zip(frame.iter()) {
            *dst = i16_to_f32(src);
        }
        Ok(DecodeOutput {
            samples_per_channel: FRAME_SIZE_16K,
            concealed: true,
            rtp_timestamp_delta: FRAME_SIZE_16K as u32,
        })
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<AmrWbEncoder>();
    assert_send::<AmrWbDecoder>();
};
