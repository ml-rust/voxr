//! Packet-level 3GPP AMR-NB encoder and decoder implementing
//! [`PacketEncoder`] and [`PacketDecoder`].

use crate::amr_nb::bitstream::{
    FT_NO_DATA, FT_SID, FrameHeader, MAX_FRAME_BYTES, pack_no_data_frame, pack_sid_frame,
    pack_speech_frame, payload_len, unpack_sid_payload, unpack_speech_payload,
};
use crate::amr_nb::decoder::AmrNbDecCore;
use crate::amr_nb::encoder::{AmrNbEncCore, EncodedFrame};
use crate::amr_nb::tables::FRAME_SIZE;
use crate::{
    CodecId, CodecInfo, DecodeOutput, EncodeOutput, Error, PacketDecoder, PacketEncoder,
    f32_to_i16, i16_to_f32,
};

const AUDIO_SAMPLE_RATE_HZ: u32 = 8_000;
const RTP_CLOCK_RATE_HZ: u32 = 8_000;
const DEFAULT_PTIME_MS: u16 = 20;
const ALGORITHMIC_DELAY_SAMPLES: usize = 200; // 20 ms frame + 5 ms lookahead

/// 3GPP TS 26.071 / TS 26.101 AMR-NB speech bit-rate modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum AmrNbMode {
    /// 4.75 kbit/s (95 bits, 13 bytes with frame header).
    Mr475 = 0,
    /// 5.15 kbit/s (103 bits, 14 bytes with frame header).
    Mr515 = 1,
    /// 5.90 kbit/s (118 bits, 16 bytes with frame header).
    Mr59 = 2,
    /// 6.70 kbit/s (134 bits, 18 bytes with frame header).
    Mr67 = 3,
    /// 7.40 kbit/s (148 bits, 20 bytes with frame header).
    Mr74 = 4,
    /// 7.95 kbit/s (159 bits, 21 bytes with frame header).
    Mr795 = 5,
    /// 10.2 kbit/s (204 bits, 27 bytes with frame header).
    Mr102 = 6,
    /// 12.2 kbit/s (244 bits, 32 bytes with frame header).
    Mr122 = 7,
}

impl AmrNbMode {
    /// Return the 3GPP TS 26.101 frame type value (`0..=7`).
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
            Self::Mr475 => 4_750,
            Self::Mr515 => 5_150,
            Self::Mr59 => 5_900,
            Self::Mr67 => 6_700,
            Self::Mr74 => 7_400,
            Self::Mr795 => 7_950,
            Self::Mr102 => 10_200,
            Self::Mr122 => 12_200,
        }
    }
}

/// Configuration for a 3GPP AMR-NB encoder or decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmrNbConfig {
    /// Active speech coding mode (`Mr475`..`Mr122`).
    pub mode: AmrNbMode,
    /// Enable DTX / SID comfort-noise emission on the encoder.
    pub dtx: bool,
}

impl Default for AmrNbConfig {
    fn default() -> Self {
        Self {
            mode: AmrNbMode::Mr122,
            dtx: false,
        }
    }
}

const fn codec_info() -> CodecInfo {
    CodecInfo {
        id: CodecId::AmrNb,
        audio_sample_rate_hz: AUDIO_SAMPLE_RATE_HZ,
        rtp_clock_rate_hz: RTP_CLOCK_RATE_HZ,
        channels: 1,
        default_ptime_ms: DEFAULT_PTIME_MS,
        min_frame_samples: FRAME_SIZE,
        max_frame_samples: FRAME_SIZE,
        max_packet_bytes: MAX_FRAME_BYTES,
        algorithmic_delay_samples: ALGORITHMIC_DELAY_SAMPLES,
        static_rtp_pt: None,
    }
}

/// Pure-Rust, allocation-free 3GPP AMR-NB encoder.
pub struct AmrNbEncoder {
    config: AmrNbConfig,
    core: AmrNbEncCore,
}

impl AmrNbEncoder {
    /// Construct a new AMR-NB encoder with the given config.
    #[must_use]
    pub fn new(config: AmrNbConfig) -> Self {
        Self {
            config,
            core: AmrNbEncCore::new(),
        }
    }

    /// Return the active encoder config.
    #[inline]
    #[must_use]
    pub fn config(&self) -> AmrNbConfig {
        self.config
    }

    /// Switch the active speech mode mid-stream without resetting filter state.
    #[inline]
    pub fn set_mode(&mut self, mode: AmrNbMode) {
        self.config.mode = mode;
    }

    /// Enable or disable DTX/SID emission mid-stream.
    #[inline]
    pub fn set_dtx(&mut self, dtx: bool) {
        self.config.dtx = dtx;
    }

    fn encode_samples(
        &mut self,
        pcm: &[i16; FRAME_SIZE],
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
            rtp_timestamp_delta: FRAME_SIZE as u32,
        })
    }
}

impl PacketEncoder for AmrNbEncoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn encode_i16(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        if pcm.len() != FRAME_SIZE {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "160",
                got: pcm.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        frame.copy_from_slice(pcm);
        self.encode_samples(&frame, out)
    }

    fn encode_f32(&mut self, pcm: &[f32], out: &mut [u8]) -> Result<EncodeOutput, Error> {
        if pcm.len() != FRAME_SIZE {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "160",
                got: pcm.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        for (dst, &src) in frame.iter_mut().zip(pcm.iter()) {
            *dst = f32_to_i16(src);
        }
        self.encode_samples(&frame, out)
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

/// Pure-Rust, allocation-free 3GPP AMR-NB decoder.
pub struct AmrNbDecoder {
    core: AmrNbDecCore,
}

impl Default for AmrNbDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AmrNbDecoder {
    /// Construct a new AMR-NB decoder in its initial reset state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            core: AmrNbDecCore::new(),
        }
    }

    fn decode_inner(
        &mut self,
        packet: &[u8],
        out: &mut [i16; FRAME_SIZE],
    ) -> Result<DecodeOutput, Error> {
        if packet.is_empty() {
            self.core.conceal_frame(out);
            return Ok(DecodeOutput {
                samples_per_channel: FRAME_SIZE,
                concealed: true,
                rtp_timestamp_delta: FRAME_SIZE as u32,
            });
        }

        let header = FrameHeader::from_byte(packet[0])?;
        let expected_payload = payload_len(header.ft).ok_or(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            reason: "reserved AMR-NB frame type",
        })?;
        let payload = &packet[1..];
        if payload.len() != expected_payload {
            return Err(Error::InvalidPacket {
                codec: CodecId::AmrNb,
                reason: "AMR-NB packet length does not match frame type",
            });
        }

        if !header.quality_ok {
            self.core.conceal_frame(out);
            return Ok(DecodeOutput {
                samples_per_channel: FRAME_SIZE,
                concealed: true,
                rtp_timestamp_delta: FRAME_SIZE as u32,
            });
        }

        match header.ft {
            0..=7 => {
                let frame = unpack_speech_payload(header.ft, payload)?;
                self.core.decode_speech(header.ft, &frame, out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE,
                    concealed: false,
                    rtp_timestamp_delta: FRAME_SIZE as u32,
                })
            }
            FT_SID => {
                let sid = unpack_sid_payload(payload)?;
                self.core.decode_sid(&sid, out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE,
                    concealed: true,
                    rtp_timestamp_delta: FRAME_SIZE as u32,
                })
            }
            FT_NO_DATA => {
                self.core.synthesize_cng(out);
                Ok(DecodeOutput {
                    samples_per_channel: FRAME_SIZE,
                    concealed: true,
                    rtp_timestamp_delta: FRAME_SIZE as u32,
                })
            }
            _ => Err(Error::InvalidPacket {
                codec: CodecId::AmrNb,
                reason: "reserved AMR-NB frame type",
            }),
        }
    }
}

impl PacketDecoder for AmrNbDecoder {
    fn info(&self) -> CodecInfo {
        codec_info()
    }

    fn decode_i16(&mut self, packet: &[u8], out: &mut [i16]) -> Result<DecodeOutput, Error> {
        if out.len() < FRAME_SIZE {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        let res = self.decode_inner(packet, &mut frame)?;
        out[..FRAME_SIZE].copy_from_slice(&frame);
        Ok(res)
    }

    fn decode_f32(&mut self, packet: &[u8], out: &mut [f32]) -> Result<DecodeOutput, Error> {
        if out.len() < FRAME_SIZE {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        let res = self.decode_inner(packet, &mut frame)?;
        for (dst, &src) in out[..FRAME_SIZE].iter_mut().zip(frame.iter()) {
            *dst = i16_to_f32(src);
        }
        Ok(res)
    }

    fn decode_lost_i16(
        &mut self,
        samples_per_channel: usize,
        out: &mut [i16],
    ) -> Result<DecodeOutput, Error> {
        if samples_per_channel != FRAME_SIZE {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "160",
                got: samples_per_channel,
            });
        }
        if out.len() < FRAME_SIZE {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        self.core.conceal_frame(&mut frame);
        out[..FRAME_SIZE].copy_from_slice(&frame);
        Ok(DecodeOutput {
            samples_per_channel: FRAME_SIZE,
            concealed: true,
            rtp_timestamp_delta: FRAME_SIZE as u32,
        })
    }

    fn decode_lost_f32(
        &mut self,
        samples_per_channel: usize,
        out: &mut [f32],
    ) -> Result<DecodeOutput, Error> {
        if samples_per_channel != FRAME_SIZE {
            return Err(Error::InvalidFrameSize {
                expected_multiple_or_range: "160",
                got: samples_per_channel,
            });
        }
        if out.len() < FRAME_SIZE {
            return Err(Error::BufferTooSmall {
                needed: FRAME_SIZE,
                provided: out.len(),
            });
        }
        let mut frame = [0_i16; FRAME_SIZE];
        self.core.conceal_frame(&mut frame);
        for (dst, &src) in out[..FRAME_SIZE].iter_mut().zip(frame.iter()) {
            *dst = i16_to_f32(src);
        }
        Ok(DecodeOutput {
            samples_per_channel: FRAME_SIZE,
            concealed: true,
            rtp_timestamp_delta: FRAME_SIZE as u32,
        })
    }

    fn reset(&mut self) {
        self.core.reset();
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<AmrNbEncoder>();
    assert_send::<AmrNbDecoder>();
};
