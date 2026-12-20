//! RFC 6716 §3.1/§3.2 Table-of-Contents (ToC) and packet framing parser.

use crate::opus::OpusBandwidth;
use crate::{CodecId, Error};

const MAX_PACKET_DURATION_US: u32 = 120_000;
const MAX_FRAME_COUNT: u8 = 48;

const SILK_DURATIONS_US: [u32; 4] = [10_000, 20_000, 40_000, 60_000];
const HYBRID_DURATIONS_US: [u32; 2] = [10_000, 20_000];
const CELT_DURATIONS_US: [u32; 4] = [2_500, 5_000, 10_000, 20_000];

/// Internal coding mode indicated by an Opus packet ToC byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OpusMode {
    /// SILK-only linear prediction speech mode.
    SilkOnly,
    /// Hybrid SILK low-band + CELT high-band mode.
    Hybrid,
    /// CELT-only MDCT mode.
    CeltOnly,
}

/// Parsed RFC 6716 §3.1/§3.2 Opus packet Table-of-Contents metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpusToc {
    /// Coding mode (SILK-only, Hybrid, or CELT-only).
    pub mode: OpusMode,
    /// Audio bandwidth carried in the packet.
    pub bandwidth: OpusBandwidth,
    /// Duration of each coded frame in microseconds.
    pub frame_duration_us: u32,
    /// True when the packet signals stereo (`s` bit = 1).
    pub stereo: bool,
    /// Number of coded frames in the packet (`1..=48`).
    pub frame_count: u8,
}

impl OpusToc {
    /// Parse and validate the ToC byte and RFC 6716 §3.2 framing header.
    ///
    /// Rejects empty packets, malformed frame lengths, frame counts outside
    /// `1..=48`, invalid padding, and total packet durations above 120 ms.
    pub fn parse(packet: &[u8]) -> Result<Self, Error> {
        let (toc, _) = parse_toc_and_first_frame(packet)?;
        Ok(toc)
    }

    /// Return total packet duration in microseconds across all frames.
    #[inline]
    #[must_use]
    pub const fn total_duration_us(&self) -> u32 {
        self.frame_duration_us * self.frame_count as u32
    }

    /// Return total packet duration in PCM samples per channel at `sample_rate_hz`.
    #[inline]
    #[must_use]
    pub const fn samples_at_rate(&self, sample_rate_hz: u32) -> usize {
        (self.total_duration_us() as u64 * sample_rate_hz as u64 / 1_000_000) as usize
    }
}

/// Peek the first frame's range-coded SILK header to report whether any channel
/// signals an in-band LBRR (low-bitrate redundancy) FEC flag (RFC 6716 §4.2.3).
///
/// Returns `Ok(false)` for empty packets, 1-byte ToC-only DTX packets, and
/// CELT-only packets. Does not allocate or mutate decoder state.
pub fn opus_packet_has_lbrr(packet: &[u8]) -> Result<bool, Error> {
    if packet.len() <= 1 {
        return Ok(false);
    }
    let (toc, first_frame) = parse_toc_and_first_frame(packet)?;
    if toc.mode == OpusMode::CeltOnly || first_frame.is_empty() {
        return Ok(false);
    }
    let silk_frames_per_frame = match toc.frame_duration_us {
        10_000 | 20_000 => 1,
        40_000 => 2,
        60_000 => 3,
        _ => return Ok(false),
    };
    let channels = if toc.stereo { 2 } else { 1 };
    let mut rc = opus_rs::range_coder::RangeCoder::new_decoder(first_frame);
    for _ in 0..channels {
        for _ in 0..silk_frames_per_frame {
            let _vad = rc.decode_bit_logp(1);
        }
        if rc.decode_bit_logp(1) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[inline]
fn parse_frame_size(data: &[u8]) -> Result<(usize, usize), Error> {
    let Some(&first) = data.first() else {
        return Err(Error::InvalidPacket {
            codec: CodecId::Opus,
            reason: "truncated frame length",
        });
    };
    let first = usize::from(first);
    if first < 252 {
        Ok((first, 1))
    } else {
        let Some(&second) = data.get(1) else {
            return Err(Error::InvalidPacket {
                codec: CodecId::Opus,
                reason: "truncated two-byte frame length",
            });
        };
        Ok((usize::from(second) * 4 + first, 2))
    }
}

#[inline]
fn decode_config(config: u8) -> (OpusMode, OpusBandwidth, u32) {
    match config {
        0..=3 => (
            OpusMode::SilkOnly,
            OpusBandwidth::Narrowband,
            SILK_DURATIONS_US[usize::from(config & 0x03)],
        ),
        4..=7 => (
            OpusMode::SilkOnly,
            OpusBandwidth::Mediumband,
            SILK_DURATIONS_US[usize::from(config & 0x03)],
        ),
        8..=11 => (
            OpusMode::SilkOnly,
            OpusBandwidth::Wideband,
            SILK_DURATIONS_US[usize::from(config & 0x03)],
        ),
        12..=13 => (
            OpusMode::Hybrid,
            OpusBandwidth::Superwideband,
            HYBRID_DURATIONS_US[usize::from(config & 0x01)],
        ),
        14..=15 => (
            OpusMode::Hybrid,
            OpusBandwidth::Fullband,
            HYBRID_DURATIONS_US[usize::from(config & 0x01)],
        ),
        16..=19 => (
            OpusMode::CeltOnly,
            OpusBandwidth::Narrowband,
            CELT_DURATIONS_US[usize::from(config & 0x03)],
        ),
        20..=23 => (
            OpusMode::CeltOnly,
            OpusBandwidth::Wideband,
            CELT_DURATIONS_US[usize::from(config & 0x03)],
        ),
        24..=27 => (
            OpusMode::CeltOnly,
            OpusBandwidth::Superwideband,
            CELT_DURATIONS_US[usize::from(config & 0x03)],
        ),
        28..=31 => (
            OpusMode::CeltOnly,
            OpusBandwidth::Fullband,
            CELT_DURATIONS_US[usize::from(config & 0x03)],
        ),
        _ => unreachable!(),
    }
}

pub(crate) fn parse_toc_and_first_frame(packet: &[u8]) -> Result<(OpusToc, &[u8]), Error> {
    let Some(&toc_byte) = packet.first() else {
        return Err(Error::InvalidPacket {
            codec: CodecId::Opus,
            reason: "empty packet",
        });
    };

    let (mode, bandwidth, frame_duration_us) = decode_config(toc_byte >> 3);
    let stereo = (toc_byte & 0x04) != 0;
    let code = toc_byte & 0x03;

    let (frame_count, first_frame) = match code {
        0 => (1u8, &packet[1..]),
        1 => {
            if packet.len() == 1 {
                (2u8, &[][..])
            } else {
                let data = &packet[1..];
                if !data.len().is_multiple_of(2) {
                    return Err(Error::InvalidPacket {
                        codec: CodecId::Opus,
                        reason: "code 1 payload length must be even",
                    });
                }
                let half = data.len() / 2;
                (2u8, &data[..half])
            }
        }
        2 => {
            let data = &packet[1..];
            let (first_len, hdr_len) = parse_frame_size(data)?;
            if hdr_len.saturating_add(first_len) > data.len() {
                return Err(Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason: "code 2 first frame exceeds packet length",
                });
            }
            (2u8, &data[hdr_len..hdr_len + first_len])
        }
        3 => {
            let Some(&count_byte) = packet.get(1) else {
                return Err(Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason: "code 3 packet missing frame count byte",
                });
            };
            let frame_count = count_byte & 0x3F;
            if frame_count == 0 || frame_count > MAX_FRAME_COUNT {
                return Err(Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason: "code 3 frame count out of range 1..=48",
                });
            }
            if frame_duration_us.saturating_mul(u32::from(frame_count)) > MAX_PACKET_DURATION_US {
                return Err(Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason: "packet duration exceeds 120 ms",
                });
            }
            let vbr = (count_byte & 0x80) != 0;
            let has_padding = (count_byte & 0x40) != 0;
            let mut ptr = 2usize;
            let mut pad_len = 0usize;
            if has_padding {
                loop {
                    let Some(&p) = packet.get(ptr) else {
                        return Err(Error::InvalidPacket {
                            codec: CodecId::Opus,
                            reason: "code 3 padding length truncated",
                        });
                    };
                    ptr += 1;
                    if p == 255 {
                        pad_len = pad_len.saturating_add(254);
                    } else {
                        pad_len = pad_len.saturating_add(usize::from(p));
                        break;
                    }
                }
            }
            if ptr.saturating_add(pad_len) > packet.len() {
                return Err(Error::InvalidPacket {
                    codec: CodecId::Opus,
                    reason: "code 3 padding exceeds packet length",
                });
            }
            let end = packet.len() - pad_len;
            let n = usize::from(frame_count);
            let first = if !vbr {
                let data_len = end - ptr;
                if !data_len.is_multiple_of(n) {
                    return Err(Error::InvalidPacket {
                        codec: CodecId::Opus,
                        reason: "code 3 CBR payload not divisible by frame count",
                    });
                }
                let frame_len = data_len / n;
                &packet[ptr..ptr + frame_len]
            } else if n == 1 {
                &packet[ptr..end]
            } else {
                let mut sum = 0usize;
                let mut first_len = 0usize;
                for i in 0..(n - 1) {
                    let (len, hdr_len) = parse_frame_size(&packet[ptr..end])?;
                    ptr += hdr_len;
                    if i == 0 {
                        first_len = len;
                    }
                    sum = sum.saturating_add(len);
                }
                if ptr.saturating_add(sum) > end {
                    return Err(Error::InvalidPacket {
                        codec: CodecId::Opus,
                        reason: "code 3 VBR frame sizes exceed packet length",
                    });
                }
                &packet[ptr..ptr + first_len]
            };
            (frame_count, first)
        }
        _ => unreachable!(),
    };

    if frame_duration_us.saturating_mul(u32::from(frame_count)) > MAX_PACKET_DURATION_US {
        return Err(Error::InvalidPacket {
            codec: CodecId::Opus,
            reason: "packet duration exceeds 120 ms",
        });
    }

    Ok((
        OpusToc {
            mode,
            bandwidth,
            frame_duration_us,
            stereo,
            frame_count,
        },
        first_frame,
    ))
}
