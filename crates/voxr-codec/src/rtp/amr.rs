//! RFC 4867 AMR-NB and AMR-WB RTP payload framing and parsing.
//!
//! Supports octet-aligned (`octet-aligned=1`) and bandwidth-efficient
//! (`octet-aligned=0`) modes with zero heap allocation and `#![no_std]`
//! compatibility. CRC, interleaving, and robust sorting are explicitly
//! rejected with [`Error::Unsupported`].

use crate::{CodecId, Error};

/// Maximum number of frames supported in one parsed or packed RFC 4867 packet.
pub const MAX_AMR_FRAMES_PER_PACKET: usize = 32;

/// AMR-NB speech and SID payload bit lengths indexed by 4-bit `FT` (3GPP TS 26.101).
const AMR_NB_BITS: [usize; 9] = [95, 103, 118, 134, 148, 159, 204, 244, 39];

/// AMR-WB speech and SID payload bit lengths indexed by 4-bit `FT` (3GPP TS 26.201).
const AMR_WB_BITS: [usize; 10] = [132, 177, 253, 285, 317, 365, 397, 461, 477, 40];

/// AMR speech band selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmrBand {
    /// AMR Narrowband (8 kHz, RFC 4867 `AMR`).
    Narrowband,
    /// AMR Wideband / G.722.2 (16 kHz, RFC 4867 `AMR-WB`).
    Wideband,
}

impl AmrBand {
    /// Return the corresponding [`CodecId`].
    #[inline]
    #[must_use]
    pub const fn codec_id(self) -> CodecId {
        match self {
            Self::Narrowband => CodecId::AmrNb,
            Self::Wideband => CodecId::AmrWb,
        }
    }
}

/// RFC 4867 payload packing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AmrPackingMode {
    /// Octet-aligned mode (`octet-aligned=1`).
    OctetAligned,
    /// Bandwidth-efficient bit-packed mode (`octet-aligned=0`).
    BandwidthEfficient,
}

/// RFC 4867 AMR RTP payload framing configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmrRtpConfig {
    /// AMR band (`Narrowband` or `Wideband`).
    pub band: AmrBand,
    /// Payload packing mode (`OctetAligned` or `BandwidthEfficient`).
    pub packing: AmrPackingMode,
    /// RFC 4867 CRC mode (`crc=1`). Unsupported; rejected by [`Self::validate`].
    pub crc: bool,
    /// RFC 4867 interleaving window (`interleaving=N`). Unsupported; rejected by [`Self::validate`].
    pub interleaving: Option<u8>,
    /// RFC 4867 robust sorting (`robust-sorting=1`). Unsupported; rejected by [`Self::validate`].
    pub robust_sorting: bool,
}

impl AmrRtpConfig {
    /// Create a baseline AMR-NB configuration with optional modes disabled.
    #[inline]
    #[must_use]
    pub const fn narrowband(packing: AmrPackingMode) -> Self {
        Self {
            band: AmrBand::Narrowband,
            packing,
            crc: false,
            interleaving: None,
            robust_sorting: false,
        }
    }

    /// Create a baseline AMR-WB configuration with optional modes disabled.
    #[inline]
    #[must_use]
    pub const fn wideband(packing: AmrPackingMode) -> Self {
        Self {
            band: AmrBand::Wideband,
            packing,
            crc: false,
            interleaving: None,
            robust_sorting: false,
        }
    }

    /// Check that no unsupported RFC 4867 mode is requested.
    pub const fn validate(&self) -> Result<(), Error> {
        let codec = self.band.codec_id();
        if self.crc {
            return Err(Error::Unsupported {
                codec,
                feature: "crc",
            });
        }
        if self.interleaving.is_some() {
            return Err(Error::Unsupported {
                codec,
                feature: "interleaving",
            });
        }
        if self.robust_sorting {
            return Err(Error::Unsupported {
                codec,
                feature: "robust-sorting",
            });
        }
        Ok(())
    }
}

/// Parsed RFC 4867 table-of-contents entry for one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmrTocEntry {
    /// 4-bit frame type (`FT`).
    pub ft: u8,
    /// Frame quality indicator (`Q`); `true` denotes an undamaged frame.
    pub quality_ok: bool,
}

impl AmrTocEntry {
    /// Return `true` when `ft` identifies a SID frame for `band`.
    #[inline]
    #[must_use]
    pub const fn is_sid(&self, band: AmrBand) -> bool {
        match band {
            AmrBand::Narrowband => self.ft == 8,
            AmrBand::Wideband => self.ft == 9,
        }
    }

    /// Return `true` when `ft` identifies a `NO_DATA` frame (`FT = 15`).
    #[inline]
    #[must_use]
    pub const fn is_no_data(&self, _band: AmrBand) -> bool {
        self.ft == 15
    }

    /// Return `true` when `ft` identifies an AMR-WB `SPEECH_LOST` frame (`FT = 14`).
    #[inline]
    #[must_use]
    pub const fn is_speech_lost(&self, band: AmrBand) -> bool {
        matches!(band, AmrBand::Wideband) && self.ft == 14
    }

    /// Return the exact payload bit length for this frame type under `band`.
    ///
    /// Rejects reserved frame types (`9..=14` for AMR-NB, `10..=13` for AMR-WB)
    /// and values above `15` with [`Error::InvalidPacket`].
    pub const fn frame_bits(&self, band: AmrBand) -> Result<usize, Error> {
        match band {
            AmrBand::Narrowband => match self.ft {
                0..=8 => Ok(AMR_NB_BITS[self.ft as usize]),
                15 => Ok(0),
                _ => Err(Error::InvalidPacket {
                    codec: CodecId::AmrNb,
                    reason: "reserved or invalid AMR-NB FT",
                }),
            },
            AmrBand::Wideband => match self.ft {
                0..=9 => Ok(AMR_WB_BITS[self.ft as usize]),
                14 | 15 => Ok(0),
                _ => Err(Error::InvalidPacket {
                    codec: CodecId::AmrWb,
                    reason: "reserved or invalid AMR-WB FT",
                }),
            },
        }
    }

    /// Return the octet-aligned payload byte length (`ceil(bits / 8)`).
    pub const fn frame_octets(&self, band: AmrBand) -> Result<usize, Error> {
        match self.frame_bits(band) {
            Ok(bits) => Ok(bits.div_ceil(8)),
            Err(err) => Err(err),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AmrFrameMeta {
    toc: AmrTocEntry,
    bit_offset: u16,
    bit_len: u16,
}

impl AmrFrameMeta {
    const EMPTY: Self = Self {
        toc: AmrTocEntry {
            ft: 15,
            quality_ok: false,
        },
        bit_offset: 0,
        bit_len: 0,
    };
}

/// Zero-allocation parser for an RFC 4867 AMR-NB or AMR-WB RTP payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmrRtpPacket<'a> {
    bytes: &'a [u8],
    config: AmrRtpConfig,
    cmr: u8,
    frame_count: usize,
    frames: [AmrFrameMeta; MAX_AMR_FRAMES_PER_PACKET],
}

impl<'a> AmrRtpPacket<'a> {
    /// Parse an RFC 4867 AMR RTP payload using `config`.
    ///
    /// Rejects unsupported configuration flags with [`Error::Unsupported`],
    /// and rejects empty, truncated, oversized, reserved-FT, or
    /// trailing-garbage payloads with [`Error::InvalidPacket`].
    pub fn parse(bytes: &'a [u8], config: AmrRtpConfig) -> Result<Self, Error> {
        config.validate()?;
        let codec = config.band.codec_id();
        if bytes.is_empty() {
            return Err(Error::InvalidPacket {
                codec,
                reason: "empty AMR RTP payload",
            });
        }

        let mut frames = [AmrFrameMeta::EMPTY; MAX_AMR_FRAMES_PER_PACKET];
        let mut frame_count = 0usize;

        let cmr = match config.packing {
            AmrPackingMode::OctetAligned => {
                let cmr = bytes[0] >> 4;
                let mut pos = 1usize;
                let mut more = true;
                while more {
                    if pos >= bytes.len() {
                        return Err(Error::InvalidPacket {
                            codec,
                            reason: "truncated AMR ToC",
                        });
                    }
                    if frame_count >= MAX_AMR_FRAMES_PER_PACKET {
                        return Err(Error::InvalidPacket {
                            codec,
                            reason: "too many AMR frames in packet",
                        });
                    }
                    let entry = bytes[pos];
                    pos += 1;
                    more = (entry & 0x80) != 0;
                    let ft = (entry >> 3) & 0x0F;
                    let quality_ok = (entry & 0x04) != 0;
                    let toc = AmrTocEntry { ft, quality_ok };
                    let bit_len = toc.frame_bits(config.band)?;
                    frames[frame_count] = AmrFrameMeta {
                        toc,
                        bit_offset: 0,
                        bit_len: bit_len as u16,
                    };
                    frame_count += 1;
                }

                let mut payload_byte_offset = pos;
                for meta in &mut frames[..frame_count] {
                    let frame_bytes = (meta.bit_len as usize).div_ceil(8);
                    meta.bit_offset = (payload_byte_offset * 8) as u16;
                    payload_byte_offset = payload_byte_offset.checked_add(frame_bytes).ok_or(
                        Error::InvalidPacket {
                            codec,
                            reason: "AMR payload length overflow",
                        },
                    )?;
                }
                if payload_byte_offset != bytes.len() {
                    return Err(Error::InvalidPacket {
                        codec,
                        reason: "AMR octet-aligned payload length mismatch",
                    });
                }
                cmr
            }
            AmrPackingMode::BandwidthEfficient => {
                let total_available_bits = bytes.len().saturating_mul(8);
                let cmr = read_bits_u8(bytes, 0, 4);
                let mut bit_pos = 4usize;
                let mut more = true;
                while more {
                    if bit_pos + 6 > total_available_bits {
                        return Err(Error::InvalidPacket {
                            codec,
                            reason: "truncated AMR bandwidth-efficient ToC",
                        });
                    }
                    if frame_count >= MAX_AMR_FRAMES_PER_PACKET {
                        return Err(Error::InvalidPacket {
                            codec,
                            reason: "too many AMR frames in packet",
                        });
                    }
                    let entry = read_bits_u8(bytes, bit_pos, 6);
                    bit_pos += 6;
                    more = (entry & 0x20) != 0;
                    let ft = (entry >> 1) & 0x0F;
                    let quality_ok = (entry & 0x01) != 0;
                    let toc = AmrTocEntry { ft, quality_ok };
                    let bit_len = toc.frame_bits(config.band)?;
                    frames[frame_count] = AmrFrameMeta {
                        toc,
                        bit_offset: 0,
                        bit_len: bit_len as u16,
                    };
                    frame_count += 1;
                }

                for meta in &mut frames[..frame_count] {
                    meta.bit_offset = bit_pos as u16;
                    bit_pos =
                        bit_pos
                            .checked_add(meta.bit_len as usize)
                            .ok_or(Error::InvalidPacket {
                                codec,
                                reason: "AMR payload bit length overflow",
                            })?;
                }

                let expected_bytes = bit_pos.div_ceil(8);
                if expected_bytes != bytes.len() {
                    return Err(Error::InvalidPacket {
                        codec,
                        reason: "AMR bandwidth-efficient payload length mismatch",
                    });
                }
                let used_in_last = bit_pos & 7;
                if used_in_last != 0 {
                    let pad_mask = (1u8 << (8 - used_in_last)) - 1;
                    if (bytes[expected_bytes - 1] & pad_mask) != 0 {
                        return Err(Error::InvalidPacket {
                            codec,
                            reason: "non-zero trailing padding bits in AMR payload",
                        });
                    }
                }
                cmr
            }
        };

        Ok(Self {
            bytes,
            config,
            cmr,
            frame_count,
            frames,
        })
    }

    /// Return the 4-bit codec mode request (`CMR`) value.
    #[inline]
    #[must_use]
    pub const fn cmr(&self) -> u8 {
        self.cmr
    }

    /// Return the number of frames in this packet.
    #[inline]
    #[must_use]
    pub const fn frame_count(&self) -> usize {
        self.frame_count
    }

    /// Return the ToC entry for frame `idx`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn toc(&self, idx: usize) -> Option<AmrTocEntry> {
        if idx < self.frame_count {
            Some(self.frames[idx].toc)
        } else {
            None
        }
    }

    /// Copy the `idx`-th frame's MSB-aligned payload bits into `out`.
    ///
    /// Unused trailing bits in the last written byte are zeroed.
    /// Returns `(toc, bit_len)` on success.
    pub fn copy_frame_bits(
        &self,
        idx: usize,
        out: &mut [u8],
    ) -> Result<(AmrTocEntry, usize), Error> {
        if idx >= self.frame_count {
            return Err(Error::InvalidPacket {
                codec: self.config.band.codec_id(),
                reason: "AMR frame index out of range",
            });
        }
        let meta = self.frames[idx];
        let bit_len = meta.bit_len as usize;
        let needed = bit_len.div_ceil(8);
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }
        out[..needed].fill(0);
        if bit_len > 0 {
            copy_bits(self.bytes, meta.bit_offset as usize, out, 0, bit_len);
        }
        Ok((meta.toc, bit_len))
    }

    /// Iterate over all frames in this packet as [`AmrFrameView`] items.
    #[inline]
    pub const fn iter_frames(&self) -> AmrFrameIter<'_> {
        AmrFrameIter {
            packet: self,
            index: 0,
        }
    }
}

/// View of one frame inside a parsed [`AmrRtpPacket`].
#[derive(Debug, Clone, Copy)]
pub struct AmrFrameView<'a> {
    bytes: &'a [u8],
    /// Parsed ToC entry (`FT` and `Q`).
    pub toc: AmrTocEntry,
    /// Starting bit offset of this frame's payload in the packet.
    bit_offset: usize,
    /// Exact frame payload length in bits.
    bit_len: usize,
}

impl AmrFrameView<'_> {
    /// Starting bit offset of this frame's payload in the packet.
    pub const fn bit_offset(&self) -> usize {
        self.bit_offset
    }

    /// Exact frame payload length in bits.
    pub const fn bit_len(&self) -> usize {
        self.bit_len
    }

    /// Copy this frame's MSB-aligned payload bits into `out`.
    ///
    /// Unused trailing bits in the last written byte are zeroed.
    /// Returns the exact payload length in bits (`self.bit_len()`).
    pub fn copy_payload(&self, out: &mut [u8]) -> Result<usize, Error> {
        let needed = self.bit_len.div_ceil(8);
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }
        out[..needed].fill(0);
        if self.bit_len > 0 {
            copy_bits(self.bytes, self.bit_offset, out, 0, self.bit_len);
        }
        Ok(self.bit_len)
    }
}

/// Iterator over frames inside a parsed [`AmrRtpPacket`].
#[derive(Debug, Clone)]
pub struct AmrFrameIter<'a> {
    packet: &'a AmrRtpPacket<'a>,
    index: usize,
}

impl<'a> Iterator for AmrFrameIter<'a> {
    type Item = AmrFrameView<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.packet.frame_count {
            return None;
        }
        let meta = self.packet.frames[self.index];
        self.index += 1;
        Some(AmrFrameView {
            bytes: self.packet.bytes,
            toc: meta.toc,
            bit_offset: meta.bit_offset as usize,
            bit_len: meta.bit_len as usize,
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.packet.frame_count - self.index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for AmrFrameIter<'_> {}

/// Pack 1 to [`MAX_AMR_FRAMES_PER_PACKET`] AMR-NB or AMR-WB frames into `out`.
///
/// Unused reserved bits and trailing padding bits in the final octet are zeroed.
/// Input frame slices must contain at least `ceil(bit_len / 8)` MSB-aligned bytes.
/// Returns the exact number of bytes written to `out`.
pub fn pack_amr_rtp(
    config: AmrRtpConfig,
    cmr: u8,
    frames: &[(AmrTocEntry, &[u8])],
    out: &mut [u8],
) -> Result<usize, Error> {
    config.validate()?;
    let codec = config.band.codec_id();
    if cmr > 15 {
        return Err(Error::InvalidConfig {
            arg: "cmr",
            reason: "must be in 0..=15",
        });
    }
    if frames.is_empty() {
        return Err(Error::InvalidPacket {
            codec,
            reason: "AMR packet requires at least one frame",
        });
    }
    if frames.len() > MAX_AMR_FRAMES_PER_PACKET {
        return Err(Error::InvalidPacket {
            codec,
            reason: "too many AMR frames in packet",
        });
    }

    let mut total_bits = match config.packing {
        AmrPackingMode::OctetAligned => (1 + frames.len()) * 8,
        AmrPackingMode::BandwidthEfficient => 4 + frames.len() * 6,
    };

    for (toc, payload) in frames {
        let bit_len = toc.frame_bits(config.band)?;
        let needed_bytes = bit_len.div_ceil(8);
        if payload.len() < needed_bytes {
            return Err(Error::InvalidPacket {
                codec,
                reason: "AMR frame payload shorter than FT bit length",
            });
        }
        let add_bits = match config.packing {
            AmrPackingMode::OctetAligned => needed_bytes * 8,
            AmrPackingMode::BandwidthEfficient => bit_len,
        };
        total_bits = total_bits
            .checked_add(add_bits)
            .ok_or(Error::InvalidPacket {
                codec,
                reason: "AMR packet length overflow",
            })?;
    }

    let total_bytes = total_bits.div_ceil(8);
    if out.len() < total_bytes {
        return Err(Error::BufferTooSmall {
            needed: total_bytes,
            provided: out.len(),
        });
    }

    out[..total_bytes].fill(0);

    match config.packing {
        AmrPackingMode::OctetAligned => {
            out[0] = cmr << 4;
            let last_idx = frames.len() - 1;
            for (i, (toc, _)) in frames.iter().enumerate() {
                let f_bit = if i < last_idx { 0x80u8 } else { 0 };
                let q_bit = if toc.quality_ok { 0x04u8 } else { 0 };
                out[1 + i] = f_bit | ((toc.ft & 0x0F) << 3) | q_bit;
            }
            let mut dst_byte = 1 + frames.len();
            for (toc, payload) in frames {
                let bit_len = toc.frame_bits(config.band)?;
                if bit_len > 0 {
                    copy_bits(payload, 0, out, dst_byte * 8, bit_len);
                }
                dst_byte += bit_len.div_ceil(8);
            }
        }
        AmrPackingMode::BandwidthEfficient => {
            write_bits_u8(out, 0, 4, cmr);
            let mut bit_pos = 4usize;
            let last_idx = frames.len() - 1;
            for (i, (toc, _)) in frames.iter().enumerate() {
                let f_bit = if i < last_idx { 0x20u8 } else { 0 };
                let q_bit = if toc.quality_ok { 0x01u8 } else { 0 };
                let entry = f_bit | ((toc.ft & 0x0F) << 1) | q_bit;
                write_bits_u8(out, bit_pos, 6, entry);
                bit_pos += 6;
            }
            for (toc, payload) in frames {
                let bit_len = toc.frame_bits(config.band)?;
                if bit_len > 0 {
                    copy_bits(payload, 0, out, bit_pos, bit_len);
                    bit_pos += bit_len;
                }
            }
        }
    }

    Ok(total_bytes)
}

#[inline]
fn read_bits_u8(buf: &[u8], bit_offset: usize, count: usize) -> u8 {
    debug_assert!((1..=8).contains(&count));
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    let mask = if count == 8 { 0xFF } else { (1u8 << count) - 1 };
    if bit_in_byte + count <= 8 {
        (buf[byte_idx] >> (8 - bit_in_byte - count)) & mask
    } else {
        let hi_bits = 8 - bit_in_byte;
        let lo_bits = count - hi_bits;
        let hi_mask = (1u8 << hi_bits) - 1;
        ((buf[byte_idx] & hi_mask) << lo_bits) | (buf[byte_idx + 1] >> (8 - lo_bits))
    }
}

#[inline]
fn write_bits_u8(buf: &mut [u8], bit_offset: usize, count: usize, value: u8) {
    debug_assert!((1..=8).contains(&count));
    let byte_idx = bit_offset >> 3;
    let bit_in_byte = bit_offset & 7;
    let mask = if count == 8 { 0xFF } else { (1u8 << count) - 1 };
    let v = value & mask;
    if bit_in_byte + count <= 8 {
        let shift = 8 - bit_in_byte - count;
        buf[byte_idx] |= v << shift;
    } else {
        let hi_bits = 8 - bit_in_byte;
        let lo_bits = count - hi_bits;
        buf[byte_idx] |= v >> lo_bits;
        buf[byte_idx + 1] |= v << (8 - lo_bits);
    }
}

fn copy_bits(
    src: &[u8],
    src_bit_offset: usize,
    dst: &mut [u8],
    dst_bit_offset: usize,
    bit_count: usize,
) {
    let full_bytes = bit_count / 8;
    let rem_bits = bit_count & 7;
    for i in 0..full_bytes {
        let b = read_bits_u8(src, src_bit_offset + i * 8, 8);
        write_bits_u8(dst, dst_bit_offset + i * 8, 8, b);
    }
    if rem_bits != 0 {
        let tail = read_bits_u8(src, src_bit_offset + full_bytes * 8, rem_bits);
        write_bits_u8(dst, dst_bit_offset + full_bytes * 8, rem_bits, tail);
    }
}

const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<AmrBand>();
    assert_send::<AmrPackingMode>();
    assert_send::<AmrRtpConfig>();
    assert_send::<AmrTocEntry>();
    assert_send::<AmrRtpPacket<'_>>();
    assert_send::<AmrFrameView<'_>>();
    assert_send::<AmrFrameIter<'_>>();
};
