//! 3GPP TS 26.101 bit-reordering and RFC 4867 / `.amr` storage-format
//! framing for AMR-NB.
//!
//! Each serialized frame consists of a 1-byte header `0 | FT(4) | Q(1) | 00`
//! followed by MSB-aligned payload bytes.

use crate::amr_nb::tables::{
    BitFieldDesc, FRAME_SIZES_NB, NUM_FRAME_FIELDS, ORDER_MR59, ORDER_MR67, ORDER_MR74,
    ORDER_MR102, ORDER_MR122, ORDER_MR475, ORDER_MR515, ORDER_MR795,
};
use crate::{CodecId, Error};

/// Frame type value for AMR-NB comfort noise (SID, 39 bits / 5 payload bytes).
pub(crate) const FT_SID: u8 = 8;
/// Frame type value for AMR-NB `NO_DATA` (0 payload bytes).
pub(crate) const FT_NO_DATA: u8 = 15;
/// Maximum serialized AMR-NB frame size including the 1-byte frame header (`MR122`).
pub(crate) const MAX_FRAME_BYTES: usize = 32;

/// Return the 3GPP TS 26.101 bit-reordering table for speech mode `ft` (`0..=7`).
#[inline]
pub(crate) fn order_table(ft: u8) -> &'static [BitFieldDesc] {
    match ft {
        0 => ORDER_MR475,
        1 => ORDER_MR515,
        2 => ORDER_MR59,
        3 => ORDER_MR67,
        4 => ORDER_MR74,
        5 => ORDER_MR795,
        6 => ORDER_MR102,
        _ => ORDER_MR122,
    }
}

/// Return the payload byte count (excluding the 1-byte header) for frame type `ft`.
#[inline]
pub(crate) fn payload_len(ft: u8) -> Option<usize> {
    match ft {
        0..=8 => Some(FRAME_SIZES_NB[ft as usize]),
        FT_NO_DATA => Some(0),
        _ => None,
    }
}

/// Parsed AMR-NB frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    /// Frame type (`0..=7` speech, `8` SID, `15` `NO_DATA`).
    pub ft: u8,
    /// Frame quality indicator (`true` = good frame, `false` = bad frame).
    pub quality_ok: bool,
}

impl FrameHeader {
    /// Encode as a 1-byte RFC 4867 / `.amr` storage header `0 | FT(4) | Q(1) | 00`.
    #[inline]
    pub(crate) const fn to_byte(self) -> u8 {
        ((self.ft & 0x0F) << 3) | ((self.quality_ok as u8) << 2)
    }

    /// Decode a 1-byte RFC 4867 / `.amr` storage header.
    #[inline]
    pub(crate) const fn from_byte(byte: u8) -> Result<Self, Error> {
        let ft = (byte >> 3) & 0x0F;
        let quality_ok = (byte & 0x04) != 0;
        if ft <= FT_SID || ft == FT_NO_DATA {
            Ok(Self { ft, quality_ok })
        } else {
            Err(Error::InvalidPacket {
                codec: CodecId::AmrNb,
                reason: "reserved AMR-NB frame type",
            })
        }
    }
}

/// Unpacked parameter fields for one AMR-NB speech frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnpackedFrame {
    /// Raw field values indexed by `BitFieldDesc::field_idx`.
    /// - `0..=4`: `lsf[0..5]`
    /// - `5 + sf * 13 + 0`: `p_lag`
    /// - `5 + sf * 13 + 1`: `p_gain`
    /// - `5 + sf * 13 + 2`: `fixed_gain`
    /// - `5 + sf * 13 + 3..13`: `pulses[0..10]`
    pub fields: [u16; NUM_FRAME_FIELDS],
}

impl Default for UnpackedFrame {
    fn default() -> Self {
        Self {
            fields: [0u16; NUM_FRAME_FIELDS],
        }
    }
}

impl UnpackedFrame {
    #[inline]
    pub(crate) fn lsf(&self, idx: usize) -> u16 {
        self.fields[idx]
    }

    #[inline]
    pub(crate) fn set_lsf(&mut self, idx: usize, val: u16) {
        self.fields[idx] = val;
    }

    #[inline]
    pub(crate) fn p_lag(&self, sf: usize) -> u16 {
        self.fields[5 + sf * 13]
    }

    #[inline]
    pub(crate) fn set_p_lag(&mut self, sf: usize, val: u16) {
        self.fields[5 + sf * 13] = val;
    }

    #[inline]
    pub(crate) fn p_gain(&self, sf: usize) -> u16 {
        self.fields[5 + sf * 13 + 1]
    }

    #[inline]
    pub(crate) fn set_p_gain(&mut self, sf: usize, val: u16) {
        self.fields[5 + sf * 13 + 1] = val;
    }

    #[inline]
    pub(crate) fn fixed_gain(&self, sf: usize) -> u16 {
        self.fields[5 + sf * 13 + 2]
    }

    #[inline]
    pub(crate) fn set_fixed_gain(&mut self, sf: usize, val: u16) {
        self.fields[5 + sf * 13 + 2] = val;
    }

    #[inline]
    pub(crate) fn pulse(&self, sf: usize, idx: usize) -> u16 {
        self.fields[5 + sf * 13 + 3 + idx]
    }

    #[inline]
    pub(crate) fn set_pulse(&mut self, sf: usize, idx: usize, val: u16) {
        self.fields[5 + sf * 13 + 3 + idx] = val;
    }
}

/// Unpacked AMR-NB SID frame (frame type 8, 39 bits / 5 payload bytes).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SidParams {
    /// 3-bit reference vector index for LSF split VQ.
    pub lsf_ref: u8,
    /// 8-bit LSF subvector 0 index.
    pub lsf0: u16,
    /// 9-bit LSF subvector 1 index.
    pub lsf1: u16,
    /// 9-bit LSF subvector 2 index.
    pub lsf2: u16,
    /// 1-bit SID Type Indicator (`0` = SID_FIRST, `1` = SID_UPDATE).
    pub is_update: bool,
    /// 3-bit active mode indication (`0..=7`).
    pub mode_ind: u8,
    /// 6-bit logarithmic frame energy index (`0..=63`).
    pub log_en: u8,
}

/// Pack an AMR-NB speech frame (`ft` in `0..=7`) into `out` (header + payload).
pub(crate) fn pack_speech_frame(
    ft: u8,
    frame: &UnpackedFrame,
    out: &mut [u8],
) -> Result<usize, Error> {
    if ft > 7 {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            reason: "invalid speech frame type",
        });
    }
    let plen = payload_len(ft).ok_or(Error::InvalidConfig {
        arg: "mode",
        reason: "invalid AMR-NB speech mode",
    })?;
    let total = 1 + plen;
    if out.len() < total {
        return Err(Error::BufferTooSmall {
            needed: total,
            provided: out.len(),
        });
    }

    out[0] = FrameHeader {
        ft,
        quality_ok: true,
    }
    .to_byte();
    let payload = &mut out[1..total];
    payload.fill(0);

    for desc in order_table(ft) {
        let val = frame.fields[desc.field_idx as usize];
        let nb = desc.num_bits as usize;
        for (i, &pos) in desc.positions.iter().enumerate() {
            let bit_shift = nb - 1 - i;
            let bit = ((val >> bit_shift) & 1) as u8;
            if bit != 0 {
                let p = pos as usize;
                let byte_idx = p >> 3;
                if byte_idx < payload.len() {
                    payload[byte_idx] |= 1u8 << (p & 7);
                }
            }
        }
    }

    Ok(total)
}

/// Unpack an AMR-NB speech payload (`ft` in `0..=7`) into [`UnpackedFrame`].
pub(crate) fn unpack_speech_payload(ft: u8, payload: &[u8]) -> Result<UnpackedFrame, Error> {
    if ft > 7 {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            reason: "invalid speech frame type",
        });
    }
    let plen = payload_len(ft).ok_or(Error::InvalidPacket {
        codec: CodecId::AmrNb,
        reason: "invalid AMR-NB speech frame type",
    })?;
    if payload.len() != plen {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            reason: "AMR-NB payload length does not match frame type",
        });
    }

    let mut frame = UnpackedFrame::default();
    for desc in order_table(ft) {
        let mut val = 0u16;
        for &pos in desc.positions {
            let p = pos as usize;
            let byte_idx = p >> 3;
            let bit = if byte_idx < payload.len() {
                (payload[byte_idx] >> (p & 7)) & 1
            } else {
                0
            };
            val = (val << 1) | (bit as u16);
        }
        frame.fields[desc.field_idx as usize] = val;
    }

    Ok(frame)
}

/// Pack a Mode 8 SID frame (39 bits -> 5 payload bytes + 1 header byte).
pub(crate) fn pack_sid_frame(sid: &SidParams, out: &mut [u8]) -> Result<usize, Error> {
    const TOTAL: usize = 6;
    if out.len() < TOTAL {
        return Err(Error::BufferTooSmall {
            needed: TOTAL,
            provided: out.len(),
        });
    }
    out[0] = FrameHeader {
        ft: FT_SID,
        quality_ok: true,
    }
    .to_byte();
    let payload = &mut out[1..TOTAL];
    payload.fill(0);

    // 3GPP TS 26.101 SID_UPDATE / SID_FIRST layout (39 bits, MSB-first; bit 39 = 0):
    //   bits  0..3 : LSF ref (3)
    //   bits  3..11: LSF subvector 0 (8)
    //   bits 11..20: LSF subvector 1 (9)
    //   bits 20..29: LSF subvector 2 (9)
    //   bits 29..35: log energy (6)
    //   bit  35    : STI (0 = SID_FIRST, 1 = SID_UPDATE)
    //   bits 36..39: mode indication (3)
    //   bit  39    : padding (0)
    let mut bit_pos = 0usize;
    let mut push = |val: u16, nbits: usize| {
        for i in (0..nbits).rev() {
            if ((val >> i) & 1) != 0 {
                let byte_idx = bit_pos >> 3;
                if byte_idx < payload.len() {
                    payload[byte_idx] |= 1u8 << (7 - (bit_pos & 7));
                }
            }
            bit_pos += 1;
        }
    };
    push(sid.lsf_ref as u16, 3);
    push(sid.lsf0 & 0xFF, 8);
    push(sid.lsf1, 9);
    push(sid.lsf2, 9);
    push(sid.log_en as u16, 6);
    push(u16::from(sid.is_update), 1);
    push((sid.mode_ind & 0x07) as u16, 3);
    Ok(TOTAL)
}

/// Unpack a Mode 8 SID payload (5 bytes).
pub(crate) fn unpack_sid_payload(payload: &[u8]) -> Result<SidParams, Error> {
    if payload.len() != FRAME_SIZES_NB[FT_SID as usize] {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrNb,
            reason: "AMR-NB SID payload must be 5 bytes",
        });
    }
    let mut bit_pos = 0usize;
    let mut pull = |nbits: usize| -> u16 {
        let mut val = 0u16;
        for _ in 0..nbits {
            let byte_idx = bit_pos >> 3;
            let bit = if byte_idx < payload.len() {
                (payload[byte_idx] >> (7 - (bit_pos & 7))) & 1
            } else {
                0
            };
            val = (val << 1) | (bit as u16);
            bit_pos += 1;
        }
        val
    };
    Ok(SidParams {
        lsf_ref: pull(3) as u8,
        lsf0: pull(8),
        lsf1: pull(9),
        lsf2: pull(9),
        log_en: pull(6) as u8,
        is_update: pull(1) != 0,
        mode_ind: (pull(3) & 0x07) as u8,
    })
}

/// Pack a Mode 15 `NO_DATA` frame (1 header byte, 0 payload bytes).
pub(crate) fn pack_no_data_frame(out: &mut [u8]) -> Result<usize, Error> {
    if out.is_empty() {
        return Err(Error::BufferTooSmall {
            needed: 1,
            provided: 0,
        });
    }
    out[0] = FrameHeader {
        ft: FT_NO_DATA,
        quality_ok: true,
    }
    .to_byte();
    Ok(1)
}
