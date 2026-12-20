//! 3GPP TS 26.201 bit-reordering and RFC 4867 / `.awb` storage-format
//! framing for AMR-WB.
//!
//! Each serialized frame consists of a 1-byte header `0 | FT(4) | Q(1) | 00`
//! followed by MSB-aligned payload bytes.

use crate::amr_wb::tables::{
    BitFieldDesc, FRAME_SIZES_WB, NUM_FRAME_FIELDS, ORDER_WB660, ORDER_WB885, ORDER_WB1265,
    ORDER_WB1425, ORDER_WB1585, ORDER_WB1825, ORDER_WB1985, ORDER_WB2305, ORDER_WB2385,
};
use crate::{CodecId, Error};

/// Frame type value for AMR-WB comfort noise (SID, 40 bits / 5 payload bytes).
pub(crate) const FT_SID: u8 = 9;
/// Frame type value for AMR-WB `SPEECH_LOST` (0 payload bytes).
pub(crate) const FT_SPEECH_LOST: u8 = 14;
/// Frame type value for AMR-WB `NO_DATA` (0 payload bytes).
pub(crate) const FT_NO_DATA: u8 = 15;
/// Maximum serialized AMR-WB frame size including the 1-byte frame header (`WB2385`).
pub(crate) const MAX_FRAME_BYTES: usize = 61;

/// Return the 3GPP TS 26.201 bit-reordering table for speech mode `ft` (`0..=8`).
#[inline]
pub(crate) fn order_table(ft: u8) -> &'static [BitFieldDesc] {
    match ft {
        0 => ORDER_WB660,
        1 => ORDER_WB885,
        2 => ORDER_WB1265,
        3 => ORDER_WB1425,
        4 => ORDER_WB1585,
        5 => ORDER_WB1825,
        6 => ORDER_WB1985,
        7 => ORDER_WB2305,
        _ => ORDER_WB2385,
    }
}

/// Return the payload byte count (excluding the 1-byte header) for frame type `ft`.
#[inline]
pub(crate) fn payload_len(ft: u8) -> Option<usize> {
    match ft {
        0..=9 => Some(FRAME_SIZES_WB[ft as usize]),
        FT_SPEECH_LOST | FT_NO_DATA => Some(0),
        _ => None,
    }
}

/// Parsed AMR-WB frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameHeader {
    /// Frame type (`0..=8` speech, `9` SID, `14` `SPEECH_LOST`, `15` `NO_DATA`).
    pub ft: u8,
    /// Frame quality indicator (`true` = good frame, `false` = bad frame).
    pub quality_ok: bool,
}

impl FrameHeader {
    /// Encode as a 1-byte RFC 4867 / `.awb` storage header `0 | FT(4) | Q(1) | 00`.
    #[inline]
    pub(crate) const fn to_byte(self) -> u8 {
        ((self.ft & 0x0F) << 3) | ((self.quality_ok as u8) << 2)
    }

    /// Decode a 1-byte RFC 4867 / `.awb` storage header.
    #[inline]
    pub(crate) const fn from_byte(byte: u8) -> Result<Self, Error> {
        let ft = (byte >> 3) & 0x0F;
        let quality_ok = (byte & 0x04) != 0;
        if ft <= FT_SID || ft == FT_SPEECH_LOST || ft == FT_NO_DATA {
            Ok(Self { ft, quality_ok })
        } else {
            Err(Error::InvalidPacket {
                codec: CodecId::AmrWb,
                reason: "reserved AMR-WB frame type",
            })
        }
    }
}

/// Unpacked parameter fields for one AMR-WB speech frame.
///
/// Field slot layout:
/// - `0`: `vad`
/// - `1..=7`: `isp_id[0..7]`
/// - `8 + sf * 12 + 0`: `adap`
/// - `8 + sf * 12 + 1`: `ltp`
/// - `8 + sf * 12 + 2`: `vq_gain`
/// - `8 + sf * 12 + 3`: `hb_gain`
/// - `8 + sf * 12 + 4..=7`: `pul_ih[0..4]`
/// - `8 + sf * 12 + 8..=11`: `pul_il[0..4]`
#[derive(Debug, Clone, Copy)]
pub(crate) struct UnpackedFrame {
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
    pub(crate) fn set_vad(&mut self, val: u16) {
        self.fields[0] = val & 1;
    }

    #[inline]
    pub(crate) fn isp_id(&self, idx: usize) -> u16 {
        self.fields[1 + idx]
    }

    #[inline]
    pub(crate) fn set_isp_id(&mut self, idx: usize, val: u16) {
        self.fields[1 + idx] = val;
    }

    #[inline]
    pub(crate) fn adap(&self, sf: usize) -> u16 {
        self.fields[8 + sf * 12]
    }

    #[inline]
    pub(crate) fn set_adap(&mut self, sf: usize, val: u16) {
        self.fields[8 + sf * 12] = val;
    }

    #[inline]
    pub(crate) fn ltp(&self, sf: usize) -> u16 {
        self.fields[8 + sf * 12 + 1]
    }

    #[inline]
    pub(crate) fn set_ltp(&mut self, sf: usize, val: u16) {
        self.fields[8 + sf * 12 + 1] = val;
    }

    #[inline]
    pub(crate) fn vq_gain(&self, sf: usize) -> u16 {
        self.fields[8 + sf * 12 + 2]
    }

    #[inline]
    pub(crate) fn set_vq_gain(&mut self, sf: usize, val: u16) {
        self.fields[8 + sf * 12 + 2] = val;
    }

    #[inline]
    pub(crate) fn hb_gain(&self, sf: usize) -> u16 {
        self.fields[8 + sf * 12 + 3]
    }

    #[inline]
    pub(crate) fn set_hb_gain(&mut self, sf: usize, val: u16) {
        self.fields[8 + sf * 12 + 3] = val;
    }

    #[inline]
    pub(crate) fn pul_ih(&self, sf: usize, track: usize) -> u16 {
        self.fields[8 + sf * 12 + 4 + track]
    }

    #[inline]
    pub(crate) fn set_pul_ih(&mut self, sf: usize, track: usize, val: u16) {
        self.fields[8 + sf * 12 + 4 + track] = val;
    }

    #[inline]
    pub(crate) fn pul_il(&self, sf: usize, track: usize) -> u16 {
        self.fields[8 + sf * 12 + 8 + track]
    }

    #[inline]
    pub(crate) fn set_pul_il(&mut self, sf: usize, track: usize, val: u16) {
        self.fields[8 + sf * 12 + 8 + track] = val;
    }
}

/// Unpacked AMR-WB SID frame (frame type 9, 40 bits / 5 payload bytes).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SidParams {
    /// 5-stage ISF comfort-noise VQ indices (6, 6, 6, 5, 5 bits = 28 bits).
    pub isf_idx: [u8; 5],
    /// 6-bit logarithmic frame energy index (`0..=63`).
    pub log_en: u8,
    /// 1-bit dithering flag.
    pub dither: bool,
    /// 1-bit SID Type Indicator (`0` = SID_FIRST, `1` = SID_UPDATE).
    pub is_update: bool,
    /// 4-bit active mode indication (`0..=8`).
    pub mode_ind: u8,
}

/// Pack an AMR-WB speech frame (`ft` in `0..=8`) into `out` (header + payload).
pub(crate) fn pack_speech_frame(
    ft: u8,
    frame: &UnpackedFrame,
    out: &mut [u8],
) -> Result<usize, Error> {
    if ft > 8 {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            reason: "invalid AMR-WB speech frame type",
        });
    }
    let plen = payload_len(ft).ok_or(Error::InvalidConfig {
        arg: "mode",
        reason: "invalid AMR-WB speech mode",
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

/// Unpack an AMR-WB speech payload (`ft` in `0..=8`) into [`UnpackedFrame`].
pub(crate) fn unpack_speech_payload(ft: u8, payload: &[u8]) -> Result<UnpackedFrame, Error> {
    if ft > 8 {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            reason: "invalid AMR-WB speech frame type",
        });
    }
    let plen = payload_len(ft).ok_or(Error::InvalidPacket {
        codec: CodecId::AmrWb,
        reason: "invalid AMR-WB speech frame type",
    })?;
    if payload.len() != plen {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            reason: "AMR-WB payload length does not match frame type",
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

/// Pack a Mode 9 SID frame (40 bits -> 5 payload bytes + 1 header byte).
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

    // 3GPP TS 26.201 SID layout (40 bits, MSB-first):
    //   bits  0..6 : isf_idx[0] (6)
    //   bits  6..12: isf_idx[1] (6)
    //   bits 12..18: isf_idx[2] (6)
    //   bits 18..23: isf_idx[3] (5)
    //   bits 23..28: isf_idx[4] (5)
    //   bits 28..34: log_en (6)
    //   bit  34    : dither flag (1)
    //   bit  35    : STI (0 = SID_FIRST, 1 = SID_UPDATE)
    //   bits 36..40: mode indication (4)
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
    push(sid.isf_idx[0] as u16, 6);
    push(sid.isf_idx[1] as u16, 6);
    push(sid.isf_idx[2] as u16, 6);
    push(sid.isf_idx[3] as u16, 5);
    push(sid.isf_idx[4] as u16, 5);
    push(sid.log_en as u16, 6);
    push(u16::from(sid.dither), 1);
    push(u16::from(sid.is_update), 1);
    push((sid.mode_ind & 0x0F) as u16, 4);
    Ok(TOTAL)
}

/// Unpack a Mode 9 SID payload (5 bytes).
pub(crate) fn unpack_sid_payload(payload: &[u8]) -> Result<SidParams, Error> {
    if payload.len() != FRAME_SIZES_WB[FT_SID as usize] {
        return Err(Error::InvalidPacket {
            codec: CodecId::AmrWb,
            reason: "AMR-WB SID payload must be 5 bytes",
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
        isf_idx: [
            pull(6) as u8,
            pull(6) as u8,
            pull(6) as u8,
            pull(5) as u8,
            pull(5) as u8,
        ],
        log_en: pull(6) as u8,
        dither: pull(1) != 0,
        is_update: pull(1) != 0,
        mode_ind: (pull(4) & 0x0F) as u8,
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
