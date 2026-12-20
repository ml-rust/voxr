//! RFC 4733 DTMF telephone-event 4-byte payload parser and encoder.

use crate::{CodecId, Error};

/// Parsed RFC 4733 section 2.3 telephone-event payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtmfEvent {
    /// Event code (`0..=9` digits, `10` = `*`, `11` = `#`, `12..=15` = `A..=D`).
    pub event: u8,
    /// End-of-event flag (`E`, bit 7 of byte 1).
    pub end: bool,
    /// Reserved flag (`R`, bit 6 of byte 1).
    pub reserved: bool,
    /// Signal power in `-dBm0` (`0..=63`).
    pub volume_dbm0: u8,
    /// Event duration in RTP timestamp ticks.
    pub duration_ticks: u16,
}

impl DtmfEvent {
    /// Parse a fixed 4-byte RFC 4733 telephone-event payload.
    #[inline]
    #[must_use]
    pub const fn parse(bytes: &[u8; 4]) -> Self {
        Self {
            event: bytes[0],
            end: (bytes[1] & 0x80) != 0,
            reserved: (bytes[1] & 0x40) != 0,
            volume_dbm0: bytes[1] & 0x3F,
            duration_ticks: u16::from_be_bytes([bytes[2], bytes[3]]),
        }
    }

    /// Parse an RFC 4733 telephone-event payload from a byte slice.
    ///
    /// Rejects any slice whose length is not exactly 4 bytes.
    pub fn parse_slice(bytes: &[u8]) -> Result<Self, Error> {
        let fixed: &[u8; 4] = bytes.try_into().map_err(|_| Error::InvalidPacket {
            codec: CodecId::TelephoneEvent,
            reason: "RFC 4733 DTMF payload must be exactly 4 bytes",
        })?;
        Ok(Self::parse(fixed))
    }

    /// Encode this event into a fixed 4-byte RFC 4733 payload buffer.
    ///
    /// Rejects `volume_dbm0 > 63` with [`Error::InvalidConfig`].
    pub fn encode(&self, out: &mut [u8; 4]) -> Result<(), Error> {
        if self.volume_dbm0 > 63 {
            return Err(Error::InvalidConfig {
                arg: "volume_dbm0",
                reason: "must be in 0..=63",
            });
        }
        let flags = (if self.end { 0x80u8 } else { 0 })
            | (if self.reserved { 0x40u8 } else { 0 })
            | self.volume_dbm0;
        let dur = self.duration_ticks.to_be_bytes();
        out[0] = self.event;
        out[1] = flags;
        out[2] = dur[0];
        out[3] = dur[1];
        Ok(())
    }

    /// Encode this event into a byte slice, returning `4` on success.
    ///
    /// Rejects `volume_dbm0 > 63` with [`Error::InvalidConfig`] and slices
    /// shorter than 4 bytes with [`Error::BufferTooSmall`].
    pub fn encode_slice(&self, out: &mut [u8]) -> Result<usize, Error> {
        if out.len() < 4 {
            return Err(Error::BufferTooSmall {
                needed: 4,
                provided: out.len(),
            });
        }
        let mut buf = [0u8; 4];
        self.encode(&mut buf)?;
        out[..4].copy_from_slice(&buf);
        Ok(4)
    }
}
