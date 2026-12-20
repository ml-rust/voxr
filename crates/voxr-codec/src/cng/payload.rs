//! RFC 3389 comfort noise (`CN`) payload representation, parser, and encoder.

use crate::{CodecId, Error};

/// Maximum number of reflection coefficients carried in an RFC 3389 CN payload.
pub const MAX_CN_ORDER: usize = 12;

/// Maximum encoded RFC 3389 CN payload length in bytes (1 level byte + 12 RC bytes).
pub const MAX_CN_BYTES: usize = 1 + MAX_CN_ORDER;

/// Stability clamp applied to every decoded reflection coefficient before
/// Levinson-Durbin step-up.
pub(crate) const MAX_RC: f32 = 0.995;

/// Parsed RFC 3389 comfort noise payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CnPayload {
    /// Noise level in `-dBov` (`0..=127`; `0` is full scale, `127` is lowest).
    pub noise_level_dbov: u8,
    /// Clamped reflection coefficients `k_1..=k_order` in `[-0.995, 0.995]`.
    pub reflection_coeffs: [f32; MAX_CN_ORDER],
    /// Number of active reflection coefficients (`0..=12`).
    pub order: usize,
}

impl Default for CnPayload {
    fn default() -> Self {
        Self {
            noise_level_dbov: 127,
            reflection_coeffs: [0.0; MAX_CN_ORDER],
            order: 0,
        }
    }
}

impl CnPayload {
    /// Parse an RFC 3389 CN payload from `bytes`.
    ///
    /// Rejects empty slices and slices longer than 13 bytes with
    /// [`Error::InvalidPacket`]. Per RFC 3389 section 3.1, bit 7 of the noise
    /// level byte is reserved and masked off on receive. Every decoded
    /// reflection coefficient is clamped to `[-0.995, 0.995]` for filter
    /// stability.
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.is_empty() {
            return Err(Error::InvalidPacket {
                codec: CodecId::Pcmu,
                reason: "RFC 3389 CN payload is empty",
            });
        }
        if bytes.len() > MAX_CN_BYTES {
            return Err(Error::InvalidPacket {
                codec: CodecId::Pcmu,
                reason: "RFC 3389 CN payload exceeds 13 bytes",
            });
        }

        let noise_level_dbov = bytes[0] & 0x7F;
        let order = bytes.len() - 1;
        let mut reflection_coeffs = [0.0_f32; MAX_CN_ORDER];
        for (dst, &b) in reflection_coeffs[..order].iter_mut().zip(bytes[1..].iter()) {
            let decoded = (b as i8) as f32 / 127.0;
            *dst = decoded.clamp(-MAX_RC, MAX_RC);
        }

        Ok(Self {
            noise_level_dbov,
            reflection_coeffs,
            order,
        })
    }

    /// Encode this CN payload into `out`, returning the bytes written (`1..=13`).
    ///
    /// Validates `noise_level_dbov <= 127` and `order <= 12`.
    pub fn encode(&self, out: &mut [u8]) -> Result<usize, Error> {
        if self.noise_level_dbov > 127 {
            return Err(Error::InvalidConfig {
                arg: "noise_level_dbov",
                reason: "must be in 0..=127",
            });
        }
        if self.order > MAX_CN_ORDER {
            return Err(Error::InvalidConfig {
                arg: "order",
                reason: "must be in 0..=12",
            });
        }
        let needed = 1 + self.order;
        if out.len() < needed {
            return Err(Error::BufferTooSmall {
                needed,
                provided: out.len(),
            });
        }

        out[0] = self.noise_level_dbov & 0x7F;
        for (dst, &k) in out[1..needed]
            .iter_mut()
            .zip(self.reflection_coeffs[..self.order].iter())
        {
            let clamped = if k.is_finite() {
                k.clamp(-MAX_RC, MAX_RC)
            } else {
                0.0
            };
            *dst = round_to_i8(clamped * 127.0) as u8;
        }
        Ok(needed)
    }
}

#[inline]
fn round_to_i8(x: f32) -> i8 {
    let clamped = x.clamp(-127.0, 127.0);
    let rounded = if clamped >= 0.0 {
        clamped + 0.5
    } else {
        clamped - 0.5
    };
    rounded as i8
}
