//! Pure-Rust lossless RFC 9639 FLAC encoder (`.flac`).
//!
//! Always compiled alongside [`wav`](crate::wav) with no extra dependencies.
//! [`encode`] writes signed 16-bit PCM streams using fixed-blocksize framing,
//! stereo mid-side decorrelation, `CONSTANT` / `FIXED` (with Rice and Rice2
//! residual coding) / `VERBATIM` subframe selection, CRC-8/CRC-16 checksums,
//! and an RFC 1321 MD5 digest in `STREAMINFO`.

mod bitwriter;
mod crc;
pub mod encode;

pub use encode::{
    encode_flac_pcm16, encode_flac_pcm16_multichannel, encode_flac_pcm16_values,
    encode_flac_pcm16_values_multichannel,
};
