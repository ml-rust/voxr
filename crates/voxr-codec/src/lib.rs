//! Allocation-free packet-level VoIP audio codecs and exact-rational
//! streaming resampling.
//!
//! Compiles with `#![no_std]` when the default `std` feature is disabled.
//! All hot-path encode, decode, concealment, and resampling calls write into
//! caller-provided slices without heap allocation.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "cng")]
pub mod cng;
mod error;
#[cfg(feature = "g711")]
pub mod g711;
#[cfg(feature = "g722")]
pub mod g722;
#[cfg(feature = "resample-stream")]
pub mod resample;
#[cfg(feature = "rtp-framing")]
pub mod rtp;
mod sample;
mod traits;

pub use error::Error;
pub use sample::{f32_slice_to_i16, f32_to_i16, i16_slice_to_f32, i16_to_f32};
pub use traits::{CodecId, CodecInfo, DecodeOutput, EncodeOutput, PacketDecoder, PacketEncoder};
