//! Allocation-free packet-level VoIP audio codecs and exact-rational
//! streaming resampling.
//!
//! Compiles with `#![no_std]` when the default `std` feature is disabled.
//! All hot-path encode, decode, concealment, and resampling calls write into
//! caller-provided slices without heap allocation.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "amr-nb")]
pub mod amr_nb;
#[cfg(feature = "amr-wb")]
pub mod amr_wb;
#[cfg(feature = "cng")]
pub mod cng;
mod error;
#[cfg(any(feature = "g729", feature = "amr-nb", feature = "amr-wb"))]
pub mod fixed_ops;
#[cfg(feature = "g711")]
pub mod g711;
#[cfg(feature = "g722")]
pub mod g722;
#[cfg(feature = "g729")]
pub mod g729;
#[cfg(feature = "opus")]
pub mod opus;
#[cfg(feature = "resample-stream")]
pub mod resample;
#[cfg(feature = "rtp-framing")]
pub mod rtp;
mod sample;
mod traits;

#[cfg(feature = "amr-nb")]
pub use amr_nb::{AmrNbConfig, AmrNbDecoder, AmrNbEncoder, AmrNbMode};
#[cfg(feature = "amr-wb")]
pub use amr_wb::{AmrWbConfig, AmrWbDecoder, AmrWbEncoder, AmrWbMode};
pub use error::Error;
#[cfg(feature = "g729")]
pub use g729::{G729Config, G729Decoder, G729Encoder, G729FrameParams, G729SidParams};
#[cfg(feature = "opus")]
pub use opus::{
    OpusApplication, OpusBandwidth, OpusConfig, OpusDecoder, OpusEncoder, OpusMode, OpusSignal,
    OpusToc, opus_packet_has_lbrr,
};
#[cfg(feature = "rtp-framing")]
pub use rtp::{
    AmrBand, AmrFrameIter, AmrFrameView, AmrPackingMode, AmrRtpConfig, AmrRtpPacket, AmrTocEntry,
    MAX_AMR_FRAMES_PER_PACKET, pack_amr_rtp,
};
pub use sample::{f32_slice_to_i16, f32_to_i16, i16_slice_to_f32, i16_to_f32};
pub use traits::{CodecId, CodecInfo, DecodeOutput, EncodeOutput, PacketDecoder, PacketEncoder};
