//! Ogg/Opus (`.opus`) file encoding built on `voxr_codec::opus`.
//!
//! Writes RFC 3533 Ogg streams carrying RFC 7845 `OpusHead` and `OpusTags`
//! headers with exact pre-skip and end-of-stream granule trimming.

mod encode;
mod ogg;

pub use encode::{
    OpusFileOptions, encode_opus, encode_opus_multichannel, encode_opus_with_options,
};
pub use ogg::build_opus_head;
