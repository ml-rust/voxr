//! Ogg/Opus (`.opus`) file encoding and container muxing built on `voxr_codec::opus`.
//!
//! Writes RFC 3533 Ogg streams carrying RFC 7845 `OpusHead` and `OpusTags`
//! headers with exact pre-skip and end-of-stream granule trimming. With the
//! `mux-opus` feature enabled, also muxes Opus streams into WebM, Matroska
//! (`.mkv`), and MP4 containers via `containr`.

mod encode;
#[cfg(feature = "mux-opus")]
mod mux;
mod ogg;

pub use encode::{
    OpusFileOptions, encode_opus, encode_opus_multichannel, encode_opus_with_options,
};
#[cfg(feature = "mux-opus")]
pub use mux::{encode_mkv_opus, encode_mp4_opus, encode_webm_opus};
pub use ogg::build_opus_head;
