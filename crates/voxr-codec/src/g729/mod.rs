//! ITU-T G.729A/AB CS-ACELP narrowband speech encoder and decoder (8 kHz audio,
//! 8 kHz RTP clock, static PT 18) with Annex B SID/DTX comfort noise and
//! bad-frame concealment.

mod bitstream;
mod codec;
mod decoder;
mod encoder;
mod lpc;
mod lsp;
mod tables;

pub use bitstream::{G729FrameParams, G729SidParams};
pub use codec::{G729Config, G729Decoder, G729Encoder};
