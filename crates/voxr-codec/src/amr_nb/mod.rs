//! 3GPP TS 26.071 / TS 26.090–26.093 AMR-NB narrowband speech encoder and
//! decoder (8 kHz audio, 8 kHz RTP clock, dynamic payload type) with all 8
//! speech modes (`MR475`..`MR122`), Mode 8 SID/DTX comfort noise, Mode 15
//! `NO_DATA`, and bad-frame concealment.

mod bitstream;
mod codec;
mod decoder;
mod encoder;
mod lsp;
mod tables;

pub use codec::{AmrNbConfig, AmrNbDecoder, AmrNbEncoder, AmrNbMode};
