//! 3GPP TS 26.171 / TS 26.190–26.193 AMR-WB (G.722.2) wideband speech
//! encoder and decoder (16 kHz audio, 16 kHz RTP clock, dynamic payload type)
//! with all 9 speech modes (`WB660`..`WB2385`), Mode 9 SID/DTX comfort noise,
//! Mode 14 `SPEECH_LOST`, Mode 15 `NO_DATA`, and bad-frame concealment.

mod bitstream;
mod codec;
mod decoder;
mod encoder;
mod isf;
mod resample_wb;
mod tables;

pub use codec::{AmrWbConfig, AmrWbDecoder, AmrWbEncoder, AmrWbMode};
