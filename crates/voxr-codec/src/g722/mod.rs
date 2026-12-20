//! ITU-T G.722 sub-band ADPCM wideband codec (16 kHz audio, 8 kHz RTP clock)
//! with 24-tap QMF filterbanks and Appendix III packet-loss concealment.

mod adpcm;
mod codec;
mod plc;
mod tables;

pub use adpcm::G722Mode;
pub use codec::{G722Config, G722Decoder, G722Encoder};
