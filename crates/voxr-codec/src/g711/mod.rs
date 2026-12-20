//! ITU-T G.711 A-law (`PCMA`) and mu-law (`PCMU`) packet codecs with
//! ITU-T G.711 Appendix I packet-loss concealment.

mod codec;
mod plc;
mod tables;

pub use codec::{G711Config, PcmaDecoder, PcmaEncoder, PcmuDecoder, PcmuEncoder};
pub use tables::{
    ALAW_TO_PCM16, ULAW_TO_PCM16, alaw_to_linear, linear_to_alaw, linear_to_ulaw, ulaw_to_linear,
};
