//! RTP payload framing helpers for telephone events, AMR audio, and VoIP signaling.

mod amr;
mod dtmf;

pub use amr::{
    AmrBand, AmrFrameIter, AmrFrameView, AmrPackingMode, AmrRtpConfig, AmrRtpPacket, AmrTocEntry,
    MAX_AMR_FRAMES_PER_PACKET, pack_amr_rtp,
};
pub use dtmf::DtmfEvent;
