//! Packet-level IETF Opus codec (RFC 6716 / RFC 7587) built on `opus-rs`.
//!
//! Supports `8`, `12`, `16`, `24`, and `48` kHz PCM with a fixed `48` kHz RTP
//! timestamp clock, mono and stereo channels, in-band LBRR FEC, DTX, PLC, and
//! ToC framing inspection.

mod codec;
mod toc;

pub use codec::{OpusApplication, OpusBandwidth, OpusConfig, OpusDecoder, OpusEncoder, OpusSignal};
pub use toc::{OpusMode, OpusToc, opus_packet_has_lbrr};
