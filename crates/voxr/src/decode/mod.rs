//! Compressed-audio and telephony decoding: WAV, AIFF, CAF, FLAC, MP3,
//! MP2, OGG/Vorbis, AAC and ALAC in MP4/M4A/MOV, Opus or Vorbis in WebM/MKV/OGG, video
//! files' audio tracks included, plus AMR-NB (`.amr`), AMR-WB (`.awb`),
//! G.722 (`.g722`), and G.729 (`.g729`) when their `codec-*` features are
//! enabled. Each container file decodes as ffmpeg decodes it: encoder
//! priming and padding trimmed.
//!
//! [`AudioReader`] reads the container files piece by piece and seeks in them,
//! for players and long recordings.

mod api;
mod cut_short;
mod frames;
mod layout;
mod opus;
mod packet;
mod part;
mod reader;
mod stream;
mod telephony;
mod trims;

pub use api::{
    decode_audio, decode_audio_file_mono_at, decode_audio_like_ffmpeg, decode_audio_mono_at,
    extension_hint,
};
pub use packet::{AudioPacketCodec, AudioPacketConfig, AudioPacketDecoder, DecodedAudioPacket};
pub use reader::{AudioReader, AudioReaderOptions};
