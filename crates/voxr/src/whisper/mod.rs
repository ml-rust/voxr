//! Whisper as a product pipeline: the checkpoint's weights from boostr plus
//! the tokenizer and decoding constraints that make it transcribe.
//!
//! [`bundle`] loads and holds the pieces; [`transcribe`] runs the front end,
//! encoder, greedy decode and detokenizer in one call.

pub mod bundle;
pub mod dtw;
#[cfg(feature = "wgpu")]
pub mod runtime;
pub mod transcribe;
pub mod words;

pub use boostr::model::audio::WhisperClient;
pub use bundle::{WhisperBundle, WhisperGenerationConfig};
#[cfg(feature = "wgpu")]
pub use runtime::WhisperBackend;
pub use transcribe::{TranscribeOptions, Transcription};
pub use words::WordTiming;
