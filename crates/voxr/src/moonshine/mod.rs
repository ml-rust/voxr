//! Moonshine v2 Streaming speech recognition pipeline.
//!
//! [`bundle`] loads checkpoint weights and tokenizer; [`transcribe`] provides
//! single-shot and streaming transcription.

pub mod bundle;
pub mod transcribe;

pub use boostr::model::audio::moonshine::MoonshineClient;
pub use bundle::MoonshineBundle;
pub use transcribe::MoonshineStream;
