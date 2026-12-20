//! Lock-free real-time audio primitives.
//!
//! The core bounded single-producer/single-consumer sample ring buffer, atomic
//! hardware playback clock with overflow-safe Q16 rate scaling, and
//! pre-allocated multi-stream mixer are zero-`unsafe`. When the optional
//! `audio-out` feature is enabled, OS audio FFI `unsafe` is isolated inside
//! `alsa_sink`.

mod clock;
mod mixer;
mod ring;

#[cfg(all(feature = "audio-out", target_os = "linux"))]
mod alsa_sink;
#[cfg(feature = "audio-out")]
mod audio_out;

#[cfg(all(feature = "audio-out", target_os = "linux"))]
pub use alsa_sink::AlsaSink;
#[cfg(feature = "audio-out")]
pub use audio_out::{
    AudioOutBackendKind, AudioOutConfig, AudioOutProbe, AudioOutSink, AudioPlaybackPump,
    MAX_BUFFER_FRAMES, MAX_CHANNELS, MAX_SAMPLE_RATE, MIN_BUFFER_FRAMES, MIN_CHANNELS,
    MIN_SAMPLE_RATE, MemoryAudioCapture, MemoryAudioSink, probe_audio_out_backend,
};
pub use clock::{AudioHardwareClock, Q16_ONE};
pub use mixer::{AudioMixer, StreamId};
pub use ring::{AudioRingConsumer, AudioRingProducer, audio_ring};
