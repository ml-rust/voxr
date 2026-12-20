//! Lock-free, zero-`unsafe` real-time audio primitives.
//!
//! Provides a bounded single-producer/single-consumer sample ring buffer,
//! an atomic hardware playback clock with overflow-safe Q16 rate scaling,
//! and a pre-allocated multi-stream mixer.

mod clock;
mod mixer;
mod ring;

pub use clock::{AudioHardwareClock, Q16_ONE};
pub use mixer::{AudioMixer, StreamId};
pub use ring::{AudioRingConsumer, AudioRingProducer, audio_ring};
