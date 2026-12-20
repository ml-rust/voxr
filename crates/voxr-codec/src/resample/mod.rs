//! Exact-rational stateful streaming resampling for telephony sample rates.

mod stream;
mod tables;

pub use stream::{ResampleQuality, StreamingResampler};
