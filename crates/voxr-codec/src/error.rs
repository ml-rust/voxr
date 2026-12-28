//! Error types for packet codecs and streaming resampling.

use core::fmt;

use crate::CodecId;

/// Errors returned by codec encoders, decoders, parsers, and resamplers.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A config parameter is invalid or unsupported.
    InvalidConfig {
        /// Argument name.
        arg: &'static str,
        /// Why the value is invalid.
        reason: &'static str,
    },
    /// An input or requested frame length violates codec framing rules.
    InvalidFrameSize {
        /// Expected multiple or valid range.
        expected_multiple_or_range: &'static str,
        /// Supplied sample count.
        got: usize,
    },
    /// Caller-provided output buffer is smaller than required.
    BufferTooSmall {
        /// Minimum required length in elements.
        needed: usize,
        /// Provided slice length in elements.
        provided: usize,
    },
    /// An encoded packet is truncated, oversized, or malformed.
    InvalidPacket {
        /// Codec that rejected the packet.
        codec: CodecId,
        /// Why the packet is invalid.
        reason: &'static str,
    },
    /// A requested codec feature is not supported.
    Unsupported {
        /// Codec that refused the feature.
        codec: CodecId,
        /// Feature name.
        feature: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { arg, reason } => {
                write!(f, "invalid config '{arg}': {reason}")
            }
            Self::InvalidFrameSize {
                expected_multiple_or_range,
                got,
            } => {
                write!(
                    f,
                    "invalid frame size {got}: expected {expected_multiple_or_range}"
                )
            }
            Self::BufferTooSmall { needed, provided } => {
                write!(
                    f,
                    "output buffer too small: needed {needed}, provided {provided}"
                )
            }
            Self::InvalidPacket { codec, reason } => {
                write!(f, "invalid {codec} packet: {reason}")
            }
            Self::Unsupported { codec, feature } => {
                write!(f, "unsupported {codec} feature: {feature}")
            }
        }
    }
}

impl core::error::Error for Error {}
