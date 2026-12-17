//! End-of-turn classification over mono speech audio.
//!
//! [`SmartTurnBundle`] wraps boostr's [`SmartTurn`] model and
//! [`SmartTurnFeatureExtractor`] for stateless single-call turn prediction.

mod bundle;

pub use boostr::model::audio::smart_turn::{
    SMART_TURN_SAMPLE_RATE, SMART_TURN_WINDOW_SAMPLES, SmartTurn, SmartTurnConfig,
    SmartTurnFeatureExtractor,
};
pub use bundle::{DEFAULT_TURN_THRESHOLD, SmartTurnBundle, TurnPrediction};
