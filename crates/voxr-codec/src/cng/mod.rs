//! RFC 3389 comfort noise generation (`CN`) payload parsing, encoding,
//! analysis, and synthesis.

mod analyzer;
mod generator;
mod payload;

pub use analyzer::CngAnalyzer;
pub use generator::CngGenerator;
pub use payload::{CnPayload, MAX_CN_ORDER};
