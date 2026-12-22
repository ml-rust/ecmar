//! Sparkplug-style linear baseline JIT compiler.

pub mod arm64;
pub mod compiler;
#[cfg(target_arch = "x86_64")]
pub mod x64;

pub use compiler::{compile_baseline, compile_baseline_osr};
