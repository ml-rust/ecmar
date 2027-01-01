//! Sparkplug-style linear baseline JIT compiler.

pub mod arm64;
pub mod compiler;
#[cfg(target_arch = "x86_64")]
pub mod x64;

pub(crate) use compiler::shared_baseline_stubs_range;
pub use compiler::{
    compile_baseline, compile_baseline_checked, compile_baseline_for_proto_checked,
    compile_baseline_osr, compile_baseline_osr_checked,
};
