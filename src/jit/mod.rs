//! Optional Cranelift-backed native JIT compiler and W^X executable memory manager.

#[cfg(feature = "jit")]
pub mod bg;
pub mod cranelift;
pub mod exec_mem;
#[cfg(feature = "jit")]
mod ir;
pub mod runtime;

pub use cranelift::{
    CompiledNativeFn, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR, JIT_STATUS_FUEL_EXHAUSTED,
    JIT_STATUS_OK_BOOL, JIT_STATUS_OK_INT, JIT_STATUS_OK_UNDEF, JitCompiler, JitOutcome,
};
pub use exec_mem::{CodeArena, ExecMem, MAX_JIT_CODE_BYTES, probe_wx_support};
pub use runtime::{DEFAULT_JIT_HELPERS, JitContext, JitHelpers};
