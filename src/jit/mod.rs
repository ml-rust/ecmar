//! Optional Cranelift-backed native JIT compiler and W^X executable memory manager.

pub mod cranelift;
pub mod exec_mem;

pub use cranelift::{
    CompiledNativeFn, JIT_STATUS_BAILOUT, JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_BOOL,
    JIT_STATUS_OK_INT, JIT_STATUS_OK_UNDEF, JitCompiler, JitOutcome,
};
pub use exec_mem::{ExecMem, MAX_JIT_CODE_BYTES, probe_wx_support};
