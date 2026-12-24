//! Optional Cranelift-backed native JIT compiler and W^X executable memory manager.

#[cfg(feature = "jit")]
pub mod baseline;
#[cfg(feature = "jit")]
pub mod bg;
pub mod cranelift;
pub mod exec_mem;
#[cfg(feature = "jit")]
mod ir;
pub mod perf_map;
pub mod runtime;

#[cfg(feature = "jit")]
pub use baseline::compile_baseline;
pub use cranelift::{
    CompileOutcome, CompiledNativeFn, DeoptFrame, DeoptSite, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR,
    JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_BOOL, JIT_STATUS_OK_INT, JIT_STATUS_OK_UNDEF,
    JitCompiler, JitOutcome,
};
pub use exec_mem::{
    AllocError, CodeArena, ExecMem, MAX_JIT_CODE_BYTES, probe_wx_support, total_jit_code_bytes,
};
pub use runtime::{
    DEFAULT_JIT_HELPERS, JitAllocState, JitContext, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_ERROR,
    SINGLE_OP_OK, SINGLE_OP_RETURN, SavedJitEntry,
};

/// Records a function `proto_id` embedded as a constant in generated machine code.
#[inline]
pub(crate) fn record_embedded_proto_id(list: &mut Vec<u32>, proto_id: u32) {
    if proto_id != u32::MAX && !list.contains(&proto_id) {
        list.push(proto_id);
    }
}
