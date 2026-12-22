//! Tier-0/Tier-1 register bytecode virtual machine.

mod exec;
mod exec_helpers;
mod ops;
mod promise;
mod state;

#[cfg(feature = "jit")]
pub(crate) use exec::f64_to_i32;
#[cfg(feature = "jit")]
pub(crate) use exec_helpers::FastJsComparator;
#[cfg(any(test, feature = "jit"))]
pub(crate) use state::CallFrame;
#[cfg(feature = "jit")]
pub(crate) use state::FrameExit;

pub(crate) use state::lookup_regexp_results_cache_slice;
pub(crate) use state::{ArrayPropBag, BuiltinFn, NativeCallable};
pub use state::{
    ConsoleEntry, ConsoleLevel, DEFAULT_MAX_CALL_DEPTH, FastGetterFn, FastGetterSpec, FastHostFn,
    FastHostSpec, GlobalIcEntry, HostFn, HostMethodFn, MAX_CONSOLE_ENTRIES, Microtask, Vm,
    VmConfig, VmStats,
};
