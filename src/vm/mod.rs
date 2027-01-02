//! Tier-0/Tier-1 register bytecode virtual machine.

mod exec;
mod exec_helpers;
mod frame;
mod ops;
mod promise;
pub(crate) mod realm_state;
mod runtime_ops;
mod script_cache;
pub(crate) mod stack_guard;
mod state;
pub mod validity;
mod wellknown;

#[cfg(feature = "jit")]
pub(crate) use exec::f64_to_i32;
#[cfg(feature = "jit")]
pub(crate) use exec_helpers::FastJsComparator;
pub(crate) use exec_helpers::IterStep;
pub(crate) use frame::{FRAME_AWAITED, FRAME_CONSTRUCT};
#[cfg(feature = "jit")]
pub(crate) use frame::{FRAME_DERIVED_CTOR, FRAME_NEW_TARGET_IS_CALLEE, NO_CONTEXT, NO_EXTRAS};
pub use frame::{FRAME_JIT, Frame, FrameStackRaw};
#[cfg(feature = "jit")]
pub(crate) use ops::OwnPropLookup;
#[cfg(feature = "jit")]
pub(crate) use ops::fmt_i32_to_stack;
pub(crate) use ops::{MAX_DENSE_ARRAY_LEN, SPARSE_LEN_KEY, SetPropLookup};
#[cfg(feature = "jit")]
pub(crate) use runtime_ops::RuntimeOp;
pub(crate) use runtime_ops::js_pow;
#[cfg(feature = "jit")]
pub(crate) use state::{
    FrameExit, GlobalVarSlot, JitCodeTier, MAX_REG_STACK, SMALL_INT_STR_CACHE_LEN,
    mega_prop_set_base,
};

pub(crate) use realm_state::{RealmSlot, RealmState};
pub(crate) use script_cache::{
    ModuleDepOrder, ModuleImportMeta, ModuleReexportMeta, ModuleStaticMeta, ScriptCache,
    ScriptCacheKind, ScriptDeclMeta,
};
pub(crate) use state::lookup_regexp_results_cache_slice;
pub(crate) use state::{
    ArrayPropBag, AssignPlan, AsyncContinuation, BuiltinFn, DirectEvalCtx, LastRegExpMatch,
    NativeCallable, NativeFrameEntry, RegExpMatchMeta, RootedVec, SYMBOL_KEY_PREFIX,
    format_u64_stack,
};
pub use state::{
    CompiledCodeKind, CompiledFnLifecycle, ConsoleEntry, ConsoleLevel, DEFAULT_MAX_CALL_DEPTH,
    FastGetterFn, FastGetterSpec, FastHostFn, FastHostSpec, GlobalIcEntry, HostDataFn,
    HostErrorFactory, HostFn, HostMethodFn, JitDetailStatsSnapshot, JitTierKind, KeyKind,
    KeyedAccessOp, MAX_CONSOLE_ENTRIES, MemoryBreakdown, Microtask, MinorGcProfile, OptFnCodeSize,
    OwnPropertySnapshot, PropAccessKind, PropMissStat, RealmId, ReplaceReason, StopHandle,
    UncompiledCallStat, Vm, VmConfig, VmStats,
};
#[cfg(feature = "jit")]
pub(crate) use state::{
    GcReason, MEGA_PROP_CACHE_MASK, MEGA_PROP_HASH_MUL, MEGA_PROP_SET_MASK, MegaPropEntry,
};
pub use validity::{
    VALIDITY_CELL_BYTES, ValidityCell, ValidityCellGuard, invalid_cell_version_ptr,
};
