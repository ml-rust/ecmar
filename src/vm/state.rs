//! Core VM state, configuration, telemetry, call frames, and host-function dispatch.

use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::validity::ValidityCell;
use super::{ScriptCache, ScriptCacheKind, ScriptDeclMeta};
use crate::bytecode::{Constant, FunctionProto, OpCode};
use crate::compiler::{Compiler, EvalCaller};
use crate::error::{EcmaError, EcmaResult, EvalPhase};
use crate::fxhash::{FxHashMap, FxHashSet};
use crate::heap::{CellRef, DEFAULT_MAX_HEAP_BYTES, Heap, HeapObject};
use crate::modules::ModuleLoader;
use crate::parser::Parser;
use crate::property::{HostCollection, HostData, PropertyAttributes, PropertyDescriptor};
use crate::shape::{ShapeId, ShapeTable};
use crate::value::{Handle, HeapKind, JsValue};

pub(crate) use super::frame::{
    FRAME_ASYNC, FRAME_DERIVED_CTOR, FRAME_GENERATOR, Frame, FrameExtras, FrameStack, SavedFrame,
};

/// Resolved storage location for a realm 0 `globalThis` own data property.
#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GlobalVarSlot {
    /// Arena inline or overflow slot pointer, shape slot index, and writable flag (`1`/`0`).
    ArenaPtr(*mut u64, u32, u8),
    /// Entry index in `DictProperties::entries` with writable flag (`1`/`0`).
    DictIdx(u32, u8),
}
/// Default cooperative fuel budget (50 million loop/call ticks).
pub const DEFAULT_FUEL: u64 = 50_000_000;

/// Generational identifier for a JS realm inside a [`Vm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RealmId {
    pub(crate) index: u32,
    pub(crate) generation: u32,
}

impl RealmId {
    /// The initial root realm created with the `Vm`.
    pub const ROOT: Self = Self {
        index: 0,
        generation: 0,
    };

    /// Slot index of this realm.
    #[inline]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Generation counter preventing stale IDs from aliasing reused slots.
    #[inline]
    pub const fn generation(self) -> u32 {
        self.generation
    }
}

/// Internal prefix used to encode unique `Symbol` property keys without colliding with strings.
pub(crate) const SYMBOL_KEY_PREFIX: &str = "\u{0001}__sym_";

/// Formats a `u64` into the tail of `buf` without allocating.
#[inline]
pub(crate) fn format_u64_stack(mut n: u64, buf: &mut [u8; 64]) -> &str {
    let mut pos = buf.len();
    if n == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while n > 0 {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    std::str::from_utf8(&buf[pos..]).unwrap_or("")
}

/// Formats an `i64` into the tail of `buf` without allocating.
#[inline]
pub(crate) fn format_i64_stack(n: i64, buf: &mut [u8; 64]) -> &str {
    let neg = n < 0;
    let mut mag = n.unsigned_abs();
    let mut pos = buf.len();
    if mag == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        while mag > 0 {
            pos -= 1;
            buf[pos] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    std::str::from_utf8(&buf[pos..]).unwrap_or("")
}

/// Formats an internal encoded symbol key into `buf` without allocating.
#[inline]
pub(crate) fn format_symbol_key_stack(id: u64, buf: &mut [u8; 64]) -> &str {
    let prefix = SYMBOL_KEY_PREFIX.as_bytes();
    let plen = prefix.len();
    let mut mag = id;
    let mut digits = [0u8; 20];
    let mut dpos = digits.len();
    if mag == 0 {
        dpos -= 1;
        digits[dpos] = b'0';
    } else {
        while mag > 0 {
            dpos -= 1;
            digits[dpos] = b'0' + (mag % 10) as u8;
            mag /= 10;
        }
    }
    let dlen = digits.len() - dpos;
    let total = plen + dlen;
    buf[..plen].copy_from_slice(prefix);
    buf[plen..total].copy_from_slice(&digits[dpos..]);
    std::str::from_utf8(&buf[..total]).unwrap_or("")
}

/// Formats `NaN`, infinities, zero, and safe integers into `buf` without allocating.
#[inline]
pub(crate) fn format_js_f64_stack(f: f64, buf: &mut [u8; 64]) -> Option<&str> {
    if f.is_nan() {
        return Some("NaN");
    }
    if f.is_infinite() {
        return Some(if f.is_sign_positive() {
            "Infinity"
        } else {
            "-Infinity"
        });
    }
    if f == 0.0 {
        return Some("0");
    }
    if f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_991.0 {
        return Some(format_i64_stack(f as i64, buf));
    }
    None
}

/// Formats an arbitrary `f64` using ECMAScript number-to-string rules.
pub(crate) fn format_js_f64_owned(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f.is_sign_positive() {
            "Infinity".into()
        } else {
            "-Infinity".into()
        };
    }
    if f == 0.0 {
        return "0".into();
    }
    let abs = f.abs();
    if !(1e-6..1e21).contains(&abs) {
        let s = format!("{f:e}");
        if let Some((mant, exp_str)) = s.split_once('e')
            && let Ok(exp) = exp_str.parse::<i32>()
        {
            return if exp >= 0 {
                format!("{mant}e+{exp}")
            } else {
                format!("{mant}e{exp}")
            };
        }
        return s;
    }
    format!("{f}")
}

/// Default hotness threshold before promoting a function from Tier-0 to Tier-1.
pub const DEFAULT_HOT_THRESHOLD: u32 = 16;

/// Default hotness threshold before compiling a loop-free function with the baseline JIT.
pub const DEFAULT_BASELINE_THRESHOLD: u32 = 8;

/// Default maximum JavaScript call-stack depth before raising `RangeError`.
pub const DEFAULT_MAX_CALL_DEPTH: usize = 10_000;

/// Default native OS thread stack size assumed by the stack guard (8 MiB).
pub const DEFAULT_NATIVE_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Maximum number of pooled argument buffers kept in [`Vm::arg_pool`].
pub(crate) const ARG_POOL_MAX: usize = 16;

/// Maximum number of slots permitted on the contiguous VM register stack (8 MiB of `JsValue`).
pub(crate) const MAX_REG_STACK: usize = 1_048_576;

/// Number of preallocated small non-negative integer strings (`"0".."1023"`) cached on [`Vm`].
pub(crate) const SMALL_INT_STR_CACHE_LEN: usize = 1024;

/// Lazy `{ index, input, groups }` metadata for a `RegExp.exec` result array.
#[derive(Clone, Copy)]
pub(crate) struct RegExpMatchMeta {
    /// Match start UTF-16 code unit index.
    pub(crate) index: u32,
    /// Input string value.
    pub(crate) input: JsValue,
    /// Named capture groups value (`undefined` when none).
    pub(crate) groups: JsValue,
}

/// Property bag backing named own properties on `Array` instances.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ArrayPropBag {
    /// Materialized property bag object.
    Obj(Handle),
}

impl ArrayPropBag {
    /// Resolves a lazy `RegExp.exec` property (`"index"`, `"input"`, or `"groups"`).
    #[inline]
    pub(crate) fn regexp_prop(
        index: u32,
        input: JsValue,
        groups: JsValue,
        key: &str,
    ) -> Option<JsValue> {
        match key {
            "index" => Some(
                i32::try_from(index)
                    .map(JsValue::from_int)
                    .unwrap_or_else(|_| JsValue::from_f64(f64::from(index))),
            ),
            "input" => Some(input),
            "groups" => Some(groups),
            _ => None,
        }
    }
}

/// Snapshot of an object's own properties, prototype, and extensibility flags.
///
/// Created by [`Vm::own_property_snapshot`] and restored by [`Vm::restore_own_properties`].
/// Works for ordinary objects, native functions (`NativeFn`), JS functions (`Function`),
/// and built-in object instances. Embedders holding a snapshot across GC cycles must
/// keep its values alive by calling [`OwnPropertySnapshot::trace`] during root collection.
#[derive(Debug, Clone)]
pub struct OwnPropertySnapshot {
    target: Handle,
    proto: Option<Handle>,
    extensible: bool,
    frozen: bool,
    entries: Vec<(
        crate::atom::PropertyKey,
        JsValue,
        crate::property::PropertyDescriptor,
    )>,
}

impl OwnPropertySnapshot {
    /// Returns the snapshotted target handle.
    #[inline]
    pub fn target(&self) -> Handle {
        self.target
    }

    /// Returns the snapshotted `[[Prototype]]` handle.
    #[inline]
    pub fn proto(&self) -> Option<Handle> {
        self.proto
    }

    /// Returns whether the target was extensible when snapshotted.
    #[inline]
    pub fn extensible(&self) -> bool {
        self.extensible
    }

    /// Returns whether the target was frozen when snapshotted.
    #[inline]
    pub fn frozen(&self) -> bool {
        self.frozen
    }

    /// Returns the snapshotted own property entries `(key, value, descriptor)`.
    #[inline]
    pub fn entries(
        &self,
    ) -> &[(
        crate::atom::PropertyKey,
        JsValue,
        crate::property::PropertyDescriptor,
    )] {
        &self.entries
    }

    /// Visits every GC-managed [`JsValue`] held by this snapshot.
    ///
    /// Visits `target`, `proto` (if any), and every own property's data value
    /// or accessor `getter` and `setter`. Symbol keys are interned numeric atoms
    /// and hold no GC references.
    pub fn trace(&self, mut visitor: impl FnMut(JsValue)) {
        visitor(JsValue::from_handle(self.target));
        if let Some(proto) = self.proto {
            visitor(JsValue::from_handle(proto));
        }
        for (_, value, desc) in &self.entries {
            match desc.kind {
                crate::property::PropertyKind::Data => {
                    visitor(*value);
                }
                crate::property::PropertyKind::Accessor { getter, setter } => {
                    if let Some(g) = getter {
                        visitor(g);
                    }
                    if let Some(s) = setter {
                        visitor(s);
                    }
                }
            }
        }
    }
}

/// Maximum number of entries retained in [`Vm::console`].
pub const MAX_CONSOLE_ENTRIES: usize = 1024;

/// Log severity recorded by `console.{log,warn,error}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsoleLevel {
    /// `console.log`
    Log,
    /// `console.warn`
    Warn,
    /// `console.error`
    Error,
}

/// Native code size summary for a single Cranelift-compiled function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptFnCodeSize {
    /// Function prototype identifier.
    pub proto_id: u32,
    /// Function name, or `"<anon>"` for unnamed functions.
    pub name: String,
    /// Number of bytecode instructions in the function prototype.
    pub ops: usize,
    /// Size of generated native machine code in bytes.
    pub code_bytes: usize,
}

impl OptFnCodeSize {
    /// Returns generated machine code bytes per bytecode instruction (`0.0` if `ops == 0`).
    #[inline]
    pub fn bytes_per_op(&self) -> f64 {
        if self.ops == 0 {
            0.0
        } else {
            self.code_bytes as f64 / self.ops as f64
        }
    }
}

/// Execution tier label reported in `JITSTATS` telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum JitTierKind {
    /// Bytecode interpreter.
    Interpreter,
    /// Baseline native JIT tier.
    Baseline,
    /// Cranelift optimizing JIT tier (Tier-1 or Tier-2).
    Optimized,
}

impl JitTierKind {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Interpreter => "Interpreter",
            Self::Baseline => "Baseline",
            Self::Optimized => "Optimized",
        }
    }
}

/// Compiled artifact kind tracked by per-function lifecycle telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CompiledCodeKind {
    /// Baseline whole-function or loop JIT code.
    Baseline,
    /// Cranelift Tier-1 (non-optimized) code.
    Tier1,
    /// Cranelift Tier-2 (optimized) code.
    Tier2,
    /// On-stack replacement loop code.
    Osr,
}

impl CompiledCodeKind {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Tier1 => "tier1",
            Self::Tier2 => "tier2",
            Self::Osr => "osr",
        }
    }
}

/// Reason a compiled code artifact was replaced or evicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReplaceReason {
    /// Still active (or never replaced before snapshot).
    NeverReplaced,
    /// Upgraded to a higher optimization tier (e.g. baseline -> Tier-2).
    Tier2Upgrade,
    /// Evicted due to executable code cache pressure (`reclaim_code`).
    CodePressureEvict,
    /// Invalidated due to IC epoch change / shape or prototype mutation.
    Invalidation,
    /// Superseded by a recompilation of the same tier.
    Superseded,
    /// Dropped because the prototype or realm was reclaimed.
    RealmDrop,
}

impl ReplaceReason {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NeverReplaced => "never_replaced",
            Self::Tier2Upgrade => "tier2_upgrade",
            Self::CodePressureEvict => "code_pressure_evict",
            Self::Invalidation => "invalidation",
            Self::Superseded => "superseded",
            Self::RealmDrop => "realm_drop",
        }
    }
}

/// Property access kind for `JITSTATS` property-miss tracking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PropAccessKind {
    /// Property load (`GetProp`).
    Get,
    /// Property store (`SetProp`).
    Set,
    /// Own property definition (`DefineOwnProp`).
    Define,
}

impl PropAccessKind {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Get => "get",
            Self::Set => "set",
            Self::Define => "define",
        }
    }
}

/// Keyed access opcode kind for `JITSTATS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyedAccessOp {
    /// Computed property read (`GetIndex`).
    GetIndex,
    /// Computed property write (`SetIndex`).
    SetIndex,
    /// Computed own-property define (`DefineOwnIndex`).
    DefineIndex,
}

impl KeyedAccessOp {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GetIndex => "GetIndex",
            Self::SetIndex => "SetIndex",
            Self::DefineIndex => "DefineOwnIndex",
        }
    }
}

/// Key value classification for keyed-access telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyKind {
    /// 32-bit signed integer key.
    Int,
    /// String key.
    String,
    /// Symbol key.
    Symbol,
    /// Any other key (float, object, boolean, null, undefined, bigint).
    Other,
}

impl KeyKind {
    /// Returns the short label used in `JITSTATS` output.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::String => "string",
            Self::Symbol => "symbol",
            Self::Other => "other",
        }
    }
}

/// Telemetry for compiled-caller calls to a non-compiled JS callee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UncompiledCallStat {
    /// Number of observed exits to this `(caller, callee)` pair.
    pub count: u64,
    /// Most recently observed hotness counter on the callee prototype.
    pub last_hotness: u64,
    /// Most recently observed tier of the callee prototype.
    pub last_tier: JitTierKind,
}

/// Telemetry for property-access IC misses from compiled code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PropMissStat {
    /// Number of observed misses for this `(proto_id, access_kind)`.
    pub count: u64,
    /// Maximum number of shapes seen at the IC site on any miss.
    pub max_shapes: usize,
    /// Sum of shape counts seen across all misses (for average calculation).
    pub total_shapes: u64,
}

/// Per-compiled-artifact lifecycle telemetry recorded when `JITSTATS=1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledFnLifecycle {
    /// Monotonic identifier for this compiled artifact.
    pub compile_id: u64,
    /// Function prototype identifier.
    pub proto_id: u32,
    /// Function name, or `"<anon>"` for unnamed functions.
    pub name: String,
    /// Artifact tier (`Baseline`, `Tier1`, `Tier2`, or `Osr`).
    pub tier: CompiledCodeKind,
    /// Time spent compiling this artifact (nanoseconds).
    pub compile_ns: u64,
    /// Generated native machine code size (bytes).
    pub code_bytes: usize,
    /// Number of times this compiled artifact was entered (counted only when `JITSTATS` is enabled).
    pub run_count: u64,
    /// Reason this artifact was replaced or evicted (`NeverReplaced` if still active).
    pub replaced_reason: ReplaceReason,
}

/// Snapshot of detailed `JITSTATS=1` exit and compiled-function lifecycle telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JitDetailStatsSnapshot {
    /// Per `(caller_proto_id, callee_proto_id)` uncompiled call exits.
    pub uncompiled_calls: std::collections::BTreeMap<(u32, u32), UncompiledCallStat>,
    /// Per `(proto_id, op_variant_name)` unsupported-op exits through `jit_exec_single_op`.
    pub unsupported_ops: std::collections::BTreeMap<(u32, String), u64>,
    /// Per `(proto_id, access_kind)` property IC misses from compiled code.
    pub prop_misses: std::collections::BTreeMap<(u32, PropAccessKind), PropMissStat>,
    /// Per `(proto_id, op, key_kind)` keyed accesses from compiled code.
    pub keyed_accesses: std::collections::BTreeMap<(u32, KeyedAccessOp, KeyKind), u64>,
    /// Per `(proto_id, builtin_name)` built-in calls without a direct path.
    pub builtin_exits: std::collections::BTreeMap<(u32, String), u64>,
    /// Lifecycle records for every compiled artifact installed while stats were enabled.
    pub compiled_fns: Vec<CompiledFnLifecycle>,
    /// Total compile time across all recorded artifacts (nanoseconds).
    pub total_compile_ns: u64,
    /// Compile time spent on artifacts that ran fewer than 10 times (nanoseconds).
    pub compile_time_under_10_runs_ns: u64,
    /// Number of recorded artifacts that ran fewer than 10 times.
    pub compiled_under_10_runs_count: usize,
    /// Function names keyed by `proto_id` for readable reporting.
    pub proto_names: std::collections::BTreeMap<u32, String>,
    /// Breakdown of `jit_exit_call_no_direct_target` exits by sub-reason.
    pub no_direct_target_by_reason: std::collections::BTreeMap<String, u64>,
    /// Breakdown of `jit_exit_reentry_from_jit` entries by runtime caller.
    pub reentry_by_caller: std::collections::BTreeMap<String, u64>,
    /// Counts of `jit_exec_single_op` calls keyed by opcode name.
    pub single_op_counts: std::collections::BTreeMap<String, u64>,
    /// Counts of `jit_exec_single_op` calls keyed by opcode and operand types.
    pub single_op_typed_counts: std::collections::BTreeMap<String, u64>,
    /// Breakdown of property IC misses by exact reason.
    pub ic_miss_by_reason: std::collections::BTreeMap<String, u64>,
    /// Counts of JIT→runtime helper calls keyed by target helper function name.
    pub runtime_helper_calls: std::collections::BTreeMap<&'static str, u64>,
    /// Counts of `jit_add_slow` calls keyed by operand type pair `(a_type, b_type)`.
    pub jit_add_slow_pairs: std::collections::BTreeMap<(&'static str, &'static str), u64>,
    /// Number of functions compiled by the typed SSA optimiser (`src/jit/opt`).
    pub opt_compiles: u64,
    /// Number of Tier-2 functions compiled by the legacy Cranelift IR builder.
    pub legacy_tier2_compiles: u64,
    /// Total typed SSA optimiser compile time (microseconds).
    pub opt_compile_us: u64,
    /// Total legacy Tier-2 compile time (microseconds).
    pub legacy_tier2_compile_us: u64,
    /// Number of runs executed in typed SSA optimiser code.
    pub opt_runs: u64,
    /// Number of runs executed in legacy Tier-2 code.
    pub legacy_tier2_runs: u64,
    /// Number of functions refused by the typed SSA optimiser due to code length.
    pub opt_refused_code_len: u64,
    /// Number of functions refused by the typed SSA optimiser due to register count.
    pub opt_refused_reg_count: u64,
    /// Number of functions refused by the typed SSA optimiser for other reasons.
    pub opt_refused_other: u64,
    /// Per-function refusal entries from the typed SSA optimiser, sorted descending by `runs`.
    pub opt_refused_fns: Vec<OptRefusedFnEntry>,
    /// Hot functions with an un-disabled JIT table slot, no compiled code, and no queued bg job.
    pub jit_hot_no_entry_no_queue: usize,
    /// Per `(proto_id, pc, reason)` OSR refusal and lifecycle events.
    pub osr_events: std::collections::BTreeMap<(u32, u32, String), u64>,
}

/// Per-function refusal record from the typed SSA optimiser for `JITSTATS=1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptRefusedFnEntry {
    /// Prototype identifier.
    pub proto_id: u32,
    /// Display name of the function.
    pub name: String,
    /// Short refusal reason (`op_name`, `"code_len"`, `"reg_count"`, or `"lower"`).
    pub reason: &'static str,
    /// Bytecode PC of the offending op (`0` for non-`GeneralForm` refusals).
    pub pc: u32,
    /// Whether the offending op was inside a natural loop (`false` for non-`GeneralForm`).
    pub in_loop: bool,
    /// Total observed runs for this function.
    pub runs: u64,
}

impl JitDetailStatsSnapshot {
    /// Fraction `[0.0, 100.0]` of total compile time spent on code that ran fewer than 10 times.
    pub fn under_10_runs_compile_pct(&self) -> f64 {
        if self.total_compile_ns == 0 {
            0.0
        } else {
            (self.compile_time_under_10_runs_ns as f64 / self.total_compile_ns as f64) * 100.0
        }
    }

    fn fn_name(&self, proto_id: u32) -> &str {
        self.proto_names
            .get(&proto_id)
            .map(String::as_str)
            .unwrap_or("<anon>")
    }

    /// Formats the detailed `JITSTATS=1` summary lines.
    pub fn format_summary(&self) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        let _ = writeln!(
            out,
            "jit_detail: compile_time_under_10_runs: {:.2} ms / {:.2} ms ({:.1}%) ({}/{} compiled)",
            self.compile_time_under_10_runs_ns as f64 / 1_000_000.0,
            self.total_compile_ns as f64 / 1_000_000.0,
            self.under_10_runs_compile_pct(),
            self.compiled_under_10_runs_count,
            self.compiled_fns.len(),
        );
        let _ = writeln!(
            out,
            "jit_hot_no_entry_no_queue={}",
            self.jit_hot_no_entry_no_queue,
        );
        let mut top_compiled: Vec<&CompiledFnLifecycle> = self.compiled_fns.iter().collect();
        top_compiled.sort_unstable_by(|a, b| {
            b.compile_ns
                .cmp(&a.compile_ns)
                .then_with(|| a.compile_id.cmp(&b.compile_id))
        });
        for c in top_compiled.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_compiled proto={} name={} tier={} compile_us={:.1} code_bytes={} runs={} replaced={}",
                c.proto_id,
                c.name,
                c.tier.as_str(),
                c.compile_ns as f64 / 1_000.0,
                c.code_bytes,
                c.run_count,
                c.replaced_reason.as_str(),
            );
        }
        let mut top_uncompiled: Vec<(&(u32, u32), &UncompiledCallStat)> =
            self.uncompiled_calls.iter().collect();
        top_uncompiled.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.count));
        for ((caller, callee), st) in top_uncompiled.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_exit_uncompiled caller={}({}) callee={}({}) count={} hotness={} tier={}",
                caller,
                self.fn_name(*caller),
                callee,
                self.fn_name(*callee),
                st.count,
                st.last_hotness,
                st.last_tier.as_str(),
            );
        }
        let mut top_ops: Vec<(&(u32, String), &u64)> = self.unsupported_ops.iter().collect();
        top_ops.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for ((proto_id, op_name), count) in top_ops.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_exit_unsupported_op proto={}({}) op={} count={}",
                proto_id,
                self.fn_name(*proto_id),
                op_name,
                count,
            );
        }
        let mut top_prop: Vec<(&(u32, PropAccessKind), &PropMissStat)> =
            self.prop_misses.iter().collect();
        top_prop.sort_unstable_by_key(|a| std::cmp::Reverse(a.1.count));
        for ((proto_id, kind), st) in top_prop.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_exit_prop_miss proto={}({}) kind={} count={} max_shapes={}",
                proto_id,
                self.fn_name(*proto_id),
                kind.as_str(),
                st.count,
                st.max_shapes,
            );
        }
        let mut top_keyed: Vec<(&(u32, KeyedAccessOp, KeyKind), &u64)> =
            self.keyed_accesses.iter().collect();
        top_keyed.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for ((proto_id, op, key_kind), count) in top_keyed.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_exit_keyed proto={}({}) op={} key_kind={} count={}",
                proto_id,
                self.fn_name(*proto_id),
                op.as_str(),
                key_kind.as_str(),
                count,
            );
        }
        let mut top_builtin: Vec<(&(u32, String), &u64)> = self.builtin_exits.iter().collect();
        top_builtin.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for ((proto_id, bname), count) in top_builtin.into_iter().take(20) {
            let _ = writeln!(
                out,
                "jit_exit_builtin proto={}({}) name={} count={}",
                proto_id,
                self.fn_name(*proto_id),
                bname,
                count,
            );
        }
        let mut top_no_direct: Vec<(&String, &u64)> =
            self.no_direct_target_by_reason.iter().collect();
        top_no_direct.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for (reason, count) in top_no_direct.into_iter().take(10) {
            let _ = writeln!(
                out,
                "jit_exit_no_direct_target reason={reason} count={count}"
            );
        }
        let mut top_reentry: Vec<(&String, &u64)> = self.reentry_by_caller.iter().collect();
        top_reentry.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for (caller, count) in top_reentry.into_iter().take(10) {
            let _ = writeln!(out, "jit_exit_reentry caller={caller} count={count}");
        }
        let mut top_single_op: Vec<(&String, &u64)> = self.single_op_counts.iter().collect();
        top_single_op.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for (op, count) in top_single_op.into_iter().take(10) {
            let _ = writeln!(out, "jit_single_op op={op} count={count}");
        }
        let mut top_single_op_typed: Vec<(&String, &u64)> =
            self.single_op_typed_counts.iter().collect();
        top_single_op_typed.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for (sig, count) in top_single_op_typed.into_iter().take(10) {
            let _ = writeln!(out, "jit_single_op_typed sig={sig} count={count}");
        }
        let mut top_ic_miss: Vec<(&String, &u64)> = self.ic_miss_by_reason.iter().collect();
        top_ic_miss.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for (reason, count) in top_ic_miss.into_iter().take(10) {
            let _ = writeln!(out, "jit_ic_miss reason={reason} count={count}");
        }
        let mut top_rt: Vec<(&&'static str, &u64)> = self.runtime_helper_calls.iter().collect();
        top_rt.sort_unstable_by(|a, b| b.1.cmp(a.1));
        let mut total_rt_calls: u64 = 0;
        for count in self.runtime_helper_calls.values() {
            total_rt_calls = total_rt_calls.saturating_add(*count);
        }
        for (name, count) in top_rt.into_iter().take(20) {
            let _ = writeln!(out, "jit_runtime_call fn={name} count={count}");
        }
        let _ = writeln!(out, "jit_runtime_calls_total={total_rt_calls}");
        let mut top_add_slow: Vec<(&(&'static str, &'static str), &u64)> =
            self.jit_add_slow_pairs.iter().collect();
        top_add_slow.sort_unstable_by(|a, b| b.1.cmp(a.1));
        for ((ta, tb), count) in top_add_slow.into_iter().take(10) {
            let _ = writeln!(out, "jit_add_slow_pair a={ta} b={tb} count={count}");
        }
        let _ = writeln!(
            out,
            "jit_opt_summary: opt_compiles={} legacy_t2_compiles={} opt_compile_ms={:.2} legacy_t2_compile_ms={:.2} opt_runs={} legacy_t2_runs={}",
            self.opt_compiles,
            self.legacy_tier2_compiles,
            self.opt_compile_us as f64 / 1_000.0,
            self.legacy_tier2_compile_us as f64 / 1_000.0,
            self.opt_runs,
            self.legacy_tier2_runs,
        );
        let _ = writeln!(
            out,
            "jit_opt_refused: code_len={} reg_count={} other={}",
            self.opt_refused_code_len, self.opt_refused_reg_count, self.opt_refused_other,
        );
        for r in &self.opt_refused_fns {
            let _ = writeln!(
                out,
                "jit_opt_refused_fn proto={} name={} reason={} pc={} in_loop={} runs={}",
                r.proto_id, r.name, r.reason, r.pc, r.in_loop, r.runs,
            );
        }
        for ((proto_id, pc, reason), count) in &self.osr_events {
            let name = self
                .proto_names
                .get(proto_id)
                .map_or("<anon>", String::as_str);
            let _ = writeln!(
                out,
                "jit_osr_event proto={proto_id}({name}) pc={pc} reason={reason} count={count}",
            );
        }
        out
    }
}

/// Internal backing storage for `JITSTATS=1` detailed telemetry.
#[cfg(feature = "jit")]
#[derive(Debug, Default)]
pub(crate) struct JitDetailStats {
    next_compile_id: u64,
    snapshot: JitDetailStatsSnapshot,
    active_proto_compile: FxHashMap<u32, usize>,
    #[allow(clippy::type_complexity)]
    active_osr_compile: FxHashMap<(u32, u32, Option<Box<[u16]>>), usize>,
    no_direct_target_by_reason: FxHashMap<&'static str, u64>,
    reentry_by_caller: FxHashMap<&'static str, u64>,
    single_op_counts: FxHashMap<&'static str, u64>,
    single_op_typed_counts: FxHashMap<String, u64>,
    ic_miss_by_reason: FxHashMap<&'static str, u64>,
    runtime_helper_calls: FxHashMap<&'static str, u64>,
    jit_add_slow_pairs: FxHashMap<(&'static str, &'static str), u64>,
    osr_events: FxHashMap<(u32, u32, &'static str), u64>,
}

#[cfg(feature = "jit")]
impl JitDetailStats {
    fn note_proto_name(&mut self, proto_id: u32, name: &str) {
        self.snapshot
            .proto_names
            .entry(proto_id)
            .or_insert_with(|| name.to_owned());
    }

    fn record_compile_install(
        &mut self,
        proto_id: u32,
        name: String,
        tier: CompiledCodeKind,
        compile_ns: u64,
        code_bytes: usize,
        replace_reason: ReplaceReason,
    ) {
        self.note_proto_name(proto_id, &name);
        if let Some(prev_idx) = self.active_proto_compile.remove(&proto_id)
            && let Some(prev) = self.snapshot.compiled_fns.get_mut(prev_idx)
            && prev.replaced_reason == ReplaceReason::NeverReplaced
        {
            prev.replaced_reason = replace_reason;
        }
        let compile_id = self.next_compile_id;
        self.next_compile_id = self.next_compile_id.saturating_add(1);
        let idx = self.snapshot.compiled_fns.len();
        self.snapshot.compiled_fns.push(CompiledFnLifecycle {
            compile_id,
            proto_id,
            name,
            tier,
            compile_ns,
            code_bytes,
            run_count: 0,
            replaced_reason: ReplaceReason::NeverReplaced,
        });
        self.active_proto_compile.insert(proto_id, idx);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_osr_install(
        &mut self,
        proto_id: u32,
        name: String,
        entry_pc: u32,
        boxed_key: Option<Box<[u16]>>,
        compile_ns: u64,
        code_bytes: usize,
        replace_reason: ReplaceReason,
    ) {
        self.note_proto_name(proto_id, &name);
        let key = (proto_id, entry_pc, boxed_key);
        if let Some(prev_idx) = self.active_osr_compile.remove(&key)
            && let Some(prev) = self.snapshot.compiled_fns.get_mut(prev_idx)
            && prev.replaced_reason == ReplaceReason::NeverReplaced
        {
            prev.replaced_reason = replace_reason;
        }
        let compile_id = self.next_compile_id;
        self.next_compile_id = self.next_compile_id.saturating_add(1);
        let idx = self.snapshot.compiled_fns.len();
        self.snapshot.compiled_fns.push(CompiledFnLifecycle {
            compile_id,
            proto_id,
            name,
            tier: CompiledCodeKind::Osr,
            compile_ns,
            code_bytes,
            run_count: 0,
            replaced_reason: ReplaceReason::NeverReplaced,
        });
        self.active_osr_compile.insert(key, idx);
    }

    fn record_fn_run(&mut self, proto_id: u32) {
        self.record_fn_runs(proto_id, 1);
    }

    fn record_fn_runs(&mut self, proto_id: u32, delta: u64) {
        if let Some(&idx) = self.active_proto_compile.get(&proto_id)
            && let Some(entry) = self.snapshot.compiled_fns.get_mut(idx)
        {
            entry.run_count = entry.run_count.saturating_add(delta);
        }
    }

    fn record_osr_run(&mut self, proto_id: u32, entry_pc: u32, boxed_key: Option<&[u16]>) {
        let key = (proto_id, entry_pc, boxed_key.map(Box::from));
        if let Some(&idx) = self.active_osr_compile.get(&key)
            && let Some(entry) = self.snapshot.compiled_fns.get_mut(idx)
        {
            entry.run_count = entry.run_count.saturating_add(1);
        }
    }

    fn mark_fn_replaced(&mut self, proto_id: u32, reason: ReplaceReason) {
        if let Some(idx) = self.active_proto_compile.remove(&proto_id)
            && let Some(entry) = self.snapshot.compiled_fns.get_mut(idx)
            && entry.replaced_reason == ReplaceReason::NeverReplaced
        {
            entry.replaced_reason = reason;
        }
    }

    fn mark_osr_replaced(
        &mut self,
        proto_id: u32,
        entry_pc: u32,
        boxed_key: Option<&[u16]>,
        reason: ReplaceReason,
    ) {
        let key = (proto_id, entry_pc, boxed_key.map(Box::from));
        if let Some(idx) = self.active_osr_compile.remove(&key)
            && let Some(entry) = self.snapshot.compiled_fns.get_mut(idx)
            && entry.replaced_reason == ReplaceReason::NeverReplaced
        {
            entry.replaced_reason = reason;
        }
    }

    fn snapshot(&self) -> JitDetailStatsSnapshot {
        let mut snap = self.snapshot.clone();
        let mut total_ns: u64 = 0;
        let mut under_10_ns: u64 = 0;
        let mut under_10_count: usize = 0;
        for c in &snap.compiled_fns {
            total_ns = total_ns.saturating_add(c.compile_ns);
            if c.run_count < 10 {
                under_10_ns = under_10_ns.saturating_add(c.compile_ns);
                under_10_count += 1;
            }
        }
        snap.total_compile_ns = total_ns;
        snap.compile_time_under_10_runs_ns = under_10_ns;
        snap.compiled_under_10_runs_count = under_10_count;
        snap.no_direct_target_by_reason = self
            .no_direct_target_by_reason
            .iter()
            .map(|(k, v)| ((*k).to_owned(), *v))
            .collect();
        snap.reentry_by_caller = self
            .reentry_by_caller
            .iter()
            .map(|(k, v)| ((*k).to_owned(), *v))
            .collect();
        snap.single_op_counts = self
            .single_op_counts
            .iter()
            .map(|(k, v)| ((*k).to_owned(), *v))
            .collect();
        snap.single_op_typed_counts = self
            .single_op_typed_counts
            .iter()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        snap.ic_miss_by_reason = self
            .ic_miss_by_reason
            .iter()
            .map(|(k, v)| ((*k).to_owned(), *v))
            .collect();
        snap.runtime_helper_calls = self
            .runtime_helper_calls
            .iter()
            .map(|(k, v)| (*k, *v))
            .collect();
        snap.jit_add_slow_pairs = self
            .jit_add_slow_pairs
            .iter()
            .map(|(k, v)| (*k, *v))
            .collect();
        snap.osr_events = self
            .osr_events
            .iter()
            .map(|((pid, pc, reason), count)| ((*pid, *pc, (*reason).to_owned()), *count))
            .collect();
        snap
    }

    fn record_osr_event(&mut self, proto_id: u32, name: &str, pc: u32, reason: &'static str) {
        self.note_proto_name(proto_id, name);
        *self.osr_events.entry((proto_id, pc, reason)).or_insert(0) += 1;
    }
}

/// Captured console output entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsoleEntry {
    /// Severity level.
    pub level: ConsoleLevel,
    /// Formatted message text.
    pub message: String,
}

/// Number of slots in the VM-wide direct-mapped megamorphic property cache.
#[cfg(feature = "jit")]
pub(crate) const MEGA_PROP_CACHE_LEN: usize = 4096;
/// Cached shape transition and slot copy plan for `{ ...src }` object spread.
#[derive(Debug, Clone)]
pub(crate) struct SpreadPlan {
    pub(crate) result_shape: ShapeId,
    pub(crate) copies: Box<[(u16, u16)]>,
}

/// Cached shape transition and slot copy plan for `Object.assign(dst, src)`.
#[derive(Debug, Clone)]
pub(crate) struct AssignPlan {
    pub(crate) final_shape: ShapeId,
    #[allow(dead_code)]
    pub(crate) final_slot_count: u32,
    pub(crate) proto_epoch: u32,
    pub(crate) adds_new_keys: bool,
    pub(crate) copies: Box<[(u16, u16)]>,
}

/// Cached O(1) result for the realm-level half of `array_species_ok_inner`.
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) struct ArraySpeciesCache {
    pub(crate) valid: bool,
    pub(crate) realm_id: RealmId,
    pub(crate) cell_version: u32,
    pub(crate) array_proto: Option<Handle>,
    pub(crate) object_proto: Option<Handle>,
    pub(crate) array_proto_shape: ShapeId,
    pub(crate) object_proto_shape: ShapeId,
    pub(crate) orig_ctor: Option<Handle>,
    pub(crate) orig_species_getter: Option<Handle>,
    pub(crate) ctor_bag: Option<Handle>,
    pub(crate) ctor_bag_shape: ShapeId,
    pub(crate) ok: bool,
}

impl Default for ArraySpeciesCache {
    fn default() -> Self {
        Self {
            valid: false,
            realm_id: RealmId::ROOT,
            cell_version: 0,
            array_proto: None,
            object_proto: None,
            array_proto_shape: ShapeId::ROOT,
            object_proto_shape: ShapeId::ROOT,
            orig_ctor: None,
            orig_species_getter: None,
            ctor_bag: None,
            ctor_bag_shape: ShapeId::ROOT,
            ok: false,
        }
    }
}

/// Bitmask for indexing [`Vm::mega_prop_cache`].
#[cfg(feature = "jit")]
pub(crate) const MEGA_PROP_CACHE_MASK: u32 = (MEGA_PROP_CACHE_LEN as u32) - 1;
/// Set mask for the 2-way set-associative [`Vm::mega_prop_cache`] (2048 sets × 2 ways).
#[cfg(feature = "jit")]
pub(crate) const MEGA_PROP_SET_MASK: u32 = ((MEGA_PROP_CACHE_LEN / 2) as u32) - 1;
/// Multiplicative hash constant shared between Rust and Cranelift.
#[cfg(feature = "jit")]
pub(crate) const MEGA_PROP_HASH_MUL: u32 = 0x9e37_79b9;
/// Entry flag: own data property on a non-dict `HeapKind::Object`.
#[cfg(feature = "jit")]
pub(crate) const MEGA_FLAG_OWN_DATA: u32 = 1;
/// Entry flag: own data property is writable and receiver is not `globalThis`.
#[cfg(feature = "jit")]
pub(crate) const MEGA_FLAG_WRITABLE: u32 = 2;

/// Direct-mapped VM-wide cache entry mapping `(ShapeId, Atom)` to an own data slot,
/// prototype holder data slot, shape transition target, or absent-own-property proof.
#[cfg(feature = "jit")]
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MegaPropEntry {
    /// Exact full `ShapeId.0` (`ShapeId::ROOT == 0` is valid when `atom_plus_one != 0`).
    pub(crate) shape_id: u32,
    /// `atom.0 + 1` (`0` = empty).
    pub(crate) atom_plus_one: u32,
    /// Low 24 bits = `slot_idx`, high 8 bits = `MEGA_FLAG_*`.
    pub(crate) slot_and_flags: u32,
    /// Target `ShapeId.0` when `FLAG_TRANSITION` is set (`0` otherwise).
    pub(crate) new_shape_id: u32,
    /// Prototype holder arena cell index (`0` = own property on receiver; non-zero = prototype holder).
    pub(crate) holder_cell: u32,
    /// Prototype epoch (`RealmState::for_in_proto_ver`) at which a `FLAG_PROTO_DATA` entry was recorded.
    pub(crate) proto_epoch: u32,
    /// Padding to keep `MegaPropEntry` 32 bytes (power of two for shift indexing).
    pub(crate) _pad: [u32; 2],
}

#[cfg(feature = "jit")]
impl MegaPropEntry {
    pub(crate) const FLAG_OWN_DATA: u32 = MEGA_FLAG_OWN_DATA;
    pub(crate) const FLAG_WRITABLE: u32 = MEGA_FLAG_WRITABLE;
    pub(crate) const FLAG_TRANSITION: u32 = 4;
    pub(crate) const FLAG_OWN_ABSENT: u32 = 8;
    pub(crate) const FLAG_PROTO_DATA: u32 = 16;
    pub(crate) const FLAG_CHAIN_ABSENT: u32 = 32;
    pub(crate) const SLOT_MASK: u32 = 0x00ff_ffff;
    pub(crate) const FLAGS_SHIFT: u32 = 24;
}

#[cfg(feature = "jit")]
const _: () = assert!(std::mem::size_of::<MegaPropEntry>() == 32);

/// Computes the base slot index (`set * 2`) of the 2-way set for `(shape_id, atom_plus_one)`.
#[cfg(feature = "jit")]
#[inline]
pub(crate) const fn mega_prop_set_base(shape_id: u32, atom_plus_one: u32) -> usize {
    (((shape_id.wrapping_mul(MEGA_PROP_HASH_MUL)) ^ atom_plus_one) as usize
        & (MEGA_PROP_SET_MASK as usize))
        << 1
}

/// Runtime telemetry reported by the VM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VmStats {
    /// Number of functions promoted to Tier-1.
    pub tier1_compilations: u64,
    /// Number of functions compiled to native machine code by the Cranelift JIT.
    pub native_jit_compilations: u64,
    /// Number of invocations executed through Cranelift-compiled native machine code.
    pub native_jit_executions: u64,
    /// Total inline property cache hits across all IC sites.
    pub ic_hits: u64,
    /// Total inline property cache misses across all IC sites.
    pub ic_misses: u64,
    /// Total completed mark-sweep garbage collection runs.
    pub gc_runs: u64,
    /// Total bytecode instructions executed.
    pub instructions_executed: u64,
    /// Total nanoseconds spent inside Cranelift JIT compilation (foreground + background).
    pub jit_compile_ns: u64,
    /// Foreground (main-thread blocking) nanoseconds spent in Cranelift compilation.
    pub jit_fg_compile_ns: u64,
    /// Background worker nanoseconds for completed jobs received by this VM.
    pub jit_bg_compile_ns: u64,
    /// Total nanoseconds spent in Cranelift compilation (foreground + background, excluding baseline).
    pub jit_cranelift_compile_ns: u64,
    /// Number of Cranelift compilations executed synchronously on the main thread.
    pub jit_fg_cranelift_compiles: u64,
    /// Background Tier-2 compilations successfully installed.
    pub jit_bg_installed: u64,
    /// Total background compilations discarded (sum of all `jit_bg_discard_*` counters).
    pub jit_bg_discarded: u64,
    /// Number of successful Tier-1 (non-optimized) JIT compilations.
    pub jit_tier1_compiles: u64,
    /// Number of successful Tier-2 (optimized) JIT compilations.
    pub jit_tier2_compiles: u64,
    /// Number of functions compiled through the typed SSA optimising compiler (`src/jit/opt`).
    pub opt_compiles: u64,
    /// Total compile time spent in the typed SSA optimising compiler (`src/jit/opt`), microseconds.
    pub opt_compile_us: u64,
    /// Number of Tier-2 functions compiled through the legacy Cranelift IR builder.
    pub legacy_tier2_compiles: u64,
    /// Total compile time spent in the legacy Tier-2 Cranelift IR builder, microseconds.
    pub legacy_tier2_compile_us: u64,
    /// Number of executions running SSA-optimised (`src/jit/opt`) native code.
    pub opt_runs: u64,
    /// Number of executions running legacy Tier-2 native code.
    pub legacy_tier2_runs: u64,
    /// Number of deoptimization exits taken from SSA-optimised compiled code.
    pub opt_deopts: u64,
    /// Number of functions refused by the typed SSA optimiser due to code length.
    pub opt_refused_code_len: u64,
    /// Number of functions refused by the typed SSA optimiser due to register count.
    pub opt_refused_reg_count: u64,
    /// Number of functions refused by the typed SSA optimiser for other reasons.
    pub opt_refused_other: u64,
    /// Number of successful Sparkplug-style baseline JIT compilations.
    pub jit_baseline_compiles: u64,
    /// Number of functions skipped by the baseline JIT profitability gate.
    pub jit_baseline_rejected: u64,
    /// Number of background compile jobs evicted from a full queue.
    pub jit_bg_evicted: u64,
    /// Background compilations discarded because a recorded validity cell changed.
    pub jit_bg_discard_cell_changed: u64,
    /// Background compilations discarded because the function proto was replaced or collected.
    pub jit_bg_discard_fn_replaced: u64,
    /// Background compilations discarded because `live_proto_ics` moved in memory.
    pub jit_bg_discard_ic_base_moved: u64,
    /// Background compilations discarded because a callee or embedded proto changed or died.
    pub jit_bg_discard_callee_changed: u64,
    /// Background compilations discarded because the job was evicted from a full queue.
    pub jit_bg_discard_evicted: u64,
    /// Background compilations discarded because installed code already beat or disabled the job.
    pub jit_bg_discard_superseded: u64,
    /// Background compilations discarded because the executable code cache had no room.
    pub jit_bg_discard_no_room: u64,
    /// Background compilations discarded because compilation returned unsupported or failed.
    pub jit_bg_discard_unsupported: u64,
    /// Number of failed JIT compilation attempts.
    pub jit_compile_failures: u64,
    /// Number of JIT compilations aborted by a caught Rust panic.
    pub jit_compile_panics: u64,
    /// Live executable JIT code bytes currently allocated in the VM's code arena.
    pub jit_code_bytes_in_use: usize,
    /// Number of compiles or background enqueues skipped before starting because the code cache had no room.
    pub jit_compiles_skipped_no_room: u64,
    /// Number of compiles that ran and failed at allocation or install because the code cache had no room.
    pub jit_compiles_failed_no_room: u64,
    /// Number of `reclaim_code` clean-up invocations.
    pub jit_code_cleanups: u64,
    /// Number of functions whose compiled code was evicted by clean-up.
    pub jit_code_evicted_fns: u64,
    /// Number of executable code slabs released back to the OS by clean-up.
    pub jit_code_slabs_released: u64,
    /// Number of lazily deferred inner function prototypes materialized on first call.
    pub lazy_compilations: u64,
    /// Total full GC cycles completed.
    pub gc_full_count: u64,
    /// Total minor GC cycles completed.
    pub gc_minor_count: u64,
    /// Total wall time spent in full GC (nanoseconds).
    pub gc_full_time_ns: u64,
    /// Total wall time spent in minor GC (nanoseconds).
    pub gc_minor_time_ns: u64,
    /// GC requests triggered by automatic nursery or full heap thresholds.
    pub gc_req_threshold: u64,
    /// GC requests triggered by exceeding the hard heap limit or OOM retry.
    pub gc_req_over_limit: u64,
    /// GC requests triggered by TypedArray / ArrayBuffer backing-store reservations.
    pub gc_req_buffer: u64,
    /// GC requests triggered by explicit embedder or host `collect_garbage` calls.
    pub gc_req_embedder: u64,
    /// GC requests triggered by executable code-cache reclamation (`reclaim_code`).
    pub gc_req_code_reclaim: u64,
    /// Live heap bytes immediately after the last full GC.
    pub gc_last_full_live_bytes: usize,
    /// Number of currently live function prototypes (`!is_dead()`).
    pub fn_ids_live: usize,
    /// Total length of `Vm::protos` (all allocated function ID slots).
    pub fn_ids_total: usize,
    /// Compiled-code entries into the `jit_construct` slow helper.
    pub jit_slow_construct: u64,
    /// Compiled-code entries into `jit_exec_single_op` for `SuperCall`/`SuperCallSpread`.
    pub jit_slow_super_call: u64,
    /// Compiled-code entries into `jit_call` where the callee is a `NativeCallable::Bound`.
    pub jit_slow_bound_call: u64,
    /// Compiled-code entries into `jit_call` where the callee is `Function.prototype.apply` or `Function.prototype.call`.
    pub jit_slow_apply: u64,
    /// Compiled-code entries into slow iterator helpers (`jit_iterator_next` or `jit_runtime_op(GetIterator)`).
    pub jit_slow_iter_step: u64,
    /// Generator/async resumes in `run_generator_frame` that fall back to the interpreter instead of running compiled baseline code.
    pub jit_slow_gen_resume: u64,
    /// Compiled-code `jit_concat_n` calls requiring slow `op_to_string` coercion (non-primitive, float, symbol, or object operands).
    pub jit_slow_concat_n: u64,
    /// Compiled-code exits to `jit_call` where the site IC is polymorphic or missed a mono target.
    pub jit_exit_call_poly_target: u64,
    /// Compiled-code exits to `jit_call` where the callee is `Function.prototype.call` or `apply`.
    pub jit_exit_call_fn_call_apply: u64,
    /// Compiled-code exits to `jit_call` or `jit_call_host_method` for a native callee (excluding bound/call/apply).
    pub jit_exit_call_native: u64,
    /// Compiled-code exits to `jit_call` where the callee is a `NativeCallable::Bound`.
    pub jit_exit_call_bound: u64,
    /// Compiled-code exits to `jit_call` for a JS closure where `call_compiled` returned `None`.
    pub jit_exit_call_not_compiled: u64,
    /// Compiled-code exits to `jit_call` where the call IC was uninitialized/cold or absent.
    pub jit_exit_call_cold_ic: u64,
    /// Compiled-code exits to `jit_call` for a JS closure matching the mono IC with no direct target linked.
    pub jit_exit_call_no_direct_target: u64,
    /// Compiled-code exits to `jit_call` for a JS closure with `try`/`with` handlers.
    pub jit_exit_call_has_try: u64,
    /// Compiled-code exits to `jit_call` for a JS closure with a rest parameter.
    pub jit_exit_call_has_rest: u64,
    /// Compiled-code exits to `jit_call` for a JS closure that uses `arguments`.
    pub jit_exit_call_uses_arguments: u64,
    /// Compiled-code exits to `jit_call` for a class constructor.
    pub jit_exit_call_class_ctor: u64,
    /// Compiled-code exits to `jit_call` for a `Proxy` callee.
    pub jit_exit_call_proxy: u64,
    /// Compiled-code exits to `jit_call` for a non-callable value.
    pub jit_exit_call_non_callable: u64,
    /// Compiled-code exits to `jit_call_spread` (`CallSpread`, `CallMethodSpread`, `ConstructSpread`).
    pub jit_exit_call_spread: u64,
    /// Compiled-code exits to `jit_construct` or `jit_exec_single_op(SuperCall/SuperCallSpread)`.
    pub jit_exit_construct_slow: u64,
    /// Compiled-code exits to `jit_set_prop` that invoked a public JS setter.
    pub jit_exit_setter_public: u64,
    /// Compiled-code exits to `jit_set_private` that invoked a private JS setter.
    pub jit_exit_setter_private: u64,
    /// Compiled-code exits to `jit_get_prop` that invoked a public JS getter.
    pub jit_exit_getter_public: u64,
    /// Compiled-code exits to `jit_get_private` that invoked a private JS getter.
    pub jit_exit_getter_private: u64,
    /// Compiled-code exits to `jit_get_private` (method) or `jit_has_private` (`#v in o`).
    pub jit_exit_private_method_or_in: u64,
    /// Compiled-code exits to `jit_make_closure`.
    pub jit_exit_closure_create: u64,
    /// Compiled-code exits to `jit_alloc_rest_array`.
    pub jit_exit_rest_array_alloc: u64,
    /// Calls to `begin_jit_entry` while already inside JIT execution (`jit_ctx_depth > 0`).
    pub jit_exit_reentry_from_jit: u64,
    /// Call sites inlined by Cranelift during compilation.
    pub jit_calls_inlined: u64,
    /// Call sites not inlined because the call IC had no feedback.
    pub jit_inline_refused_no_feedback: u64,
    /// Call sites not inlined because the call IC target was not a JS prototype.
    pub jit_inline_refused_not_js_proto: u64,
    /// Call sites not inlined because the callee prototype snapshot was unavailable.
    pub jit_inline_refused_no_snapshot: u64,
    /// Call sites not inlined because the callee failed the pure-inlining check.
    pub jit_inline_refused_not_pure: u64,
    /// Call sites not inlined because the caller is a large non-optimized function.
    pub jit_inline_refused_large_fn_no_opt: u64,
    /// Call sites not inlined because the caller's inline budget was exhausted.
    pub jit_inline_refused_budget: u64,
    /// Polymorphic call targets skipped because the site exceeded the inline poly arm cap.
    pub jit_inline_refused_poly_cap: u64,
    /// Number of script/indirect-eval/`new Function` cache hits.
    pub script_cache_hits: u64,
    /// Number of script/indirect-eval/`new Function` cache misses.
    pub script_cache_misses: u64,
    /// Total bytes retained by cached scripts (metadata + bytecode/proto external; excludes JIT native code).
    pub script_cache_bytes: u64,
    /// Number of cached script entries evicted due to script cache cap or heap pressure.
    pub script_cache_evictions: u64,
}

/// Reason a garbage collection cycle was requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GcReason {
    /// Automatic nursery/full threshold trigger (`gc_safepoint` / `collect_garbage_auto`).
    Threshold,
    /// Over-hard-limit or OOM retry trigger.
    OverLimit,
    /// TypedArray / ArrayBuffer backing-store reservation trigger.
    Buffer,
    /// Explicit embedder or host `collect_garbage` call.
    Embedder,
    /// Executable code-cache reclamation trigger (`reclaim_code`).
    #[cfg(feature = "jit")]
    CodeReclaim,
}

/// Read-only snapshot of internal VM and GC memory usage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MemoryBreakdown {
    /// Number of usable arena blocks currently backing allocated cells.
    pub arena_blocks_count: u32,
    /// Total number of block metadata slots in the arena.
    pub arena_total_blocks: u32,
    /// Virtual capacity of the word arena in bytes.
    pub arena_capacity_bytes: u64,
    /// Bytes covered by currently active arena blocks (`arena_blocks_count * BLOCK_BYTES`).
    pub arena_committed_bytes: u64,
    /// Allocated capacity of the GC block metadata table in bytes.
    pub arena_meta_bytes: u64,
    /// Exact bytes held by allocated cells inside the arena.
    pub arena_live_bytes: u64,
    /// Tracked non-arena side-table bytes (arrays, strings, buffers, maps, sets, dicts).
    pub side_tables_bytes: usize,
    /// Allocated capacity of the embedder slot table in bytes (`0` until first use).
    pub embedder_slots_cap_bytes: usize,
    /// Allocated capacity of the VM register stack in bytes.
    pub reg_stack_cap_bytes: usize,
    /// Executable JIT code bytes allocated in the VM's code arena (`0` without `jit`).
    pub compiled_code_bytes: usize,
    /// Number of hidden-class shapes registered in the VM's shape table.
    pub shapes_count: usize,
    /// Total number of completed full garbage collections.
    pub gc_count: u64,
}

/// Timing and root-count breakdown for a single minor garbage collection cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MinorGcProfile {
    /// Total wall time of the minor GC cycle in nanoseconds.
    pub total_ns: u64,
    /// Time spent gathering roots in nanoseconds.
    pub roots_ns: u64,
    /// Time spent inside `Heap::collect_minor_garbage` (remembered set + mark + sweep) in nanoseconds.
    pub collect_ns: u64,
    /// Time spent inside `finish_gc_sweep` (weak tables + dirty ICs) in nanoseconds.
    pub finish_ns: u64,
    /// Total number of root values pushed into the minor-GC root vector.
    pub total_roots: usize,
    /// Dirty `proto_str_cache` prototype rows visited.
    pub dirty_str_cache_protos: usize,
    /// Dirty `native_props` entries visited.
    pub dirty_native_props: usize,
    /// Dirty `native_protos` entries visited.
    pub dirty_native_protos: usize,
    /// Dirty `natives` entries visited.
    pub dirty_natives: usize,
    /// Root values contributed by `proto_str_cache`.
    pub roots_proto_str_cache: usize,
    /// Root values contributed by `native_props`.
    pub roots_native_props: usize,
    /// Root values contributed by `native_protos`.
    pub roots_native_protos: usize,
    /// Root values contributed by `natives`.
    pub roots_natives: usize,
    /// Number of young objects reclaimed by the cycle.
    pub reclaimed: usize,
}

/// Configuration knobs for creating a [`Vm`] or [`Realm`](crate::runtime::Realm).
pub struct VmConfig {
    /// Maximum heap limit in bytes, enforced at GC safepoints after collection.
    /// Live memory may transiently reach up to twice this cap between safepoints.
    pub max_heap_bytes: usize,
    /// Optional cap in bytes for the per-VM script cache (`None` = default `min(32 MiB, max_heap_bytes / 8)`, `Some(0)` = disabled).
    pub max_script_cache_bytes: Option<usize>,
    /// Cooperative fuel budget decremented on calls and loop back-edges.
    pub fuel: u64,
    /// Hotness count required to promote a function to Tier-1.
    pub hot_threshold: u32,
    /// Hotness count required to compile a function with the baseline JIT (`0` or `u32::MAX` disables).
    pub baseline_threshold: u32,
    /// Hotness count required to JIT-compile a loop-free function (default: `DEFAULT_HOT_THRESHOLD * 16`).
    pub jit_loop_free_threshold: u32,
    /// 1-second reset-window CPU time budget (ns/s) for speculative non-OSR Tier-2 compiles.
    pub sync_tier2_budget_ns_per_sec: u64,
    /// Whether JIT compilation runs synchronously on the main thread (default `false`: uses background worker pool).
    pub sync_jit: bool,
    /// Maximum JavaScript call-stack depth before raising `RangeError`.
    pub max_call_depth: usize,
    /// Native OS thread stack size budget in bytes for the stack guard (`0` = default 8 MiB).
    pub max_native_stack_bytes: usize,
    /// Maximum executable JIT code bytes allocated by this VM's `CodeArena` (default: 64 MiB).
    pub max_jit_code_bytes: usize,
    /// Expose the experimental `ShadowRealm` global in every realm (default: `false`,
    /// matching V8's `--harmony-shadow-realm` flag).
    pub shadow_realm: bool,
    /// Run a full GC at every collecting allocation (for testing).
    pub gc_stress: bool,
    /// Number of stress checks between stress GCs when `gc_stress` is `true` (default: `1`).
    ///
    /// Values `< 1` are treated as `1`, preserving the default behavior of triggering a stress GC
    /// on every qualifying check.
    pub gc_stress_interval: u32,
}

impl std::fmt::Debug for VmConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VmConfig")
            .field("max_heap_bytes", &self.max_heap_bytes)
            .field("max_script_cache_bytes", &self.max_script_cache_bytes)
            .field("fuel", &self.fuel)
            .field("hot_threshold", &self.hot_threshold)
            .field("baseline_threshold", &self.baseline_threshold)
            .field("jit_loop_free_threshold", &self.jit_loop_free_threshold)
            .field(
                "sync_tier2_budget_ns_per_sec",
                &self.sync_tier2_budget_ns_per_sec,
            )
            .field("sync_jit", &self.sync_jit)
            .field("max_call_depth", &self.max_call_depth)
            .field("max_native_stack_bytes", &self.max_native_stack_bytes)
            .field("max_jit_code_bytes", &self.max_jit_code_bytes)
            .field("shadow_realm", &self.shadow_realm)
            .field("gc_stress", &self.gc_stress)
            .field("gc_stress_interval", &self.gc_stress_interval)
            .finish()
    }
}

impl Default for VmConfig {
    fn default() -> Self {
        Self {
            max_heap_bytes: DEFAULT_MAX_HEAP_BYTES,
            max_script_cache_bytes: None,
            fuel: DEFAULT_FUEL,
            hot_threshold: DEFAULT_HOT_THRESHOLD,
            baseline_threshold: if cfg!(all(
                feature = "jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )) {
                DEFAULT_BASELINE_THRESHOLD
            } else {
                u32::MAX
            },
            jit_loop_free_threshold: DEFAULT_HOT_THRESHOLD * 16,
            sync_tier2_budget_ns_per_sec: 20_000_000,
            sync_jit: false,
            max_call_depth: DEFAULT_MAX_CALL_DEPTH,
            max_native_stack_bytes: 0,
            max_jit_code_bytes: 64 * 1024 * 1024,
            shadow_realm: false,
            gc_stress: false,
            gc_stress_interval: 1,
        }
    }
}

/// Thread-safe handle used to request cooperative termination of a VM turn.
///
/// The backing atomic word stores `(turn << 1) | stop_bit`:
/// - Bit `0` is `1` when a stop has been requested for the active turn.
/// - Bits `1..64` hold the monotonically increasing turn identifier.
///
/// Packing both into one `AtomicU64` lets compiled code check for a stop with
/// a single load and bit-test, and lets [`StopHandle::request_stop`] ignore
/// stale turn identifiers atomically without racing with `begin_turn`.
#[derive(Clone, Debug)]
pub struct StopHandle {
    state: std::sync::Arc<std::sync::atomic::AtomicU64>,
}

impl StopHandle {
    /// Requests that the VM stop executing `turn`.
    ///
    /// Returns `true` if `turn` is the active turn and had not already been stopped.
    /// Requests for older, inactive, or already-stopped turns do nothing and return `false`.
    #[inline]
    pub fn request_stop(&self, turn: u64) -> bool {
        use std::sync::atomic::Ordering;
        let expected = turn << 1;
        self.state
            .compare_exchange(expected, expected | 1, Ordering::Release, Ordering::Relaxed)
            .is_ok()
    }

    /// Returns `true` if a stop has been requested for `turn`.
    #[inline]
    pub fn is_stop_requested(&self, turn: u64) -> bool {
        use std::sync::atomic::Ordering;
        self.state.load(Ordering::Relaxed) == ((turn << 1) | 1)
    }
}

/// Host callback signature registered via `Realm::register_host_fn`.
///
/// [`JsValue`] handles are GC-managed and not automatically rooted across JS calls or
/// allocations. Root temporary locals with [`Vm::with_gc_roots`], keep long-lived references
/// via [`Vm::alloc_host_method_rooted`] or host object properties, or store them in a JS
/// object/array reachable from globals.
pub type HostFn = Box<dyn Fn(&mut Vm, &[JsValue]) -> EcmaResult<JsValue>>;

/// Host method or constructor callback receiving `this` explicitly.
///
/// [`JsValue`] handles are GC-managed and not automatically rooted across JS calls or
/// allocations. Root temporary locals with [`Vm::with_gc_roots`], keep long-lived references
/// via [`Vm::alloc_host_method_rooted`] or host object properties, or store them in a JS
/// object/array reachable from globals.
pub type HostMethodFn = Box<dyn Fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>>;

/// Builds the script object for an [`EcmaError::Host`] from its name and message.
pub type HostErrorFactory = fn(&mut Vm, &str, &str) -> EcmaResult<JsValue>;

struct HostErrorFactoryState(HostErrorFactory);

/// Re-entrant host function pointer receiving the callee handle, `this`, and arguments.
///
/// [`JsValue`] handles are GC-managed and not automatically rooted across JS calls or
/// allocations. Root temporary locals with [`Vm::with_gc_roots`], keep long-lived references
/// via [`Vm::alloc_host_method_rooted`] or host object properties, or store them in a JS
/// object/array reachable from globals.
pub type HostDataFn = fn(&mut Vm, Handle, JsValue, &[JsValue]) -> EcmaResult<JsValue>;

/// Shared, re-entrant host callback stored inside [`NativeCallable`].
pub(crate) type HostFnRc = std::rc::Rc<dyn Fn(&mut Vm, &[JsValue]) -> EcmaResult<JsValue>>;

/// Shared, re-entrant host method callback stored inside [`NativeCallable`].
pub(crate) type HostMethodFnRc =
    std::rc::Rc<dyn Fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>>;

/// Saved depth mark for both `Vm::temp_roots` and `Vm::rooted_vecs`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RootMark {
    temp_len: usize,
    vecs_len: usize,
}

/// Handle to a GC-rooted `Vec<JsValue>` stored in `Vm::rooted_vecs`.
///
/// The backing slot is traced during GC and automatically truncated when the enclosing
/// `Vm::restore_roots` runs.
pub(crate) struct RootedVec {
    slot: usize,
}

impl RootedVec {
    #[inline]
    pub(crate) fn new(vm: &mut Vm) -> Self {
        let slot = vm.rooted_vecs.len();
        vm.rooted_vecs.push(Vec::new());
        Self { slot }
    }

    #[inline]
    pub(crate) fn with_capacity(vm: &mut Vm, cap: usize) -> Self {
        let slot = vm.rooted_vecs.len();
        vm.rooted_vecs.push(Vec::with_capacity(cap));
        Self { slot }
    }

    #[inline]
    pub(crate) fn push(&mut self, vm: &mut Vm, val: JsValue) {
        if let Some(vec) = vm.rooted_vecs.get_mut(self.slot) {
            vec.push(val);
        }
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, vm: &mut Vm, vals: &[JsValue]) {
        if let Some(vec) = vm.rooted_vecs.get_mut(self.slot) {
            vec.extend_from_slice(vals);
        }
    }

    #[inline]
    pub(crate) fn len(&self, vm: &Vm) -> usize {
        vm.rooted_vecs.get(self.slot).map_or(0, Vec::len)
    }

    #[inline]
    pub(crate) fn is_empty(&self, vm: &Vm) -> bool {
        vm.rooted_vecs.get(self.slot).is_none_or(Vec::is_empty)
    }

    #[inline]
    pub(crate) fn get(&self, vm: &Vm, idx: usize) -> Option<JsValue> {
        vm.rooted_vecs.get(self.slot)?.get(idx).copied()
    }

    #[inline]
    pub(crate) fn set(&mut self, vm: &mut Vm, idx: usize, val: JsValue) {
        if let Some(slot) = vm
            .rooted_vecs
            .get_mut(self.slot)
            .and_then(|v| v.get_mut(idx))
        {
            *slot = val;
        }
    }

    #[inline]
    pub(crate) fn pop(&mut self, vm: &mut Vm) -> Option<JsValue> {
        vm.rooted_vecs.get_mut(self.slot)?.pop()
    }

    #[inline]
    pub(crate) fn as_slice<'a>(&self, vm: &'a Vm) -> &'a [JsValue] {
        vm.rooted_vecs.get(self.slot).map_or(&[], Vec::as_slice)
    }

    #[inline]
    pub(crate) fn take(self, vm: &mut Vm) -> Vec<JsValue> {
        vm.rooted_vecs
            .get_mut(self.slot)
            .map_or_else(Vec::new, std::mem::take)
    }
}

/// V8-style fast-path host method callback bypassing frame push and root-stack overhead.
///
/// Returning with `*out_status == 0` commits the returned NaN-boxed `u64` value directly.
/// Any non-zero `*out_status` triggers a transparent fallback to the paired slow `HostMethodFn`.
/// `args_ptr` may be null when `argc == 0` and must not be dereferenced when `argc == 0`.
pub type FastHostFn = unsafe extern "C" fn(
    user_data: *mut std::ffi::c_void,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    embedder_slots: *mut u64,
    embedder_slots_len: usize,
    out_status: *mut i32,
) -> u64;

/// Registration descriptor for a V8-style fast-path host method.
pub struct FastHostSpec {
    /// Fast-path callback invoked on monomorphic hits when `expected_argc` matches.
    pub func: FastHostFn,
    /// Opaque embedder pointer passed as the first argument to `func` and `user_data_drop`.
    pub user_data: *mut std::ffi::c_void,
    /// Optional destructor invoked once when the owning [`Vm`] is dropped.
    pub user_data_drop: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    /// Required argument count for the fast path (`u8::MAX` accepts any argument count).
    pub expected_argc: u8,
}

/// V8-style fast-path host getter callback bypassing frame push and root-stack overhead.
///
/// Returning with `*out_status == 0` commits the returned NaN-boxed `u64` value directly.
/// Any non-zero `*out_status` triggers a transparent fallback to the paired slow `HostMethodFn`.
pub type FastGetterFn = unsafe extern "C" fn(
    user_data: *mut std::ffi::c_void,
    this_bits: u64,
    embedder_slots: *mut u64,
    embedder_slots_len: usize,
    out_status: *mut i32,
) -> u64;

/// Registration descriptor for a V8-style fast-path host getter.
pub struct FastGetterSpec {
    /// Fast-path getter callback invoked on prototype accessor IC hits.
    pub func: FastGetterFn,
    /// Opaque embedder pointer passed as the first argument to `func` and `user_data_drop`.
    pub user_data: *mut std::ffi::c_void,
    /// Optional destructor invoked once when the owning [`Vm`] is dropped.
    pub user_data_drop: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
}

/// Internal native function implementation.
pub(crate) type BuiltinFn = fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>;

/// Stored native callable variant.
pub(crate) enum NativeCallable {
    Builtin(BuiltinFn, Option<crate::ic::BuiltinId>),
    Host(HostFnRc),
    HostMethod(HostMethodFnRc),
    HostWithData(HostDataFn),
    HostMethodFast {
        f: HostMethodFnRc,
        fast_id: u32,
    },
    HostGetterFast {
        f: HostMethodFnRc,
        fast_getter_id: u32,
    },
    HostCtor {
        ctor: HostMethodFnRc,
        prototype: Handle,
    },
    /// Stateless built-in constructor (`Copy` fn pointer, re-entrancy safe).
    BuiltinCtor {
        ctor: BuiltinFn,
        prototype: Handle,
    },
    Bound {
        target: JsValue,
        this_arg: JsValue,
        bound_args: Vec<JsValue>,
    },
    /// Wrapped function exotic object of a `ShadowRealm` boundary.
    Wrapped {
        target: JsValue,
    },
    /// Built-in Promise `resolve` function created by `new Promise(executor)`.
    PromiseResolve {
        promise: Handle,
        resolved: std::rc::Rc<std::cell::Cell<bool>>,
    },
    /// Built-in Promise `reject` function created by `new Promise(executor)`.
    PromiseReject {
        promise: Handle,
        resolved: std::rc::Rc<std::cell::Cell<bool>>,
    },
    /// Built-in `Promise.all` element fulfillment callback for the default builtin `Promise`.
    PromiseAllFulfill {
        cap_promise: Handle,
        results_arr: Handle,
        index: u32,
        remaining: std::rc::Rc<std::cell::Cell<usize>>,
        already_called: std::cell::Cell<bool>,
    },
    /// Built-in `Promise.all` rejection callback for the default builtin `Promise`.
    PromiseAllReject {
        cap_promise: Handle,
    },
    /// Reclaimed slot whose `HeapObject::NativeFn` was swept by major GC.
    Dead,
}

/// Queued microtask job executed in FIFO order by `drain_microtasks`.
#[derive(Debug, Clone)]
pub enum Microtask {
    /// Invokes a promise reaction handler and settles `result_promise`.
    RunReaction {
        /// Derived promise to settle.
        result_promise: Handle,
        /// Optional callback function.
        handler: Option<JsValue>,
        /// Fulfillment value or rejection reason.
        value: JsValue,
        /// `true` if settling from a fulfillment, `false` from rejection.
        is_fulfill: bool,
        /// Realm in which the reaction runs.
        realm: RealmId,
    },
    /// Invokes a standalone callback with no arguments (e.g. `queueMicrotask`).
    RunCallback(JsValue),
    /// Resumes a suspended `async` function frame after its awaited promise settles.
    ResumeAsync {
        /// Identifier of the saved continuation in `Vm::async_continuations`.
        continuation_id: u64,
        /// Fulfillment value or rejection reason.
        value: JsValue,
        /// `true` if resumed by fulfillment, `false` by rejection.
        is_fulfill: bool,
    },
    /// Runs a `FinalizationRegistry` cleanup callback for a reclaimed target.
    RunFinalizer {
        /// Registered cleanup callback.
        callback: JsValue,
        /// Held value associated with the reclaimed target.
        held_value: JsValue,
    },
    /// Runs an ECMA-262 `PromiseResolveThenableJob` on a custom thenable.
    ResolveThenable {
        /// Pending promise to settle.
        promise: Handle,
        /// Thenable receiver passed as `this`.
        thenable: JsValue,
        /// Callable `then` method retrieved from `thenable`.
        then_fn: JsValue,
    },
    /// Settles `promise` like the native promise it adopted. Stands for the pair of
    /// resolving functions a `PromiseResolveThenableJob` would register.
    ForwardPromise {
        /// Pending promise to settle.
        promise: Handle,
        /// Fulfillment value or rejection reason of the adopted promise.
        value: JsValue,
        /// `true` if settling from a fulfillment, `false` from rejection.
        is_fulfill: bool,
    },
    /// Runs an internal async generator reaction.
    AsyncGen {
        /// Derived promise settled by the job's outcome, if anything observes it.
        result: Option<Handle>,
        /// Generator the job continues.
        generator: Handle,
        /// What to do with the settlement.
        job: crate::heap::AsyncGenJob,
        /// Fulfillment value or rejection reason.
        value: JsValue,
        /// `true` if settling from a fulfillment, `false` from rejection.
        is_fulfill: bool,
    },
    /// Stores one fulfilled element of the built-in `Promise.all`.
    AllElement {
        /// Capability promise of the `Promise.all` call.
        cap_promise: Handle,
        /// Result array.
        results: Handle,
        /// Element index in `results`.
        index: u32,
        /// Count of elements not yet fulfilled.
        remaining: std::rc::Rc<std::cell::Cell<usize>>,
        /// Fulfillment value or rejection reason of the element.
        value: JsValue,
        /// `true` for a fulfilled element, `false` for a rejected one.
        is_fulfill: bool,
    },
}

/// Outcome returned when a call frame exits the dispatch loop.
#[derive(Debug)]
pub(crate) enum FrameExit {
    /// Normal return with a value.
    Return(JsValue),
    /// Suspended at a pending `await`; outer promise is already wired to resume.
    SuspendedAsync(Handle),
    /// Suspended at a `yield` expression inside a generator.
    SuspendedYield { value: JsValue, dst: u16 },
}

/// Saved state of an `async` function frame suspended on a pending `Promise`.
#[derive(Debug)]
pub(crate) struct AsyncContinuation {
    pub(crate) frame: SavedFrame,
    pub(crate) regs: Vec<JsValue>,
    pub(crate) dst: u16,
    pub(crate) result_promise: Handle,
    /// Owning generator handle when suspended inside an `async function*`.
    pub(crate) generator: Option<Handle>,
    /// Execution realm of the suspended async function.
    pub(crate) realm: RealmId,
}

/// Exception handler record inside a frame's [`FrameExtras`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct TryHandler {
    pub(crate) catch_target: u32,
    pub(crate) catch_reg: u16,
    pub(crate) finally_target: u32,
    pub(crate) with_depth: usize,
    /// Frame context at `try` entry, restored when the handler runs.
    pub(crate) context: Option<Handle>,
}

impl TryHandler {
    /// Converts to the form a suspended generator stores.
    pub(crate) fn into_saved(self) -> (u32, u16, u32, Option<Handle>, usize) {
        (
            self.catch_target,
            self.catch_reg,
            self.finally_target,
            self.context,
            self.with_depth,
        )
    }

    /// Converts from the form a suspended generator stores.
    pub(crate) fn from_saved(saved: (u32, u16, u32, Option<Handle>, usize)) -> Self {
        let (catch_target, catch_reg, finally_target, context, with_depth) = saved;
        Self {
            catch_target,
            catch_reg,
            finally_target,
            with_depth,
            context,
        }
    }
}

/// Calling function's context for a direct `eval`.
pub(crate) struct DirectEvalCtx {
    pub(crate) strict: bool,
    pub(crate) allow_super_property: bool,
    pub(crate) allow_super_call: bool,
    pub(crate) allow_new_target: bool,
    pub(crate) in_class_field_init: bool,
    /// Bindings visible at the call, if there are any besides globals.
    pub(crate) env: Option<std::sync::Arc<crate::bytecode::EvalEnv>>,
    pub(crate) this_val: JsValue,
    pub(crate) new_target: JsValue,
    /// Calling function.
    pub(crate) callee: JsValue,
    /// Calling frame's own lexical context, if it has one.
    pub(crate) frame_context: Option<Handle>,
    /// Objects of the `with` statements around the call, outermost first.
    pub(crate) with_stack: Vec<JsValue>,
}

/// Cached byte offsets from the most recent successful `RegExp` match, backing
/// lazy legacy static getters (`RegExp.lastMatch`, `RegExp.leftContext`, `RegExp.$1`..`$9`, etc.).
#[derive(Debug, Clone)]
pub(crate) struct LastRegExpMatch {
    pub(crate) input: Handle,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) groups: [Option<(usize, usize)>; 10],
    pub(crate) last_paren: Option<(usize, usize)>,
    pub(crate) pending_regex: Option<(std::sync::Arc<regexr::Regex>, usize)>,
    pub(crate) utf16_offsets: bool,
}

/// Byte-span pair for a regex capture group (`None` if unmatched).
pub(crate) type OptCaptureSpan = Option<(usize, usize)>;

pub(crate) const LAST_REGEXP_HIT_CACHE_LEN: usize = 16;

/// Direct-mapped zero-alloc cache entry for recent regex hits keyed by `(regex_ptr, bytes/input, start_byte)`.
/// Cleared on every GC cycle (Minor and Major) so `input` is never dangling.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LastRegexpHit {
    pub(crate) regex_ptr: usize,
    pub(crate) input: Handle,
    pub(crate) start_byte: usize,
    pub(crate) key_len: u8,
    pub(crate) key_bytes: [u8; 32],
    pub(crate) matched: bool,
    pub(crate) has_spans: bool,
    pub(crate) spans_len: u8,
    pub(crate) spans: [OptCaptureSpan; 8],
}

/// Entry in the V8-style 256-slot content-keyed `RegExpResultsCache`.
/// Stores keys up to 32 bytes and up to 8 capture spans inline with zero heap allocation.
#[derive(Debug, Clone)]
pub(crate) struct RegExpResultCacheEntry {
    pub(crate) regex: std::sync::Arc<regexr::Regex>,
    pub(crate) start_byte: usize,
    pub(crate) key_len: u8,
    pub(crate) key_bytes: [u8; 32],
    pub(crate) key_overflow: Option<Box<str>>,
    pub(crate) matched: bool,
    pub(crate) has_spans: bool,
    pub(crate) spans_len: u8,
    pub(crate) spans_inline: [OptCaptureSpan; 8],
    pub(crate) spans_overflow: Option<Box<[OptCaptureSpan]>>,
}

impl RegExpResultCacheEntry {
    #[inline]
    fn key_eq(&self, input: &str) -> bool {
        if let Some(overflow) = &self.key_overflow {
            overflow.as_ref() == input
        } else {
            let len = self.key_len as usize;
            len == input.len() && &self.key_bytes[..len] == input.as_bytes()
        }
    }

    #[inline]
    fn spans_slice(&self) -> Option<&[OptCaptureSpan]> {
        if !self.has_spans {
            None
        } else if let Some(overflow) = &self.spans_overflow {
            Some(overflow.as_ref())
        } else {
            Some(&self.spans_inline[..self.spans_len as usize])
        }
    }
}

#[inline]
fn regexp_cache_slot(
    regex: &std::sync::Arc<regexr::Regex>,
    input: &str,
    start_byte: usize,
) -> usize {
    let mut h: u64 = 0xcbf29ce484222325;
    h ^= std::sync::Arc::as_ptr(regex) as usize as u64;
    h = h.wrapping_mul(0x100000001b3);
    h ^= start_byte as u64;
    h = h.wrapping_mul(0x100000001b3);
    for &b in input.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    (h ^ (h >> 16)) as usize & 255
}

/// Looks up a 256-slot content-keyed `RegExpResultsCache` slice for `(regex, input, start_byte)`.
#[inline]
pub(crate) fn lookup_regexp_results_cache_slice<'a>(
    cache: &'a [Option<RegExpResultCacheEntry>],
    regex: &std::sync::Arc<regexr::Regex>,
    input: &str,
    start_byte: usize,
) -> Option<(bool, Option<&'a [OptCaptureSpan]>)> {
    if cache.is_empty() || input.len() > 128 {
        return None;
    }
    let slot = regexp_cache_slot(regex, input, start_byte);
    let entry = cache.get(slot)?.as_ref()?;
    if std::sync::Arc::ptr_eq(&entry.regex, regex)
        && entry.start_byte == start_byte
        && entry.key_eq(input)
    {
        Some((entry.matched, entry.spans_slice()))
    } else {
        None
    }
}

/// `#[repr(C)]` entry in the epoch-gated `GetGlobal` inline cache.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GlobalIcEntry {
    /// Global epoch at which `value` was cached (`0` means empty/invalid).
    pub epoch: u64,
    /// Cached raw NaN-boxed `JsValue`.
    pub value: JsValue,
}

/// Per-realm flat array of script-level `let`/`const`/`class` lexical binding cells.
#[derive(Default)]
pub(crate) struct GlobalLexTable {
    /// Dense array of 16-byte cells directly indexed by `GlobalIcSlot::lex_slot`.
    pub(crate) cells: Vec<crate::ic::GlobalLexCell>,
    /// Mapping from binding name to slot index inside `cells`.
    pub(crate) slots: FxHashMap<String, u32>,
}

/// Initial wait in milliseconds before retrying code cache clean-up while full.
#[cfg(feature = "jit")]
pub(crate) const CODE_RECLAIM_INITIAL_WAIT_MS: u64 = 500;
/// Maximum backed-off wait in milliseconds between timer-triggered code clean-ups.
#[cfg(feature = "jit")]
pub(crate) const CODE_RECLAIM_MAX_WAIT_MS: u64 = 8_000;
/// Bitmask for checking the clock every 4,096 refused compiles while `code_cache_full` is set.
#[cfg(feature = "jit")]
pub(crate) const CODE_RECLAIM_CHECK_MASK: u64 = 4_095;

#[cfg(feature = "jit")]
pub(crate) fn default_jit_clock_ms() -> u64 {
    static START: std::sync::LazyLock<std::time::Instant> =
        std::sync::LazyLock::new(std::time::Instant::now);
    u64::try_from(START.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Lightweight snapshot of an active native/built-in call for stack trace interleaving.
#[derive(Clone, Copy)]
pub(crate) struct NativeFrameEntry {
    pub(crate) frame_depth: usize,
    pub(crate) callee_handle: Handle,
    pub(crate) this_val: JsValue,
    pub(crate) is_ctor: bool,
}

/// Captured stack frames saved at throw time before unwinding pops frames.
#[derive(Default)]
#[allow(clippy::large_enum_variant)]
pub(crate) enum PendingErrorFrames {
    #[default]
    None,
    Captured(Option<crate::builtins::CapturedFrames>),
}

/// Core ECMAScript execution engine.
pub struct Vm {
    /// Bounded mark-sweep heap.
    pub heap: Heap,
    /// Hidden-class transition table.
    pub shapes: ShapeTable,
    /// Keys of well-known names, interned in `shapes.atoms`.
    pub(crate) wk: crate::vm::wellknown::WellKnown,
    /// Reusable buffer for a `Map` or `Set` string key while the collection is borrowed.
    pub(crate) key_scratch: String,
    /// Emptied register buffers of resumed `async` frames, reused by the next `await`.
    pub(crate) reg_pool: Vec<Vec<JsValue>>,
    /// Compiled function prototypes.
    pub(crate) protos: Vec<FunctionProto>,
    /// Free-list of reclaimed dead indices in [`Vm::protos`] available for reuse.
    pub(crate) free_protos: Vec<u32>,
    /// Dead indices in [`Vm::protos`] waiting for live or retired compiled code that embeds them to drop.
    #[cfg(feature = "jit")]
    pub(crate) pinned_dead_protos: Vec<u32>,
    /// Monotonic generation counter per `proto_id` (bumped on reclaim; never shrunk).
    pub(crate) proto_generations: Vec<u32>,
    /// Indices of currently live slots in [`Vm::protos`].
    pub(crate) live_protos: Vec<u32>,
    /// Tracked external-memory bytes per `proto_id` (parallel to [`Vm::protos`]).
    pub(crate) proto_external_bytes: Vec<usize>,
    /// Prototype IDs whose inline caches may reference a young GC cell.
    pub(crate) ic_young_protos: Vec<u32>,
    /// Dedup bit-vec indexed by `proto_id` for [`Vm::ic_young_protos`].
    pub(crate) ic_young_seen: Vec<bool>,
    /// Monotonic epoch bumped on every full GC for lazy sweeping of uncompiled proto ICs.
    pub(crate) full_gc_ic_epoch: u32,
    /// Prototype IDs whose `proto_str_cache` row was written since the last GC.
    pub(crate) dirty_str_cache_protos: Vec<u32>,
    /// Dedup bit-vec indexed by `proto_id` for [`Vm::dirty_str_cache_protos`].
    pub(crate) dirty_str_cache_seen: Vec<bool>,
    /// Native function IDs whose `native_props` entry was written since the last GC.
    pub(crate) dirty_native_props: Vec<u32>,
    /// Dedup bit-vec indexed by `native_id` for [`Vm::dirty_native_props`].
    pub(crate) dirty_native_props_seen: Vec<bool>,
    /// Native function IDs whose `native_protos` entry was written since the last GC.
    pub(crate) dirty_native_protos: Vec<u32>,
    /// Dedup bit-vec indexed by `native_id` for [`Vm::dirty_native_protos`].
    pub(crate) dirty_native_protos_seen: Vec<bool>,
    /// Native function IDs whose `natives` entry was allocated or mutated since the last GC.
    pub(crate) dirty_natives: Vec<u32>,
    /// Dedup bit-vec indexed by `native_id` for [`Vm::dirty_natives`].
    pub(crate) dirty_natives_seen: Vec<bool>,
    /// Active realm state swapped in and out by realm switches.
    pub(crate) cur_realm: Box<crate::vm::RealmState>,
    /// Arena of realm slots (index `0` is [`RealmId::ROOT`]).
    pub(crate) realms: Vec<crate::vm::RealmSlot>,
    /// Currently active realm identifier.
    pub(crate) current_realm: RealmId,
    /// Realm that called into the running native function (see [`Vm::caller_realm`]).
    pub(crate) caller_realm: RealmId,
    /// Monotonic counter feeding [`RealmState::global_epoch`] across all realms.
    pub(crate) next_global_epoch: u64,
    /// Active `new.target` during a `NativeCallable::HostCtor` / `BuiltinCtor` call.
    pub(crate) active_new_target: Option<JsValue>,
    /// Live count of allocated [`crate::vm::ValidityCell`] instances across VM and JIT code.
    pub(crate) validity_cell_live_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Validity cell bytes currently accounted in `heap` external bytes.
    pub(crate) accounted_validity_cell_bytes: usize,
    /// Per-VM cache of compiled script, indirect-`eval`, and `new Function` prototypes.
    pub(crate) script_cache: ScriptCache,
    /// Optional override for the per-VM script cache byte cap (`None` = default, `Some(0)` = disabled).
    pub(crate) max_script_cache_bytes: Option<usize>,
    /// Script cache metadata bytes currently accounted in `heap` external bytes.
    pub(crate) accounted_script_cache_bytes: usize,
    /// Next monotonic evaluation ID for per-evaluation tagged template object identity.
    pub(crate) next_script_eval_id: u64,
    /// Per-function lazy eval caller origins for `new Function` instances sharing cached bytecode.
    pub(crate) fn_eval_origins: FxHashMap<Handle, crate::bytecode::EvalCallerInfo>,
    /// Weak map from prototype handle to its validity cell and direct dependants.
    pub(crate) proto_cells: FxHashMap<Handle, ProtoCellNode>,
    /// Cached property key string for `Symbol.replace`.
    pub(crate) symbol_replace_key: Option<String>,
    /// Cached property key for well-known `Symbol.hasInstance`.
    pub(crate) symbol_has_instance_key: Option<crate::PropertyKey>,
    /// Cached encoded string key for well-known `Symbol.hasInstance`.
    pub(crate) symbol_has_instance_str: Option<String>,
    /// Cached property key for `"prototype"`.
    pub(crate) prototype_key: crate::PropertyKey,
    /// Epoch-gated `GetGlobal` inline cache indexed by `[proto_id][name_idx]`.
    pub(crate) proto_global_ic: Vec<Vec<crate::ic::GlobalIcSlot>>,
    /// Native and host-registered callables.
    pub(crate) natives: Vec<NativeCallable>,
    /// Free-list of tombstoned indices in [`Vm::natives`] available for reuse.
    pub(crate) free_natives: Vec<u32>,
    /// Owning realm of each entry in [`Vm::natives`] (parallel array).
    pub(crate) native_realms: Vec<RealmId>,
    /// FIFO Promise microtask queue.
    pub(crate) microtasks: VecDeque<Microtask>,
    /// Prefix of `microtasks` already traced by a prior GC (skipped on minor GC).
    pub(crate) microtasks_scanned_prefix: usize,
    /// Captured console messages.
    pub console: Vec<ConsoleEntry>,
    /// Execution telemetry.
    pub stats: VmStats,
    /// Remaining cooperative fuel budget.
    pub fuel: u64,
    /// Tier-1 promotion threshold.
    pub hot_threshold: u32,
    /// Baseline JIT compilation threshold (`0` or `u32::MAX` disables).
    #[cfg(feature = "jit")]
    pub(crate) baseline_threshold: u32,
    /// Native Cranelift JIT compilation threshold for loop-bearing functions.
    #[cfg(feature = "jit")]
    pub(crate) jit_threshold: u32,
    /// Native Cranelift JIT compilation threshold for loop-free functions.
    #[cfg(feature = "jit")]
    pub(crate) jit_loop_free_threshold: u32,
    /// 1-second reset-window CPU time budget (ns/s) for speculative non-OSR Tier-2 compiles.
    #[cfg(feature = "jit")]
    pub(crate) sync_tier2_budget_ns_per_sec: u64,
    /// Start of the current 1-second reset window for sync Tier-2 compilation budget.
    #[cfg(feature = "jit")]
    pub(crate) tier2_window_start: Option<std::time::Instant>,
    /// Nanoseconds spent on speculative non-OSR Tier-2 compiles in the current window.
    #[cfg(feature = "jit")]
    pub(crate) tier2_window_spent_ns: u64,
    /// Maximum JavaScript call-stack depth before raising `RangeError`.
    pub max_call_depth: usize,
    /// Whether the experimental `ShadowRealm` global is exposed in realms on this VM.
    pub(crate) shadow_realm_enabled: bool,
    /// Native OS thread stack size budget in bytes for the stack guard (`0` = default 8 MiB).
    pub(crate) max_native_stack_bytes: usize,
    /// Lowest permitted native stack pointer while inside a guarded VM entry (`0` = inactive).
    pub(crate) native_stack_limit: usize,
    /// Shared atomic stop word holding `(turn << 1) | stop_bit`.
    pub(crate) stop_word: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Current monotonically increasing turn identifier (`>= 1`).
    pub(crate) stop_turn: u64,
    /// Current recursive `Proxy` trap dispatch depth.
    pub(crate) proxy_depth: usize,
    /// Active call stack, shared by interpreter frames and direct JIT frames.
    pub(crate) frames: FrameStack,
    /// Reusable argument buffers for calls with more than 8 arguments or spread arguments.
    pub(crate) arg_pool: Vec<Vec<JsValue>>,
    /// Contiguous register window backing all active [`Frame`]s.
    pub(crate) reg_stack: Vec<JsValue>,
    /// Active register stack pointer (number of live slots in `reg_stack`).
    pub(crate) reg_top: usize,
    /// Cached GC-rooted strings returned by `typeof`.
    pub(crate) typeof_strings: [Option<Handle>; 8],
    /// Lazily-populated GC-rooted 1-character ASCII string handle cache.
    pub(crate) ascii_chars: [Option<Handle>; 128],
    /// Heap-stable raw NaN-boxed bits mirror of [`Self::ascii_chars`] for inline JIT access.
    #[cfg(feature = "jit")]
    pub(crate) ascii_char_bits: Option<Box<[u64; 128]>>,
    /// Preallocated, GC-rooted raw NaN-boxed bits for `"0".."1023"`.
    pub(crate) small_int_strs: Box<[u64; SMALL_INT_STR_CACHE_LEN]>,
    /// Reusable scratch buffer for `jit_array_join`.
    #[cfg(feature = "jit")]
    pub(crate) join_scratch: String,
    /// GC-rooted heap-constant (`String` and `BigInt`) handle cache indexed by `[proto_id][const_idx]`.
    pub(crate) proto_str_cache: Vec<Vec<Option<Handle>>>,
    /// Per-atom cached heap string values (`JsValue::empty()` when unpopulated).
    /// Traced on minor GC and cleared on full GC so dead property keys are never retained.
    pub(crate) atom_str_cache: Vec<JsValue>,
    /// Temporary GC roots held across Rust-side callbacks into JS.
    pub(crate) temp_roots: Vec<JsValue>,
    /// Scoped, growable GC-rooted value vectors reclaimed by `save_roots`/`restore_roots`.
    pub(crate) rooted_vecs: Vec<Vec<JsValue>>,
    /// Type-indexed opaque host state attached to this VM by embedders.
    pub(crate) host_states: HashMap<std::any::TypeId, Box<dyn std::any::Any>>,
    /// Global `Symbol.for(key)` registry.
    pub(crate) symbol_registry: FxHashMap<String, Handle>,
    /// Reverse map from `Symbol.id` to registry key for `Symbol.keyFor`.
    pub(crate) symbol_reverse_registry: FxHashMap<u64, String>,
    /// Recorded `Symbol` descriptions keyed by `Symbol.id`.
    pub(crate) symbol_descriptions: FxHashMap<u64, Option<String>>,
    /// Weak map from `Symbol.id` to its single live heap cell (not rooted during GC).
    pub(crate) symbol_cells: FxHashMap<u64, Handle>,
    /// Shared well-known `Symbol.*` values reused across all realms (ECMA-262 §6.1.5.1).
    pub(crate) well_known_symbols: FxHashMap<&'static str, JsValue>,
    /// Static property bags attached to native constructors (`Error.isError`, `RegExp.escape`).
    pub(crate) native_props: FxHashMap<u32, Handle>,
    /// Per-native-function custom `[[Prototype]]` set via `Object.setPrototypeOf`.
    pub(crate) native_protos: FxHashMap<u32, Handle>,
    /// Native function IDs whose `[[Prototype]]` was explicitly set to `null`.
    pub(crate) native_null_protos: crate::fxhash::FxHashSet<u32>,
    /// Named property bags attached to `Array` handles (e.g. tagged template `.raw`, `RegExp.exec` `.index`).
    pub(crate) array_props: FxHashMap<Handle, ArrayPropBag>,
    /// Mirror of `array_props.len()` as `u64` for zero-cost JIT prototype-IC checks.
    pub(crate) array_props_len: u64,
    /// Validity cell bumped whenever `Array.prototype`, `Object.prototype`, or `Array`'s species bag mutates.
    pub(crate) array_species_cell: std::sync::Arc<ValidityCell>,
    /// Cached realm-level result for `array_species_ok_inner` gated by `array_species_cell` and shape IDs.
    pub(crate) array_species_cache: std::cell::Cell<ArraySpeciesCache>,
    /// 1-entry fast cache for the most recent `RegExp.exec` match metadata before spilling to `regexp_match_slots`.
    pub(crate) last_regexp_match_meta: Option<(Handle, RegExpMatchMeta)>,
    /// Handle-index side-table for lazy `RegExp.exec` match metadata (`{ index, input, groups }`).
    pub(crate) regexp_match_slots: FxHashMap<u32, RegExpMatchMeta>,
    /// Live handles with active entries in `regexp_match_slots` for O(K) GC tracing and sweeping.
    pub(crate) regexp_match_handles: Vec<Handle>,
    /// Whether any `HeapKind::RegExp` handle has an own-property bag in `array_props`.
    pub(crate) has_regexp_own_props: bool,
    /// Per-instance custom `[[Prototype]]` for non-`Object` built-ins (`Array`, `RegExp`, `Map`, etc.).
    pub(crate) instance_protos: FxHashMap<Handle, Option<Handle>>,
    /// Keys in `instance_protos` whose value was written since the last GC, rooted in minor GC.
    pub(crate) dirty_instance_protos: FxHashSet<Handle>,
    /// Dedicated private-member bags for non-`Object`/non-`Function`/non-`Proxy` instances
    /// (`Array`, `Map`, `Set`, `RegExp`, `TypedArray`, `Promise`, `NativeFn`, etc.).
    pub(crate) private_bags: FxHashMap<Handle, Handle>,
    /// Keys in `private_bags` whose bag was allocated since the last GC, rooted in minor GC.
    pub(crate) dirty_private_bags: FxHashSet<Handle>,
    /// Proto IDs whose `const_str_bits` was populated since the last GC, rooted in minor GC.
    #[cfg(feature = "jit")]
    pub(crate) dirty_const_str_protos: FxHashSet<u32>,
    /// Cached tagged template objects grouped by `eval_id -> site_id` (ECMA-262 §13.2.8.4).
    pub(crate) eval_templates: FxHashMap<u64, FxHashMap<u64, Handle>>,
    /// Newly allocated template object handles rooted during the next minor GC.
    pub(crate) young_template_handles: Vec<Handle>,
    /// Cached hidden class for `{ index, input, groups }` bags on `RegExp.exec` results.
    pub(crate) regexp_match_bag_shape: Option<ShapeId>,
    /// Cached hidden class for `{ value, done }` iterator result objects.
    pub(crate) iter_result_shape: Option<ShapeId>,
    /// Cache of lazily compiled `RegExp` metadata keyed by `(pattern, canonical_flags)`.
    pub(crate) regex_cache: FxHashMap<
        (String, String),
        (
            std::sync::Arc<crate::heap::SharedCompiledRegex>,
            std::sync::Arc<crate::heap::RegExpInfo>,
        ),
    >,
    /// 16-entry direct-mapped zero-alloc cache of recent regex hits keyed by `(regex_ptr, input bytes/handle, start_byte)` (cleared on GC).
    pub(crate) last_regexp_hit: [Option<LastRegexpHit>; LAST_REGEXP_HIT_CACHE_LEN],
    /// Lazy 256-slot content-keyed `RegExpResultsCache` (V8-style; empty until first insert).
    pub(crate) regexp_results_cache: Vec<Option<RegExpResultCacheEntry>>,
    /// Active thrown JS value preserved during exception unwinding within a realm.
    pub(crate) pending_exception: Option<JsValue>,
    /// Stack frames captured at throw time before unwinding pops frames.
    pub(crate) pending_error_frames: PendingErrorFrames,
    /// Active native/built-in call entries interleaved into captured stack traces.
    pub(crate) native_frames: Vec<NativeFrameEntry>,
    /// Re-entrancy guard while invoking user-defined `Error.prepareStackTrace`.
    pub(crate) in_prepare_stack_trace: bool,
    /// Set only while invoking intrinsic `eval` from a syntactic direct `eval(...)` call site.
    pub(crate) direct_eval_call: bool,
    /// Saved `async` function frames awaiting pending promises.
    pub(crate) async_continuations: FxHashMap<u64, AsyncContinuation>,
    /// Monotonic counter for allocating `async_continuations` identifiers.
    pub(crate) next_async_id: u64,
    /// Exclusive upper bound of `async_continuations` IDs already traced by a prior GC.
    pub(crate) async_scanned_before_id: u64,
    /// Optional host-provided ES module loader.
    pub(crate) module_loader: Option<Box<dyn ModuleLoader>>,
    /// Cancelled `(resolved, import_type)` module requests whose late `finish_module_load`
    /// calls are ignored as no-ops.
    pub(crate) cancelled_module_requests: FxHashSet<(String, Option<String>)>,
    /// Unhandled promise rejections recorded when a promise rejects without a rejection handler.
    pub(crate) unhandled_rejections: Vec<(Handle, String)>,
    /// Reusable scratch buffer for GC root values.
    pub(crate) gc_roots_scratch: Vec<JsValue>,
    /// Registered V8-style fast host methods indexed by `fast_id`.
    pub(crate) fast_hosts: Vec<FastHostSpec>,
    /// Registered V8-style fast host getters indexed by `fast_getter_id`.
    pub(crate) fast_getters: Vec<FastGetterSpec>,
    /// Optional Cranelift native JIT compiler (present when `jit` feature is enabled).
    #[cfg(feature = "jit")]
    pub(crate) jit_compiler: Option<crate::jit::JitCompiler>,
    /// Per-VM one-way sealed W^X executable code arena backing JIT-compiled functions.
    #[cfg(feature = "jit")]
    pub(crate) code_arena: crate::jit::CodeArena,
    /// Set when the code cache cannot fit a compile; cleared only when code is released.
    #[cfg(feature = "jit")]
    pub(crate) code_cache_full: bool,
    /// Re-entrancy guard preventing recursive `reclaim_code` during its own full GC.
    #[cfg(feature = "jit")]
    pub(crate) reclaiming_code: bool,
    /// `heap.full_gc_runs()` value recorded after the most recent `reclaim_code` pass.
    #[cfg(feature = "jit")]
    pub(crate) code_reclaim_ran_for_full_gc: Option<u64>,
    /// Monotonic age epoch incremented at each `reclaim_code` clean-up and full GC.
    #[cfg(feature = "jit")]
    pub(crate) code_age_epoch: u64,
    /// Monotonic cleanup epoch incremented at each `reclaim_code` pass (distinct from
    /// `code_age_epoch`, which also increments on full GC).
    #[cfg(feature = "jit")]
    pub(crate) code_cleanup_epoch: u64,
    /// Monotonic millisecond clock hook used for timer-triggered code cache clean-up retries.
    #[cfg(feature = "jit")]
    pub(crate) jit_clock_fn: fn() -> u64,
    /// Set when `code_cache_full` transitions from `false` to `true`, so the first clean-up
    /// after filling runs a full GC even if a prior 3/4 clean-up ran for the same GC count.
    #[cfg(feature = "jit")]
    pub(crate) code_reclaim_first_full_pending: bool,
    /// Set by `poll_code_reclaim_timer` once the retry wait has elapsed while `code_cache_full` is set.
    #[cfg(feature = "jit")]
    pub(crate) code_reclaim_due: bool,
    /// Lightweight poll counter incremented while `code_cache_full` is set to rate-limit clock reads.
    #[cfg(feature = "jit")]
    pub(crate) code_full_poll_ticks: u64,
    /// Timestamp (in ms from `jit_clock_fn`) of the most recent `reclaim_code` pass.
    #[cfg(feature = "jit")]
    pub(crate) last_code_reclaim_ms: u64,
    /// Current wait interval in ms before a timer-triggered `reclaim_code` retry.
    #[cfg(feature = "jit")]
    pub(crate) code_reclaim_wait_ms: u64,
    /// Cumulative `(ops, bytes)` observed for baseline compiles (for room estimation).
    #[cfg(feature = "jit")]
    pub(crate) baseline_code_size_acc: (u64, u64),
    /// Cumulative `(ops, bytes)` observed for Cranelift compiles (for room estimation).
    #[cfg(feature = "jit")]
    pub(crate) cranelift_code_size_acc: (u64, u64),
    /// Cumulative `(code_bytes, compile_ns)` observed for baseline compiles.
    #[cfg(feature = "jit")]
    pub(crate) baseline_compile_cost_acc: (u64, u64),
    /// Cumulative `(code_bytes, compile_ns)` observed for Cranelift compiles.
    #[cfg(feature = "jit")]
    pub(crate) cranelift_compile_cost_acc: (u64, u64),
    /// Flat O(1) table mapping `proto_id` to compiled native code and deopt state.
    #[cfg(feature = "jit")]
    pub(crate) jit_table: Vec<Option<JitTableEntry>>,
    /// Side-table mapping `proto_id` to its last typed SSA optimiser refusal reason when `jit_stats_enabled`.
    #[cfg(feature = "jit")]
    pub(crate) opt_refusals: std::collections::BTreeMap<u32, crate::jit::opt::OptRefusalReason>,
    /// Accumulated loop backedge / OSR work per `proto_id`, used to gate Tier-2 promotion.
    #[cfg(feature = "jit")]
    pub(crate) proto_backedge_work: Vec<u32>,
    /// Flat O(1) table of direct native-to-native call descriptors indexed by `proto_id`.
    #[cfg(feature = "jit")]
    pub(crate) jit_direct_targets: Vec<crate::jit::runtime::DirectCallTarget>,
    /// Prototypes whose direct-call run counter crossed `run_limit` and await promotion processing.
    #[cfg(feature = "jit")]
    pub(crate) jit_direct_promote_queue: Vec<u32>,
    /// Retired native JIT code objects kept alive until no direct JIT frames remain on the stack.
    #[cfg(feature = "jit")]
    pub(crate) jit_retired_code: Vec<std::sync::Arc<crate::jit::CompiledNativeFn>>,
    /// Sorted native code address index for O(log N) stack-walk return address lookup.
    #[cfg(feature = "jit")]
    pub(crate) jit_code_ranges: std::cell::RefCell<JitCodeRangeIndex>,
    /// Persistent heap-allocated `JitContext` reused across native JIT and OSR entries.
    #[cfg(feature = "jit")]
    pub(crate) jit_ctx: Option<Box<crate::jit::JitContext>>,
    /// Current nesting depth of active native JIT / OSR entries sharing `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_ctx_depth: u32,
    /// Outer native stack upper bound for conservative JIT stack scanning (`0` when idle).
    #[cfg(feature = "jit")]
    pub(crate) jit_stack_top: usize,
    /// Active JIT native stack segments as `(entry_sp, pause_sp)` pairs.
    /// `pause_sp == 0` marks an active segment (`[cur_sp, entry_sp]`); non-zero marks a
    /// segment paused while Rust `run_frame_loop` executes below `pause_sp`.
    #[cfg(feature = "jit")]
    pub(crate) jit_stack_segments: Vec<(usize, usize)>,
    /// Stack of saved outer `JitContext` frames for nested JIT re-entries.
    #[cfg(feature = "jit")]
    pub(crate) saved_jit_entries: Vec<crate::jit::SavedJitEntry>,
    /// Active standalone `FastJsComparator` `JitContext` pointers for exact stack walking.
    #[cfg(feature = "jit")]
    pub(crate) active_fast_jit_ctxs: Vec<*const crate::jit::JitContext>,
    /// Cached `Vm` pointer last written into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_vm_ptr: usize,
    /// Cached `current_realm.index()` last written into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_realm_index: u32,
    /// Cached `heap.gc_runs()` last used to refresh `jit_ctx` realm/heap pointers.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_gc_runs: u64,
    /// Cached `cur_realm.global_epoch` last used to refresh `jit_ctx` realm pointers.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_global_epoch: u64,
    /// Cached `cur_realm.scalar_repl_cell.version()` last synced into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_scalar_repl_ver: u64,
    /// Cached `max_call_depth` last passed to `frames.prepare_jit`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_max_call_depth: usize,
    /// Cached `reg_stack.len()` last written into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_reg_stack_cap: usize,
    /// Cached `jit_direct_targets.as_ptr()` last written into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_direct_targets_ptr: usize,
    /// Cached `jit_direct_targets.len()` last written into `jit_ctx`.
    #[cfg(feature = "jit")]
    pub(crate) jit_cache_direct_targets_len: usize,
    /// Active JIT property/private exit helper (`0`=none, `1`=get_prop, `2`=set_prop, `3`=get_private, `4`=set_private).
    #[cfg(feature = "jit")]
    pub(crate) jit_prop_exit_kind: u8,
    /// Runtime caller name attributed to nested `begin_jit_entry` re-entries when `jit_stats_enabled`.
    #[cfg(feature = "jit")]
    pub(crate) jit_reentry_caller: &'static str,
    /// Cached `JITSTATS` env flag (zero overhead when false).
    pub(crate) jit_stats_enabled: bool,
    /// Per-realm flat arrays of script-level `let`/`const`/`class` lexical binding cells,
    /// indexed by `RealmId::index()`.
    pub(crate) global_lex_tables: Vec<GlobalLexTable>,
    /// VM-wide direct-mapped megamorphic property cache (`(shape, atom) -> own/proto data slot`).
    #[cfg(feature = "jit")]
    pub(crate) mega_prop_cache: Box<[MegaPropEntry]>,
    /// Cached enumerable-key `Array` handles indexed by `ShapeId::0` (`0` = uncached).
    pub(crate) shape_enum_arrays: Vec<u64>,
    /// Populated indices into `shape_enum_arrays` for O(populated) GC rooting and clearing.
    pub(crate) shape_enum_array_indices: Vec<u32>,
    /// Cached `(dst_shape, src_shape) -> SpreadPlan` transitions for fast `{ ...src }`.
    pub(crate) spread_plan_cache: FxHashMap<(ShapeId, ShapeId), SpreadPlan>,
    /// Cached `(dst_shape, src_shape) -> Option<AssignPlan>` transitions for fast `Object.assign`.
    pub(crate) assign_plan_cache: FxHashMap<(ShapeId, ShapeId), Option<AssignPlan>>,
    /// Detailed per-function exit and compiled-code lifecycle stats (allocated only when `jit_stats_enabled`).
    #[cfg(feature = "jit")]
    pub(crate) jit_detail_stats: Option<Box<JitDetailStats>>,
    /// Zero-alloc cache mapping `(proto_id, loop_header_pc)` to OSR entries with no boxed regs.
    #[cfg(feature = "jit")]
    pub(crate) osr_unboxed_cache: FxHashMap<(u32, u32), OsrCacheEntry>,
    /// Cache mapping `(proto_id, loop_header_pc, boxed_regs)` to OSR entries with boxed regs.
    #[cfg(feature = "jit")]
    pub(crate) osr_boxed_cache: FxHashMap<(u32, u32, Box<[u16]>), OsrCacheEntry>,
    /// Whether JIT compilation runs synchronously on the main thread.
    #[cfg(feature = "jit")]
    pub(crate) sync_jit: bool,
    /// Monotonic realm identifier used to cancel queued background JIT jobs on drop.
    #[cfg(feature = "jit")]
    pub(crate) realm_id: u64,
    /// Cooperative cancellation flag shared with background JIT workers.
    #[cfg(feature = "jit")]
    pub(crate) bg_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Fast-path flag set by workers when `bg_completed` becomes non-empty.
    #[cfg(feature = "jit")]
    pub(crate) bg_has_completed: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Completed background JIT results awaiting main-thread installation.
    #[cfg(feature = "jit")]
    pub(crate) bg_completed: std::sync::Arc<std::sync::Mutex<Vec<crate::jit::bg::BgCompileResult>>>,
    /// Set of in-flight background JIT job keys for deduplication.
    #[cfg(feature = "jit")]
    pub(crate) pending_bg_jobs: crate::fxhash::FxHashSet<crate::jit::bg::BgJobKey>,
    /// Number of background JIT compile jobs currently in flight for this realm.
    #[cfg(feature = "jit")]
    pub(crate) bg_in_flight: usize,
    /// Estimated code bytes reserved by currently queued/in-flight background JIT jobs.
    #[cfg(feature = "jit")]
    pub(crate) bg_pending_estimated_bytes: usize,
    /// Per-job estimated code bytes reserved in `bg_pending_estimated_bytes`.
    #[cfg(feature = "jit")]
    pub(crate) bg_pending_estimates: FxHashMap<crate::jit::bg::BgJobKey, usize>,
    /// Monotonic identifier assigned to each background JIT compile job.
    #[cfg(feature = "jit")]
    pub(crate) next_bg_job_id: u64,
    /// Weak IC handles pinned as GC roots across minor GCs while their background JIT job is in flight.
    #[cfg(feature = "jit")]
    pub(crate) bg_job_roots: FxHashMap<u64, Vec<Handle>>,
    /// In-flight background job IDs whose captured weak IC handles died during a full GC
    /// and must be discarded on drain.
    #[cfg(feature = "jit")]
    pub(crate) bg_dead_job_ids: FxHashSet<u64>,
}

impl Drop for Vm {
    fn drop(&mut self) {
        #[cfg(feature = "jit")]
        {
            self.bg_cancel
                .store(true, std::sync::atomic::Ordering::Release);
            crate::jit::bg::cancel_realm(self.realm_id);
            self.bg_job_roots.clear();
        }
        for spec in self.fast_hosts.drain(..) {
            if let Some(drop_fn) = spec.user_data_drop {
                // SAFETY: Caller guaranteed `user_data_drop` is valid to call once with
                // `user_data` when registering `FastHostSpec`.
                #[allow(unsafe_code)]
                unsafe {
                    drop_fn(spec.user_data);
                }
            }
        }
        for spec in self.fast_getters.drain(..) {
            if let Some(drop_fn) = spec.user_data_drop {
                // SAFETY: Caller guaranteed `user_data_drop` is valid to call once with
                // `user_data` when registering `FastGetterSpec`.
                #[allow(unsafe_code)]
                unsafe {
                    drop_fn(spec.user_data);
                }
            }
        }
    }
}

/// Maximum number of JIT bailouts before a compiled entry is permanently disabled.
#[cfg(feature = "jit")]
pub(crate) const MAX_JIT_DEOPTS: u8 = 3;

/// Maximum number of dynamic `ic_epoch`-triggered JIT recompilations per entry.
#[cfg(feature = "jit")]
pub(crate) const MAX_JIT_RECOMPILES: u8 = 3;

/// Maximum combined number of entries across `osr_unboxed_cache` and `osr_boxed_cache`.
#[cfg(feature = "jit")]
pub(crate) const MAX_OSR_CACHE_ENTRIES: usize = 512;

/// Compilation tier stored in a [`JitTableEntry`].
#[cfg(feature = "jit")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JitCodeTier {
    /// Sparkplug-style single-pass baseline emitter.
    Baseline,
    /// Cranelift `opt_level = "none"` (fast compile).
    CraneliftFast,
    /// Cranelift `opt_level = "speed"` (optimizing compile).
    CraneliftSpeed,
}

/// Sorted native code address range entry for binary-search stack unwinding.
#[cfg(feature = "jit")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct JitCodeRange {
    /// Inclusive start address of the native code region.
    pub(crate) start: usize,
    /// Inclusive end address (`start + size`) of the native code region.
    pub(crate) end: usize,
    /// Prefix maximum of `end` over `ranges[0..=i]` so backward scans handle overlapping ranges.
    pub(crate) max_end: usize,
    /// Borrowed pointer to the owning `CompiledNativeFn` (valid while live in VM tables or retired list).
    pub(crate) compiled: *const crate::jit::CompiledNativeFn,
}

/// Lazily-maintained sorted index over all live and retired JIT code ranges in a `Vm`.
///
/// # Lifetime invariant
/// Each `JitCodeRange::compiled` is a raw pointer borrowed from `jit_table`, `osr_unboxed_cache`,
/// `osr_boxed_cache`, or `jit_retired_code`. Every site that installs, replaces, removes, or clears
/// a `CompiledNativeFn` in those containers MUST call [`Vm::invalidate_jit_code_ranges`], which
/// clears `ranges` and marks the index dirty so no dangling raw pointer can persist after code is
/// freed.
#[cfg(feature = "jit")]
pub(crate) struct JitCodeRangeIndex {
    pub(crate) ranges: Vec<JitCodeRange>,
    pub(crate) min_addr: usize,
    pub(crate) max_addr: usize,
    pub(crate) jit_table_len: usize,
    pub(crate) osr_unboxed_len: usize,
    pub(crate) osr_boxed_len: usize,
    pub(crate) retired_len: usize,
    pub(crate) dirty: bool,
}

#[cfg(feature = "jit")]
impl JitCodeRangeIndex {
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        if !self.dirty || !self.ranges.is_empty() {
            self.ranges.clear();
            self.min_addr = usize::MAX;
            self.max_addr = 0;
            self.dirty = true;
        }
    }
}

#[cfg(feature = "jit")]
impl Default for JitCodeRangeIndex {
    fn default() -> Self {
        Self {
            ranges: Vec::new(),
            min_addr: usize::MAX,
            max_addr: 0,
            jit_table_len: 0,
            osr_unboxed_len: 0,
            osr_boxed_len: 0,
            retired_len: 0,
            dirty: true,
        }
    }
}

/// Entry in `Vm::jit_table` tracking compiled native code and deoptimization state.
#[cfg(feature = "jit")]
pub(crate) struct JitTableEntry {
    /// Compiled native function, or `None` if ineligible or compilation failed.
    pub(crate) compiled: Option<std::sync::Arc<crate::jit::CompiledNativeFn>>,
    /// Compilation tier that produced `compiled`.
    pub(crate) tier: JitCodeTier,
    /// Number of bailouts recorded for this function.
    pub(crate) deopt_count: u8,
    /// Set to `true` once `deopt_count >= MAX_JIT_DEOPTS`.
    pub(crate) disabled: bool,
    /// `FunctionProto::ic_epoch` at which `compiled` was last built.
    pub(crate) compiled_ic_epoch: u32,
    /// Number of dynamic recompilations performed for this entry.
    pub(crate) recompile_count: u8,
    /// `true` once compiled with Tier-2 (`opt_level = "speed"`).
    pub(crate) optimized: bool,
    /// Execution count under Baseline or Tier-1 (`opt_level = "none"`).
    pub(crate) fast_execs: u32,
    /// `true` while a background compilation job for this function is in flight.
    pub(crate) bg_pending: bool,
    /// Per-job cancellation flag for the in-flight background compile, if any.
    pub(crate) bg_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Number of times this entry was evicted under code pressure (doubles recompile threshold).
    pub(crate) eviction_count: u8,
    /// `true` if entered since the last `reclaim_code` clean-up.
    pub(crate) used: bool,
    /// `Vm::code_age_epoch` at which this entry was installed or last observed in use.
    pub(crate) last_used_epoch: u64,
    /// `Vm::code_cleanup_epoch` at which this entry was evicted due to code pressure.
    pub(crate) evicted_in_cleanup_epoch: Option<u64>,
    /// `Vm::code_cleanup_epoch` at which a compile request for this entry found no room.
    pub(crate) no_room_cleanup_epoch: Option<u64>,
    /// `true` if Baseline compilation returned `Unsupported` for this function.
    pub(crate) baseline_unsupported: bool,
    /// Bytecode PCs that have previously deoptimized out of compiled code for this entry.
    pub(crate) deopted_pcs: FxHashSet<u32>,
    /// Observed shape, element, and key feedback for `GetIndex` / `SetIndex` PCs.
    pub(crate) index_feedback: crate::fxhash::FxHashMap<u32, crate::jit::IndexFeedback>,
    /// `true` once optimizing (`opt`) tier code has deoptimized too many times;
    /// future Tier-2 compiles fall back to the legacy backend (`allow_opt = false`).
    pub(crate) opt_disabled: bool,
    /// Number of bailouts recorded from optimizing (`opt`) tier code.
    pub(crate) opt_deopt_count: u8,
}

#[cfg(feature = "jit")]
impl Default for JitTableEntry {
    fn default() -> Self {
        Self {
            compiled: None,
            tier: JitCodeTier::Baseline,
            deopt_count: 0,
            disabled: false,
            compiled_ic_epoch: 0,
            recompile_count: 0,
            optimized: false,
            fast_execs: 0,
            bg_pending: false,
            bg_cancel: None,
            eviction_count: 0,
            used: false,
            last_used_epoch: 0,
            evicted_in_cleanup_epoch: None,
            no_room_cleanup_epoch: None,
            baseline_unsupported: false,
            deopted_pcs: FxHashSet::default(),
            index_feedback: crate::fxhash::FxHashMap::default(),
            opt_disabled: false,
            opt_deopt_count: 0,
        }
    }
}

/// Node in `Vm::proto_cells` tracking a prototype's validity cell and direct dependants.
pub(crate) struct ProtoCellNode {
    pub(crate) cell: std::sync::Arc<crate::vm::ValidityCell>,
    /// Handles whose direct `[[Prototype]]` points to this handle (weak; pruned on GC).
    pub(crate) dependants: Vec<Handle>,
}

/// Entry in `Vm::osr_unboxed_cache` / `Vm::osr_boxed_cache`.
#[cfg(feature = "jit")]
pub(crate) struct OsrCacheEntry {
    /// Compiled OSR entry point, or `None` if ineligible or compilation failed.
    pub(crate) compiled: Option<std::sync::Arc<crate::jit::CompiledNativeFn>>,
    /// Number of bailouts recorded for this OSR entry.
    pub(crate) deopt_count: u8,
    /// Set to `true` once `deopt_count >= MAX_JIT_DEOPTS`.
    pub(crate) disabled: bool,
    /// `FunctionProto::ic_epoch` at which `compiled` was last built.
    pub(crate) compiled_ic_epoch: u32,
    /// Number of dynamic recompilations performed for this entry.
    pub(crate) recompile_count: u8,
    /// Whether `compiled` was built with the optimizing (`speed`) backend.
    pub(crate) optimized: bool,
    /// Number of unoptimized OSR executions performed before tier-up.
    pub(crate) fast_execs: u32,
    /// `true` while a background compilation job for this OSR entry is in flight.
    pub(crate) bg_pending: bool,
    /// Per-job cancellation flag for the in-flight background compile, if any.
    pub(crate) bg_cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// Number of times this entry was evicted under code pressure (doubles recompile threshold).
    pub(crate) eviction_count: u8,
    /// `true` if entered since the last `reclaim_code` clean-up.
    pub(crate) used: bool,
    /// `Vm::code_age_epoch` at which this entry was installed or last observed in use.
    pub(crate) last_used_epoch: u64,
    /// `Vm::code_cleanup_epoch` at which this entry was evicted due to code pressure.
    pub(crate) evicted_in_cleanup_epoch: Option<u64>,
    /// `Vm::code_cleanup_epoch` at which a compile request for this entry found no room.
    pub(crate) no_room_cleanup_epoch: Option<u64>,
    /// `true` once optimizing (`opt`) tier code has deoptimized too many times;
    /// future Tier-2 compiles fall back to the legacy backend (`allow_opt = false`).
    pub(crate) opt_disabled: bool,
    /// Number of bailouts recorded from optimizing (`opt`) tier code.
    pub(crate) opt_deopt_count: u8,
    /// `true` once Tier-2 deopted too many times and this entry is pinned in Baseline OSR.
    pub(crate) tier_up_disabled: bool,
}

impl std::fmt::Debug for Vm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vm")
            .field("live_bytes", &self.heap.live_bytes())
            .field("max_heap_bytes", &self.heap.max_heap_bytes())
            .field("fuel", &self.fuel)
            .field("stats", &self.stats)
            .finish()
    }
}

impl Vm {
    /// Creates a new VM with the supplied configuration.
    pub fn new(config: VmConfig) -> Self {
        let mut shapes = ShapeTable::new();
        let wk = crate::vm::wellknown::WellKnown::new(&mut shapes.atoms);
        let prototype_key = shapes.atoms.key("prototype");
        let validity_cell_live_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let array_species_cell = std::sync::Arc::new(ValidityCell::new(std::sync::Arc::clone(
            &validity_cell_live_count,
        )));
        let mut cur_realm = Box::new(crate::vm::RealmState::new(
            1,
            std::sync::Arc::clone(&validity_cell_live_count),
        ));
        if !config.shadow_realm {
            cur_realm.lazy_builtins |= crate::vm::realm_state::LAZY_SHADOW_REALM;
        }
        let mut heap = Heap::new(config.max_heap_bytes);
        heap.set_gc_stress(config.gc_stress);
        heap.set_gc_stress_interval(config.gc_stress_interval);
        let initial_cell_bytes = crate::vm::VALIDITY_CELL_BYTES;
        heap.add_external_bytes(initial_cell_bytes);
        let mut small_int_strs =
            Box::new([JsValue::undefined().to_bits(); SMALL_INT_STR_CACHE_LEN]);
        let mut num_buf = [0u8; 16];
        for (i, slot) in small_int_strs.iter_mut().enumerate() {
            let mut pos = num_buf.len();
            let mut v = i;
            if v == 0 {
                pos -= 1;
                num_buf[pos] = b'0';
            } else {
                while v > 0 {
                    pos -= 1;
                    num_buf[pos] = b'0' + (v % 10) as u8;
                    v /= 10;
                }
            }
            if let Ok(h) = heap.alloc_inline_ascii(&num_buf[pos..]) {
                *slot = JsValue::from_handle(h).to_bits();
            }
        }
        Self {
            heap,
            shapes,
            wk,
            key_scratch: String::new(),
            reg_pool: Vec::new(),
            protos: Vec::new(),
            free_protos: Vec::new(),
            #[cfg(feature = "jit")]
            pinned_dead_protos: Vec::new(),
            proto_generations: Vec::new(),
            live_protos: Vec::new(),
            proto_external_bytes: Vec::new(),
            ic_young_protos: Vec::new(),
            ic_young_seen: Vec::new(),
            full_gc_ic_epoch: 1,
            dirty_str_cache_protos: Vec::new(),
            dirty_str_cache_seen: Vec::new(),
            dirty_native_props: Vec::new(),
            dirty_native_props_seen: Vec::new(),
            dirty_native_protos: Vec::new(),
            dirty_native_protos_seen: Vec::new(),
            dirty_natives: Vec::new(),
            dirty_natives_seen: Vec::new(),
            cur_realm,
            realms: vec![crate::vm::RealmSlot {
                generation: 0,
                state: None,
                dropped: false,
                script_owned: false,
                data: None,
            }],
            current_realm: RealmId::ROOT,
            caller_realm: RealmId::ROOT,
            next_global_epoch: 1,
            active_new_target: None,
            validity_cell_live_count,
            accounted_validity_cell_bytes: initial_cell_bytes,
            script_cache: ScriptCache::new(),
            max_script_cache_bytes: config.max_script_cache_bytes,
            accounted_script_cache_bytes: 0,
            next_script_eval_id: 1,
            fn_eval_origins: FxHashMap::default(),
            proto_cells: FxHashMap::default(),
            symbol_replace_key: None,
            symbol_has_instance_key: None,
            symbol_has_instance_str: None,
            prototype_key,
            proto_global_ic: Vec::new(),
            natives: Vec::new(),
            free_natives: Vec::new(),
            native_realms: Vec::new(),
            microtasks: VecDeque::new(),
            microtasks_scanned_prefix: 0,
            console: Vec::new(),
            stats: VmStats::default(),
            fuel: config.fuel,
            hot_threshold: config.hot_threshold,
            #[cfg(feature = "jit")]
            baseline_threshold: if config.hot_threshold == u32::MAX {
                u32::MAX
            } else {
                config.baseline_threshold
            },
            #[cfg(feature = "jit")]
            jit_threshold: config.hot_threshold.saturating_mul(4),
            #[cfg(feature = "jit")]
            jit_loop_free_threshold: config
                .jit_loop_free_threshold
                .max(config.hot_threshold.saturating_mul(16)),
            #[cfg(feature = "jit")]
            sync_tier2_budget_ns_per_sec: config.sync_tier2_budget_ns_per_sec,
            #[cfg(feature = "jit")]
            tier2_window_start: None,
            #[cfg(feature = "jit")]
            tier2_window_spent_ns: 0,
            max_call_depth: config.max_call_depth,
            shadow_realm_enabled: config.shadow_realm,
            max_native_stack_bytes: config.max_native_stack_bytes,
            native_stack_limit: 0,
            proxy_depth: 0,
            stop_word: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1 << 1)),
            stop_turn: 1,
            frames: FrameStack::with_reserved(64, config.max_call_depth),
            arg_pool: Vec::new(),
            reg_stack: Vec::with_capacity(MAX_REG_STACK),
            reg_top: 0,
            typeof_strings: [None; 8],
            ascii_chars: [None; 128],
            #[cfg(feature = "jit")]
            ascii_char_bits: None,
            small_int_strs,
            #[cfg(feature = "jit")]
            join_scratch: String::new(),
            proto_str_cache: Vec::new(),
            atom_str_cache: Vec::new(),
            temp_roots: Vec::new(),
            rooted_vecs: Vec::new(),
            host_states: HashMap::new(),
            symbol_registry: FxHashMap::default(),
            symbol_reverse_registry: FxHashMap::default(),
            symbol_descriptions: FxHashMap::default(),
            symbol_cells: FxHashMap::default(),
            well_known_symbols: FxHashMap::default(),
            native_props: FxHashMap::default(),
            native_protos: FxHashMap::default(),
            native_null_protos: crate::fxhash::FxHashSet::default(),
            array_props: FxHashMap::default(),
            array_props_len: 0,
            array_species_cell,
            array_species_cache: std::cell::Cell::new(ArraySpeciesCache::default()),
            last_regexp_match_meta: None,
            regexp_match_slots: FxHashMap::default(),
            regexp_match_handles: Vec::new(),
            has_regexp_own_props: false,
            instance_protos: FxHashMap::default(),
            dirty_instance_protos: FxHashSet::default(),
            private_bags: FxHashMap::default(),
            dirty_private_bags: FxHashSet::default(),
            #[cfg(feature = "jit")]
            dirty_const_str_protos: FxHashSet::default(),
            eval_templates: FxHashMap::default(),
            young_template_handles: Vec::new(),
            regexp_match_bag_shape: None,
            iter_result_shape: None,
            regex_cache: FxHashMap::default(),
            last_regexp_hit: [None; LAST_REGEXP_HIT_CACHE_LEN],
            regexp_results_cache: Vec::new(),
            pending_exception: None,
            pending_error_frames: PendingErrorFrames::None,
            native_frames: Vec::new(),
            in_prepare_stack_trace: false,
            direct_eval_call: false,
            async_continuations: FxHashMap::default(),
            next_async_id: 1,
            async_scanned_before_id: 1,
            module_loader: None,
            cancelled_module_requests: FxHashSet::default(),
            unhandled_rejections: Vec::new(),
            gc_roots_scratch: Vec::new(),
            fast_hosts: Vec::new(),
            fast_getters: Vec::new(),
            #[cfg(feature = "jit")]
            jit_compiler: if crate::jit::probe_wx_support() {
                crate::jit::JitCompiler::new().ok()
            } else {
                None
            },
            #[cfg(feature = "jit")]
            code_arena: crate::jit::CodeArena::new(config.max_jit_code_bytes),
            #[cfg(feature = "jit")]
            code_cache_full: false,
            #[cfg(feature = "jit")]
            reclaiming_code: false,
            #[cfg(feature = "jit")]
            code_reclaim_ran_for_full_gc: None,
            #[cfg(feature = "jit")]
            code_age_epoch: 1,
            #[cfg(feature = "jit")]
            code_cleanup_epoch: 0,
            #[cfg(feature = "jit")]
            jit_clock_fn: default_jit_clock_ms,
            #[cfg(feature = "jit")]
            code_reclaim_first_full_pending: false,
            #[cfg(feature = "jit")]
            code_reclaim_due: false,
            #[cfg(feature = "jit")]
            code_full_poll_ticks: 0,
            #[cfg(feature = "jit")]
            last_code_reclaim_ms: 0,
            #[cfg(feature = "jit")]
            code_reclaim_wait_ms: CODE_RECLAIM_INITIAL_WAIT_MS,
            #[cfg(feature = "jit")]
            baseline_code_size_acc: (0, 0),
            #[cfg(feature = "jit")]
            cranelift_code_size_acc: (0, 0),
            #[cfg(feature = "jit")]
            baseline_compile_cost_acc: (0, 0),
            #[cfg(feature = "jit")]
            cranelift_compile_cost_acc: (0, 0),
            #[cfg(feature = "jit")]
            jit_table: Vec::new(),
            #[cfg(feature = "jit")]
            opt_refusals: std::collections::BTreeMap::new(),
            #[cfg(feature = "jit")]
            proto_backedge_work: Vec::new(),
            #[cfg(feature = "jit")]
            jit_direct_targets: Vec::new(),
            #[cfg(feature = "jit")]
            jit_direct_promote_queue: Vec::new(),
            #[cfg(feature = "jit")]
            jit_retired_code: Vec::new(),
            #[cfg(feature = "jit")]
            jit_code_ranges: std::cell::RefCell::new(JitCodeRangeIndex::default()),
            #[cfg(feature = "jit")]
            jit_ctx: None,
            #[cfg(feature = "jit")]
            jit_ctx_depth: 0,
            #[cfg(feature = "jit")]
            jit_stack_top: 0,
            #[cfg(feature = "jit")]
            jit_stack_segments: Vec::new(),
            #[cfg(feature = "jit")]
            saved_jit_entries: Vec::new(),
            #[cfg(feature = "jit")]
            active_fast_jit_ctxs: Vec::new(),
            #[cfg(feature = "jit")]
            jit_cache_vm_ptr: 0,
            #[cfg(feature = "jit")]
            jit_cache_realm_index: u32::MAX,
            #[cfg(feature = "jit")]
            jit_cache_gc_runs: u64::MAX,
            #[cfg(feature = "jit")]
            jit_cache_global_epoch: u64::MAX,
            #[cfg(feature = "jit")]
            jit_cache_scalar_repl_ver: u64::MAX,
            #[cfg(feature = "jit")]
            jit_cache_max_call_depth: 0,
            #[cfg(feature = "jit")]
            jit_cache_reg_stack_cap: 0,
            #[cfg(feature = "jit")]
            jit_cache_direct_targets_ptr: 0,
            #[cfg(feature = "jit")]
            jit_cache_direct_targets_len: 0,
            #[cfg(feature = "jit")]
            jit_prop_exit_kind: 0,
            #[cfg(feature = "jit")]
            jit_reentry_caller: "other",
            jit_stats_enabled: std::env::var_os("JITSTATS").is_some(),
            global_lex_tables: Vec::new(),
            #[cfg(feature = "jit")]
            mega_prop_cache: vec![MegaPropEntry::default(); MEGA_PROP_CACHE_LEN].into_boxed_slice(),
            shape_enum_arrays: Vec::new(),
            shape_enum_array_indices: Vec::new(),
            spread_plan_cache: FxHashMap::default(),
            assign_plan_cache: FxHashMap::default(),
            #[cfg(feature = "jit")]
            jit_detail_stats: None,
            #[cfg(feature = "jit")]
            osr_unboxed_cache: FxHashMap::default(),
            #[cfg(feature = "jit")]
            osr_boxed_cache: FxHashMap::default(),
            #[cfg(feature = "jit")]
            sync_jit: config.sync_jit,
            #[cfg(feature = "jit")]
            realm_id: {
                static NEXT_REALM_ID: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(1);
                NEXT_REALM_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            #[cfg(feature = "jit")]
            bg_cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "jit")]
            bg_has_completed: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(feature = "jit")]
            bg_completed: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
            #[cfg(feature = "jit")]
            pending_bg_jobs: crate::fxhash::FxHashSet::default(),
            #[cfg(feature = "jit")]
            bg_in_flight: 0,
            #[cfg(feature = "jit")]
            bg_pending_estimated_bytes: 0,
            #[cfg(feature = "jit")]
            bg_pending_estimates: FxHashMap::default(),
            #[cfg(feature = "jit")]
            next_bg_job_id: 1,
            #[cfg(feature = "jit")]
            bg_job_roots: FxHashMap::default(),
            #[cfg(feature = "jit")]
            bg_dead_job_ids: FxHashSet::default(),
        }
    }

    /// Enables or disables post-minor-GC verification of outgoing edges from live `Old` cells.
    #[cfg(any(test, feature = "gc-verify-edges"))]
    pub fn set_verify_minor_gc_edges(&mut self, enabled: bool) {
        self.heap.set_verify_minor_gc_edges(enabled);
    }

    /// Enables or disables native JIT compilation and execution for this VM.
    ///
    /// When the `jit` feature is disabled, or when the process cannot map W^X executable
    /// memory (for example under a seccomp filter), enabling the JIT is a no-op.
    pub fn set_jit_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "jit")]
        {
            if enabled {
                self.bg_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                if self.jit_compiler.is_none() && crate::jit::probe_wx_support() {
                    self.jit_compiler = crate::jit::JitCompiler::new().ok();
                }
            } else {
                self.jit_compiler = None;
                self.bg_cancel
                    .store(true, std::sync::atomic::Ordering::Release);
                crate::jit::bg::cancel_realm(self.realm_id);
                self.pending_bg_jobs.clear();
                self.bg_in_flight = 0;
                self.bg_pending_estimated_bytes = 0;
                self.bg_pending_estimates.clear();
                self.bg_job_roots.clear();
                self.bg_has_completed
                    .store(false, std::sync::atomic::Ordering::Release);
                if let Ok(mut guard) = self.bg_completed.lock() {
                    guard.clear();
                }
                let jit_active = self.jit_code_active();
                if jit_active {
                    for mut entry in self.jit_table.drain(..).flatten() {
                        Self::replace_jit_compiled(
                            &mut entry.compiled,
                            None,
                            true,
                            &mut self.jit_retired_code,
                        );
                    }
                    for mut entry in self.osr_unboxed_cache.drain().map(|(_, v)| v) {
                        Self::replace_jit_compiled(
                            &mut entry.compiled,
                            None,
                            true,
                            &mut self.jit_retired_code,
                        );
                    }
                    for mut entry in self.osr_boxed_cache.drain().map(|(_, v)| v) {
                        Self::replace_jit_compiled(
                            &mut entry.compiled,
                            None,
                            true,
                            &mut self.jit_retired_code,
                        );
                    }
                } else {
                    self.jit_table.clear();
                    self.osr_unboxed_cache.clear();
                    self.osr_boxed_cache.clear();
                }
                self.opt_refusals.clear();
                self.jit_direct_targets.clear();
                self.jit_direct_promote_queue.clear();
                self.invalidate_jit_code_ranges();
            }
        }
        #[cfg(not(feature = "jit"))]
        let _ = enabled;
    }

    /// Returns whether any native JIT frame or `JitContext` entry is currently active.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_code_active(&self) -> bool {
        self.jit_ctx_depth > 0 || self.frames.has_jit_frames()
    }

    /// Replaces a compiled JIT code slot, retiring the previous `Arc` if JIT code is active.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn replace_jit_compiled(
        slot: &mut Option<std::sync::Arc<crate::jit::CompiledNativeFn>>,
        new_fn: Option<std::sync::Arc<crate::jit::CompiledNativeFn>>,
        jit_active: bool,
        retired: &mut Vec<std::sync::Arc<crate::jit::CompiledNativeFn>>,
    ) {
        if let Some(old_fn) = std::mem::replace(slot, new_fn)
            && jit_active
        {
            retired.push(old_fn);
        }
    }

    /// Returns the current monotonic timestamp in milliseconds for JIT code cache retry timing.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_clock_now_ms(&self) -> u64 {
        (self.jit_clock_fn)()
    }

    /// Returns `true` if `evicted_epoch` matches the current cleanup epoch and fewer than
    /// [`CODE_RECLAIM_INITIAL_WAIT_MS`] (500 ms) have elapsed since the last `reclaim_code` pass.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn is_eviction_blocked(&self, evicted_epoch: Option<u64>) -> bool {
        evicted_epoch == Some(self.code_cleanup_epoch)
            && self
                .jit_clock_now_ms()
                .saturating_sub(self.last_code_reclaim_ms)
                < CODE_RECLAIM_INITIAL_WAIT_MS
    }

    /// Marks the JIT code cache as full, scheduling the first-full clean-up and resetting
    /// the retry wait to 500 ms on the `false -> true` transition.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn mark_code_cache_full(&mut self) {
        if !self.code_cache_full {
            self.code_cache_full = true;
            self.code_reclaim_first_full_pending = true;
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        }
    }

    /// Clears and marks dirty the sorted JIT code range index so the next stack walk rebuilds it.
    ///
    /// Clearing `ranges` immediately ensures no raw `CompiledNativeFn` pointer remains stored once
    /// the caller replaces, removes, or frees compiled code.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn invalidate_jit_code_ranges(&self) {
        self.jit_code_ranges.borrow_mut().invalidate();
    }

    /// Rebuilds the sorted JIT code range index if marked dirty or if table lengths changed.
    ///
    /// Callers mutating any `compiled` slot in `jit_table`, `osr_unboxed_cache`, `osr_boxed_cache`,
    /// or `jit_retired_code` must call [`Self::invalidate_jit_code_ranges`] so raw pointers stored
    /// in the index never dangle and in-place replacements are always reflected.
    #[cfg(feature = "jit")]
    pub(crate) fn ensure_jit_code_ranges(&self) {
        let jt_len = self.jit_table.len();
        let ou_len = self.osr_unboxed_cache.len();
        let ob_len = self.osr_boxed_cache.len();
        let ret_len = self.jit_retired_code.len();
        {
            let idx = self.jit_code_ranges.borrow();
            if !idx.dirty
                && idx.jit_table_len == jt_len
                && idx.osr_unboxed_len == ou_len
                && idx.osr_boxed_len == ob_len
                && idx.retired_len == ret_len
            {
                return;
            }
        }
        let mut idx = self.jit_code_ranges.borrow_mut();
        idx.ranges.clear();
        let push_fn = |ranges: &mut Vec<JitCodeRange>, c: &crate::jit::CompiledNativeFn| {
            let compiled = std::ptr::from_ref(c);
            let (s, e) = c.code_range();
            ranges.push(JitCodeRange {
                start: s,
                end: e,
                max_end: 0,
                compiled,
            });
            if let Some((fs, fe)) = c.fast_code_range() {
                ranges.push(JitCodeRange {
                    start: fs,
                    end: fe,
                    max_end: 0,
                    compiled,
                });
            }
        };
        for entry in self.jit_table.iter().flatten() {
            if let Some(c) = entry.compiled.as_deref() {
                push_fn(&mut idx.ranges, c);
            }
        }
        for c in &self.jit_retired_code {
            push_fn(&mut idx.ranges, c.as_ref());
        }
        for entry in self.osr_unboxed_cache.values() {
            if let Some(c) = entry.compiled.as_deref() {
                push_fn(&mut idx.ranges, c);
            }
        }
        for entry in self.osr_boxed_cache.values() {
            if let Some(c) = entry.compiled.as_deref() {
                push_fn(&mut idx.ranges, c);
            }
        }
        idx.ranges
            .sort_unstable_by_key(|r| (r.start, r.end, r.compiled as usize));
        idx.ranges
            .dedup_by_key(|r| (r.start, r.end, r.compiled as usize));
        let mut running_max = 0usize;
        for r in &mut idx.ranges {
            if r.end > running_max {
                running_max = r.end;
            }
            r.max_end = running_max;
        }
        idx.min_addr = idx.ranges.first().map_or(usize::MAX, |r| r.start);
        idx.max_addr = running_max;
        idx.jit_table_len = jt_len;
        idx.osr_unboxed_len = ou_len;
        idx.osr_boxed_len = ob_len;
        idx.retired_len = ret_len;
        idx.dirty = false;
    }

    /// Releases retired JIT code objects once no native JIT frame or entry remains active.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn clear_retired_jit_if_idle(&mut self) {
        if !self.jit_code_active() && !self.jit_retired_code.is_empty() {
            let bytes_before = self.code_arena.allocated_bytes();
            let slabs_before = self.code_arena.slab_count();
            self.jit_retired_code.clear();
            self.invalidate_jit_code_ranges();
            self.code_arena.release_unused_slab();
            let bytes_after = self.code_arena.allocated_bytes();
            let slabs_after = self.code_arena.slab_count();
            self.stats.jit_code_slabs_released = self
                .stats
                .jit_code_slabs_released
                .saturating_add(slabs_before.saturating_sub(slabs_after) as u64);
            self.stats.jit_code_bytes_in_use = bytes_after;
            if bytes_after < bytes_before || slabs_after < slabs_before {
                self.code_cache_full = false;
                self.code_reclaim_first_full_pending = false;
                self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
                self.code_cleanup_epoch = self.code_cleanup_epoch.saturating_add(1);
            }
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    fn clear_retired_jit_if_idle_raw(&mut self) {
        if !self.jit_code_active() && !self.jit_retired_code.is_empty() {
            self.jit_retired_code.clear();
            self.invalidate_jit_code_ranges();
        }
    }

    /// Sets the remaining cooperative fuel budget.
    ///
    /// When transitioning from unlimited (`u64::MAX`) to finite fuel with the `jit`
    /// feature enabled, cached JIT/OSR code compiled without fuel checks is invalidated.
    pub fn set_fuel(&mut self, fuel: u64) {
        let prev = self.fuel;
        self.fuel = fuel;
        #[cfg(feature = "jit")]
        if prev == u64::MAX && fuel != u64::MAX {
            let jit_active = self.jit_code_active();
            if jit_active {
                for mut entry in self.osr_unboxed_cache.drain().map(|(_, v)| v) {
                    Self::replace_jit_compiled(
                        &mut entry.compiled,
                        None,
                        true,
                        &mut self.jit_retired_code,
                    );
                }
                for mut entry in self.osr_boxed_cache.drain().map(|(_, v)| v) {
                    Self::replace_jit_compiled(
                        &mut entry.compiled,
                        None,
                        true,
                        &mut self.jit_retired_code,
                    );
                }
            } else {
                self.osr_unboxed_cache.clear();
                self.osr_boxed_cache.clear();
            }
            for entry in self.jit_table.iter_mut().flatten() {
                Self::replace_jit_compiled(
                    &mut entry.compiled,
                    None,
                    jit_active,
                    &mut self.jit_retired_code,
                );
            }
            for slot in &mut self.jit_direct_targets {
                slot.fn_ptr = std::ptr::null();
                slot.construct_fn_ptr = std::ptr::null();
                slot.fast_fn_ptr = std::ptr::null();
            }
            self.invalidate_jit_code_ranges();
        }
        #[cfg(not(feature = "jit"))]
        let _ = prev;
    }

    /// Interns every string constant and returns the keys parallel to `constants`.
    fn resolve_const_keys(
        &mut self,
        constants: &[crate::bytecode::Constant],
    ) -> std::sync::Arc<[Option<crate::atom::PropertyKey>]> {
        constants
            .iter()
            .map(|c| match c {
                crate::bytecode::Constant::String(s) => Some(self.shapes.atoms.key(s)),
                crate::bytecode::Constant::Utf16String(units) => {
                    let encoded = crate::heap::encode_utf16_key(units);
                    Some(self.shapes.atoms.key(&encoded))
                }
                crate::bytecode::Constant::Number(_) | crate::bytecode::Constant::BigInt(_) => None,
            })
            .collect()
    }
}

/// Mapping from compiler-local `FunctionProto` indices to VM `protos` indices.
pub(crate) enum ProtoRemap {
    Base(u32),
    Map(Vec<u32>),
}

impl ProtoRemap {
    #[inline]
    fn is_identity(&self) -> bool {
        matches!(self, Self::Base(0))
    }

    #[inline]
    pub(crate) fn map(&self, local_id: u32) -> u32 {
        match self {
            Self::Base(base) => local_id.saturating_add(*base),
            Self::Map(map) => map.get(local_id as usize).copied().unwrap_or(local_id),
        }
    }

    pub(crate) fn into_proto_ids(self, count: usize) -> Vec<u32> {
        match self {
            Self::Base(base) => (0..count).map(|i| base.saturating_add(i as u32)).collect(),
            Self::Map(map) => map,
        }
    }
}

impl Vm {
    /// Returns the current generation counter for `proto_id`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn proto_gen(&self, proto_id: u32) -> u32 {
        self.proto_generations
            .get(proto_id as usize)
            .copied()
            .unwrap_or(0)
    }

    /// Marks `proto_id` as having an inline cache that may reference a young GC cell.
    #[inline]
    pub(crate) fn mark_proto_ic_young(&mut self, proto_id: u32) {
        let idx = proto_id as usize;
        if let Some(proto) = self.protos.get_mut(idx) {
            proto.has_ic_handles = true;
        }
        if idx >= self.ic_young_seen.len() {
            self.ic_young_seen.resize(idx + 1, false);
        }
        if !self.ic_young_seen[idx] {
            self.ic_young_seen[idx] = true;
            self.ic_young_protos.push(proto_id);
        }
    }

    /// Ensures any weak heap handles in `proto_id`'s inline caches are fresh
    /// with respect to the latest full GC cycle.
    #[inline]
    pub(crate) fn ensure_proto_ics_fresh(&mut self, proto_id: u32) {
        let epoch = self.full_gc_ic_epoch;
        let Some(proto) = self.protos.get_mut(proto_id as usize) else {
            return;
        };
        if proto.ic_gc_epoch == epoch {
            return;
        }
        if !proto.has_ic_handles {
            proto.ic_gc_epoch = epoch;
            return;
        }
        proto.clear_heap_handle_ics(epoch);
    }

    /// Returns a cached heap string value for `key`, allocating and storing it on cache miss.
    #[inline]
    pub(crate) fn get_or_alloc_atom_str(
        &mut self,
        key: crate::atom::PropertyKey,
    ) -> EcmaResult<JsValue> {
        if let crate::atom::PropertyKey::String(atom) = key {
            let idx = atom.0 as usize;
            if let Some(&cached) = self.atom_str_cache.get(idx)
                && !cached.is_empty()
            {
                return Ok(cached);
            }
            let h = self
                .heap
                .alloc_str_from_property_key(key, &self.shapes.atoms)?;
            self.heap.set_string_cached_atom(h, atom);
            let v = JsValue::from_handle(h);
            if self.atom_str_cache.len() <= idx {
                self.atom_str_cache.resize(idx + 1, JsValue::empty());
            }
            self.atom_str_cache[idx] = v;
            return Ok(v);
        }
        Ok(JsValue::from_handle(
            self.heap
                .alloc_str_from_property_key(key, &self.shapes.atoms)?,
        ))
    }

    /// Marks `proto_id` as having a `proto_str_cache` row written since the last GC.
    #[inline]
    pub(crate) fn mark_str_cache_dirty(&mut self, proto_id: u32) {
        let idx = proto_id as usize;
        if idx >= self.dirty_str_cache_seen.len() {
            self.dirty_str_cache_seen.resize(idx + 1, false);
        }
        if !self.dirty_str_cache_seen[idx] {
            self.dirty_str_cache_seen[idx] = true;
            self.dirty_str_cache_protos.push(proto_id);
        }
    }

    /// Marks `native_id` as having a `native_props` entry written since the last GC.
    #[inline]
    pub(crate) fn mark_native_prop_dirty(&mut self, native_id: u32) {
        let idx = native_id as usize;
        if idx >= self.dirty_native_props_seen.len() {
            self.dirty_native_props_seen.resize(idx + 1, false);
        }
        if !self.dirty_native_props_seen[idx] {
            self.dirty_native_props_seen[idx] = true;
            self.dirty_native_props.push(native_id);
        }
    }

    /// Marks `native_id` as having a `native_protos` entry written since the last GC.
    #[inline]
    pub(crate) fn mark_native_proto_dirty(&mut self, native_id: u32) {
        let idx = native_id as usize;
        if idx >= self.dirty_native_protos_seen.len() {
            self.dirty_native_protos_seen.resize(idx + 1, false);
        }
        if !self.dirty_native_protos_seen[idx] {
            self.dirty_native_protos_seen[idx] = true;
            self.dirty_native_protos.push(native_id);
        }
    }

    /// Marks `native_id` as having a `natives` entry allocated or mutated since the last GC.
    #[inline]
    pub(crate) fn mark_native_dirty(&mut self, native_id: u32) {
        let idx = native_id as usize;
        if idx >= self.dirty_natives_seen.len() {
            self.dirty_natives_seen.resize(idx + 1, false);
        }
        if !self.dirty_natives_seen[idx] {
            self.dirty_natives_seen[idx] = true;
            self.dirty_natives.push(native_id);
        }
    }

    /// Sets a custom `[[Prototype]]` for a non-`Object` cell in `instance_protos`
    /// and marks the entry dirty so minor GC roots the newly written value.
    /// Updates the custom `[[Prototype]]` side-table for a non-`Object` built-in instance,
    /// updates header word 0 (`FAST_META_SLOW`) so JIT proto-IC fast paths reject custom
    /// prototypes in a single load, and notifies validity cells if `obj` is itself a prototype.
    #[inline]
    pub(crate) fn set_instance_proto(&mut self, obj: Handle, proto: Option<Handle>) {
        let stores_header_proto = matches!(
            obj.kind(),
            HeapKind::Array
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::RegExp
                | HeapKind::DataView
                | HeapKind::Promise
                | HeapKind::ArrayBuffer
                | HeapKind::SharedArrayBuffer
                | HeapKind::WeakMap
                | HeapKind::WeakSet
                | HeapKind::WeakRef
                | HeapKind::FinalizationRegistry
                | HeapKind::TypedArray
                | HeapKind::Generator
        );
        if !stores_header_proto {
            let old_proto = self.instance_protos.insert(obj, proto).flatten();
            if proto.is_some() {
                self.dirty_instance_protos.insert(obj);
            }
            if old_proto != proto {
                self.on_set_prototype_of(obj, old_proto, proto);
            }
            return;
        }
        let default_proto = self.default_proto_for_handle(&self.cur_realm, obj);
        let old_proto = if !self.instance_protos.is_empty()
            && let Some(&p) = self.instance_protos.get(&obj)
        {
            p
        } else {
            let idx = self.heap.cell_proto_index(obj);
            if idx != 0 {
                Some(Handle::new(HeapKind::Object, idx))
            } else {
                default_proto
            }
        };
        // Write the real prototype into Header::proto (with GC write barrier).
        self.heap.set_cell_proto(obj, proto);
        // Only keep a side-table entry when `null` (to distinguish from early bootstrap `0`)
        // or when the prototype is not a plain `HeapKind::Object` (e.g. a Proxy/Function).
        let needs_side_entry = match proto {
            None => true,
            Some(p) => p.kind() != HeapKind::Object,
        };
        if needs_side_entry {
            self.instance_protos.insert(obj, proto);
            if proto.is_some() {
                self.dirty_instance_protos.insert(obj);
            }
        } else if !self.instance_protos.is_empty() {
            self.instance_protos.remove(&obj);
        }
        if !self.array_props.contains_key(&obj) {
            match obj.kind() {
                HeapKind::Array => {
                    if proto == default_proto {
                        self.heap.mark_array_fast(obj);
                    } else {
                        self.heap.mark_array_slow(obj);
                    }
                }
                HeapKind::Map | HeapKind::Set => {
                    if proto == default_proto {
                        self.heap.mark_collection_fast(obj);
                    } else {
                        self.heap.mark_collection_slow(obj);
                    }
                }
                HeapKind::TypedArray => {}
                _ => {
                    if proto == default_proto {
                        self.heap.mark_builtin_fast(obj);
                    } else {
                        self.heap.mark_builtin_slow(obj);
                    }
                }
            }
        }
        if old_proto != proto {
            self.on_set_prototype_of(obj, old_proto, proto);
        }
    }

    /// Clears all minor-GC dirty root lists after a minor or full GC completes.
    fn clear_minor_root_dirty(&mut self) {
        self.young_template_handles.clear();
        for pid in self.dirty_str_cache_protos.drain(..) {
            if let Some(flag) = self.dirty_str_cache_seen.get_mut(pid as usize) {
                *flag = false;
            }
        }
        for nid in self.dirty_native_props.drain(..) {
            if let Some(flag) = self.dirty_native_props_seen.get_mut(nid as usize) {
                *flag = false;
            }
        }
        for nid in self.dirty_native_protos.drain(..) {
            if let Some(flag) = self.dirty_native_protos_seen.get_mut(nid as usize) {
                *flag = false;
            }
        }
        for nid in self.dirty_natives.drain(..) {
            if let Some(flag) = self.dirty_natives_seen.get_mut(nid as usize) {
                *flag = false;
            }
        }
        self.dirty_instance_protos.clear();
        self.dirty_private_bags.clear();
        #[cfg(feature = "jit")]
        self.dirty_const_str_protos.clear();
        self.microtasks_scanned_prefix = self.microtasks.len();
        self.async_scanned_before_id = self.next_async_id;
    }

    /// Returns tracked off-heap function data bytes (counted in the full-GC trigger only).
    #[inline]
    pub fn external_bytes(&self) -> usize {
        self.heap.external_bytes()
    }

    /// Returns total heap bytes owned by inline property caches across all live prototypes.
    #[inline]
    pub fn total_ic_memory_bytes(&self) -> usize {
        self.live_protos
            .iter()
            .filter_map(|&pid| self.protos.get(pid as usize))
            .map(FunctionProto::ic_memory_bytes)
            .sum()
    }

    /// Synchronizes `self.heap`'s `external_bytes` with the current heap memory owned by
    /// `self.protos[proto_id]`.
    pub(crate) fn sync_proto_external_bytes(&mut self, proto_id: usize) {
        let Some(proto) = self.protos.get(proto_id) else {
            return;
        };
        let new_bytes = proto.external_memory_bytes();
        if proto_id >= self.proto_external_bytes.len() {
            self.proto_external_bytes.resize(proto_id + 1, 0);
        }
        let old_bytes = self.proto_external_bytes[proto_id];
        if new_bytes == old_bytes {
            return;
        }
        self.proto_external_bytes[proto_id] = new_bytes;
        if new_bytes > old_bytes {
            self.heap.add_external_bytes(new_bytes - old_bytes);
        } else {
            self.heap.sub_external_bytes(old_bytes - new_bytes);
        }
    }

    /// Adds an O(1) byte delta to `self.proto_external_bytes[proto_id]` and
    /// `self.heap`'s `external_bytes`.
    #[inline]
    pub(crate) fn add_proto_external_bytes(&mut self, proto_id: usize, delta: usize) {
        if delta == 0 {
            return;
        }
        if proto_id >= self.proto_external_bytes.len() {
            self.proto_external_bytes.resize(proto_id + 1, 0);
        }
        self.proto_external_bytes[proto_id] =
            self.proto_external_bytes[proto_id].saturating_add(delta);
        self.heap.add_external_bytes(delta);
    }

    /// Subtracts and clears tracked external bytes for a reclaimed prototype in O(1).
    #[inline]
    fn clear_proto_external_bytes(&mut self, proto_id: usize) {
        let Some(slot) = self.proto_external_bytes.get_mut(proto_id) else {
            return;
        };
        let old_bytes = *slot;
        if old_bytes == 0 {
            return;
        }
        *slot = 0;
        self.heap.sub_external_bytes(old_bytes);
    }

    /// Verifies that every live prototype's incrementally tracked external byte count
    /// matches a fresh full recomputation and that their sum equals `self.heap.external_bytes()`.
    #[cfg(debug_assertions)]
    fn debug_audit_external_bytes(&self) {
        let mut tracked_sum = 0usize;
        for &pid_u32 in &self.live_protos {
            let pid = pid_u32 as usize;
            let Some(proto) = self.protos.get(pid) else {
                continue;
            };
            let actual = proto.external_memory_bytes();
            let tracked = self.proto_external_bytes.get(pid).copied().unwrap_or(0);
            debug_assert_eq!(
                tracked, actual,
                "proto {pid} external_bytes drift: tracked={tracked}, actual={actual}"
            );
            tracked_sum = tracked_sum.saturating_add(tracked);
        }
        let expected_ext = tracked_sum
            .saturating_add(self.accounted_validity_cell_bytes)
            .saturating_add(self.accounted_script_cache_bytes);
        let heap_ext = self.heap.external_bytes();
        debug_assert_eq!(
            expected_ext, heap_ext,
            "total external_bytes drift: sum(proto_external_bytes)={tracked_sum} + validity_cell_bytes={} + script_cache_bytes={} != heap.external_bytes()={heap_ext}",
            self.accounted_validity_cell_bytes, self.accounted_script_cache_bytes
        );
    }

    /// Allocates a single prototype slot, reusing a dead ID from [`Vm::free_protos`] if available.
    #[cfg(all(test, feature = "jit"))]
    pub(crate) fn alloc_proto(&mut self, proto: FunctionProto) -> u32 {
        let pid = if let Some(pid) = self.free_protos.pop() {
            let idx = pid as usize;
            if let Some(slot) = self.protos.get_mut(idx) {
                *slot = proto;
            }
            self.live_protos.push(pid);
            pid
        } else {
            let pid = self.protos.len() as u32;
            self.protos.push(proto);
            if self.proto_generations.len() <= pid as usize {
                self.proto_generations.push(0);
            }
            self.live_protos.push(pid);
            pid
        };
        self.sync_proto_external_bytes(pid as usize);
        pid
    }

    /// Rebases `MakeClosure` prototype IDs in `new_protos`, installs them into `self.protos`
    /// (reusing dead IDs from [`Vm::free_protos`]), and returns the remapped `entry_id`.
    pub(crate) fn rebase_and_load_protos(
        &mut self,
        new_protos: &mut Vec<FunctionProto>,
        entry_id: u32,
    ) -> u32 {
        let remap = self.rebase_and_load_protos_with_map(new_protos);
        remap.map(entry_id)
    }

    /// Rebases `MakeClosure` prototype IDs in `new_protos`, installs them into `self.protos`
    /// (reusing dead IDs from [`Vm::free_protos`]), and returns the ID mapping.
    pub(crate) fn rebase_and_load_protos_with_map(
        &mut self,
        new_protos: &mut Vec<FunctionProto>,
    ) -> ProtoRemap {
        for proto in new_protos.iter_mut() {
            proto.const_keys = self.resolve_const_keys(&proto.constants);
        }
        if self.free_protos.is_empty() {
            let base_id = self.protos.len() as u32;
            let count = new_protos.len() as u32;
            for proto in new_protos.iter_mut() {
                if base_id > 0 {
                    for op in std::sync::Arc::make_mut(&mut proto.code) {
                        if let OpCode::MakeClosure { proto_id, .. } = op {
                            *proto_id = proto_id.saturating_add(base_id);
                        }
                    }
                }
                proto.refresh_child_protos();
            }
            self.protos.append(new_protos);
            let needed = self.protos.len();
            if self.proto_generations.len() < needed {
                self.proto_generations.resize(needed, 0);
            }
            self.live_protos.reserve(count as usize);
            for offset in 0..count {
                let pid = base_id + offset;
                self.live_protos.push(pid);
                self.sync_proto_external_bytes(pid as usize);
            }
            return ProtoRemap::Base(base_id);
        }
        let count = new_protos.len();
        let mut map = Vec::with_capacity(count);
        for proto in new_protos.drain(..) {
            let pid = if let Some(reused) = self.free_protos.pop() {
                if let Some(slot) = self.protos.get_mut(reused as usize) {
                    *slot = proto;
                }
                reused
            } else {
                let next = self.protos.len() as u32;
                self.protos.push(proto);
                if self.proto_generations.len() <= next as usize {
                    self.proto_generations.push(0);
                }
                next
            };
            self.live_protos.push(pid);
            map.push(pid);
        }
        for &pid in &map {
            if let Some(proto) = self.protos.get_mut(pid as usize) {
                for op in std::sync::Arc::make_mut(&mut proto.code) {
                    if let OpCode::MakeClosure { proto_id, .. } = op
                        && let Some(&mapped) = map.get(*proto_id as usize)
                    {
                        *proto_id = mapped;
                    }
                }
                proto.refresh_child_protos();
            }
            self.sync_proto_external_bytes(pid as usize);
        }
        ProtoRemap::Map(map)
    }

    /// Materializes a lazily deferred inner function prototype on its first invocation.
    pub(crate) fn materialize_lazy_proto(&mut self, proto_id: u32) -> EcmaResult<()> {
        let Some(lazy) = self.protos.get_mut(proto_id as usize).and_then(|p| {
            let lazy = p.lazy_body.take()?;
            p.call_flags &= !crate::bytecode::CALL_FLAG_LAZY;
            Some(lazy)
        }) else {
            return Ok(());
        };
        let (mut compiled, mut nested) = {
            let src_arc = self
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.source_arc.as_ref());
            match Compiler::compile_lazy_body(&lazy, src_arc) {
                Ok(out) => out,
                Err(err) => {
                    if let Some(slot) = self.protos.get_mut(proto_id as usize) {
                        slot.lazy_body = Some(lazy);
                        slot.call_flags |= crate::bytecode::CALL_FLAG_LAZY;
                    }
                    return Err(err);
                }
            }
        };
        let has_nested = !nested.is_empty();
        if has_nested && let Some(slot) = self.protos.get(proto_id as usize) {
            if let Some(src_arc) = &slot.source_arc {
                FunctionProto::attach_source_arc(&mut nested, src_arc);
            }
            if let Some(origin_arc) = &slot.script_origin {
                FunctionProto::attach_origin(&mut nested, origin_arc);
            }
        }
        let remap_nested = if has_nested {
            self.rebase_and_load_protos_with_map(&mut nested)
        } else {
            ProtoRemap::Base(0)
        };
        let const_keys = if compiled.constants.is_empty() {
            std::sync::Arc::from([])
        } else {
            self.resolve_const_keys(&compiled.constants)
        };
        if !remap_nested.is_identity() {
            for op in std::sync::Arc::make_mut(&mut compiled.code) {
                if let OpCode::MakeClosure {
                    proto_id: child_id, ..
                } = op
                {
                    *child_id = remap_nested.map(*child_id);
                }
            }
        }
        if let Some(slot) = self.protos.get_mut(proto_id as usize) {
            slot.take_ics_from(&mut compiled);
            slot.reg_count = compiled.reg_count;
            slot.arguments_reg = compiled.arguments_reg;
            slot.code = compiled.code;
            slot.constants = compiled.constants;
            slot.const_keys = const_keys;
            slot.live_proto_ics = compiled.live_proto_ics;
            slot.call_ics = compiled.call_ics;
            slot.template_sites = compiled.template_sites;
            slot.pc_offsets = compiled.pc_offsets;
            slot.has_loop = compiled.has_loop;
            slot.observes_lexical_this = compiled.observes_lexical_this;
            slot.call_flags = compiled.call_flags;
            slot.lazy_body = None;
            if has_nested {
                slot.refresh_child_protos();
            }
            slot.sync_call_flags();
        }
        self.sync_proto_external_bytes(proto_id as usize);
        self.stats.lazy_compilations += 1;
        Ok(())
    }

    /// Parses, compiles, and evaluates an ECMAScript script source string.
    pub fn eval_source(&mut self, source: &str) -> EcmaResult<JsValue> {
        self.eval_source_with_phase(source).map_err(|(_, e)| e)
    }

    /// Parses, compiles, and evaluates a shared ECMAScript script source,
    /// retaining `source`'s `Arc<str>` allocation in the script cache without copying.
    pub fn eval_source_shared(&mut self, source: Arc<str>) -> EcmaResult<JsValue> {
        self.eval_source_shared_with_phase(source)
            .map_err(|(_, e)| e)
    }

    /// Parses, compiles, and evaluates a script with an explicit [`crate::bytecode::ScriptOrigin`].
    pub fn eval_with_origin(
        &mut self,
        source: &str,
        origin: crate::bytecode::ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.eval_source_with_kind_and_phase_inner(
            source,
            None,
            ScriptCacheKind::Script,
            Some(origin),
        )
        .map_err(|(_, e)| e)
    }

    /// Parses, compiles, and evaluates a shared script source with an explicit
    /// [`crate::bytecode::ScriptOrigin`].
    pub fn eval_shared_with_origin(
        &mut self,
        source: Arc<str>,
        origin: crate::bytecode::ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.eval_source_with_kind_and_phase_inner(
            &source,
            Some(&source),
            ScriptCacheKind::Script,
            Some(origin),
        )
        .map_err(|(_, e)| e)
    }

    /// Captures a compact, allocation-free reference to the current top call frame
    /// for lazy formatting of `eval` / `new Function` stack origins.
    #[inline]
    pub(crate) fn capture_caller_eval_info(&self) -> Option<crate::bytecode::EvalCallerInfo> {
        let frame = self.frames.last()?;
        let pc = u32::try_from(frame.ip.saturating_sub(1)).unwrap_or(0);
        Some(crate::bytecode::EvalCallerInfo {
            proto_id: frame.proto_id,
            pc,
        })
    }

    /// Returns `true` when an `eval` script has top-level `let`/`const`/`class`
    /// declarations so wrapping the body in a block isolates them in a fresh
    /// lexical environment (allowing top-level functions in the same `eval` to
    /// capture them) without leaking into `vm.cur_realm.globals` or breaking
    /// hoisted `var` bindings.
    fn eval_needs_lexical_wrapper(stmts: &[crate::ast::Stmt]) -> bool {
        use crate::ast::{Stmt, VarKind};
        stmts.iter().any(|s| match s {
            Stmt::VarDecl {
                kind: VarKind::Let | VarKind::Const,
                ..
            }
            | Stmt::Class(_) => true,
            Stmt::VarDeclList(decls) => Self::eval_needs_lexical_wrapper(decls),
            _ => false,
        })
    }

    /// Strips a leading ECMAScript `#!` hashbang comment line, if present.
    pub(crate) fn strip_hashbang(source: &str) -> &str {
        let Some(rest) = source.strip_prefix("#!") else {
            return source;
        };
        match rest.find(['\n', '\r', '\u{2028}', '\u{2029}']) {
            Some(idx) => {
                let after = &rest[idx..];
                if let Some(s) = after.strip_prefix("\r\n") {
                    s
                } else {
                    let ch = after.chars().next().map_or(0, char::len_utf8);
                    &after[ch..]
                }
            }
            None => "",
        }
    }

    /// Returns a `void 0;` expression statement used to clear the completion
    /// value of an injected `"use strict";` directive without referencing globals.
    pub(crate) fn void_zero_stmt() -> crate::ast::Stmt {
        crate::ast::Stmt::Expr(
            crate::ast::Expr::Unary {
                op: crate::ast::UnaryOp::Void,
                arg: Box::new(crate::ast::Expr::Number(0.0)),
                offset: u32::MAX,
            },
            u32::MAX,
        )
    }

    /// Collects simple `var` identifier declarations in `stmts` for strict-eval
    /// block isolation. Returns `false` if any hoisted `var` uses a destructuring
    /// pattern or loop-header binding that cannot be rewritten simply.
    fn collect_simple_eval_vars(
        stmts: &[crate::ast::Stmt],
        var_names: &mut Vec<String>,
        seen: &mut crate::fxhash::FxHashSet<String>,
        has_top_fn: &mut bool,
        is_top_level: bool,
    ) -> bool {
        use crate::ast::{ForInit, Pattern, Stmt, VarKind};
        for stmt in stmts {
            match stmt {
                Stmt::Function(_) if is_top_level => *has_top_fn = true,
                Stmt::VarDecl {
                    kind: VarKind::Var,
                    pattern,
                    ..
                } => match pattern {
                    Pattern::Ident(name) => {
                        if seen.insert(name.clone()) {
                            var_names.push(name.clone());
                        }
                    }
                    _ => return false,
                },
                Stmt::VarDeclList(decls) => {
                    if !Self::collect_simple_eval_vars(
                        decls,
                        var_names,
                        seen,
                        has_top_fn,
                        is_top_level,
                    ) {
                        return false;
                    }
                }
                Stmt::Block(body) => {
                    if !Self::collect_simple_eval_vars(body, var_names, seen, has_top_fn, false) {
                        return false;
                    }
                }
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    if !Self::collect_simple_eval_vars(
                        std::slice::from_ref(then_branch.as_ref()),
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                    if let Some(els) = else_branch
                        && !Self::collect_simple_eval_vars(
                            std::slice::from_ref(els.as_ref()),
                            var_names,
                            seen,
                            has_top_fn,
                            false,
                        )
                    {
                        return false;
                    }
                }
                Stmt::While { body, .. }
                | Stmt::DoWhile { body, .. }
                | Stmt::Labeled { body, .. }
                | Stmt::With { body, .. } => {
                    if !Self::collect_simple_eval_vars(
                        std::slice::from_ref(body.as_ref()),
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                }
                Stmt::For(f) => {
                    if matches!(f.init, Some(ForInit::Vars(VarKind::Var, _))) {
                        return false;
                    }
                    if !Self::collect_simple_eval_vars(
                        std::slice::from_ref(f.body.as_ref()),
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                }
                Stmt::ForIn(fi) => {
                    if fi.kind == Some(VarKind::Var) {
                        return false;
                    }
                    if !Self::collect_simple_eval_vars(
                        std::slice::from_ref(fi.body.as_ref()),
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                }
                Stmt::ForOf(fo) => {
                    if fo.kind == Some(VarKind::Var) {
                        return false;
                    }
                    if !Self::collect_simple_eval_vars(
                        std::slice::from_ref(fo.body.as_ref()),
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                }
                Stmt::Switch(sw) => {
                    for case in &sw.cases {
                        if !Self::collect_simple_eval_vars(
                            &case.body, var_names, seen, has_top_fn, false,
                        ) {
                            return false;
                        }
                    }
                }
                Stmt::Try(try_stmt) => {
                    if !Self::collect_simple_eval_vars(
                        &try_stmt.block,
                        var_names,
                        seen,
                        has_top_fn,
                        false,
                    ) {
                        return false;
                    }
                    if let Some(catch_body) = &try_stmt.catch_body
                        && !Self::collect_simple_eval_vars(
                            catch_body, var_names, seen, has_top_fn, false,
                        )
                    {
                        return false;
                    }
                    if let Some(finally_body) = &try_stmt.finally_body
                        && !Self::collect_simple_eval_vars(
                            finally_body,
                            var_names,
                            seen,
                            has_top_fn,
                            false,
                        )
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Wraps a strict `eval` script body in a fresh block with hoisted `let`
    /// bindings for any simple `var` declarations so neither `var` nor
    /// `function` declarations leak into the caller or global environment.
    pub(crate) fn isolate_strict_eval_vars(program: &mut crate::ast::Program) {
        use crate::ast::{Expr, Pattern, Stmt, VarKind};
        if program.is_module {
            return;
        }
        let mut split = 0usize;
        while split < program.body.len()
            && matches!(&program.body[split], Stmt::Expr(Expr::String(_), _))
        {
            split += 1;
        }
        if split >= program.body.len() {
            return;
        }
        let mut var_names = Vec::new();
        let mut seen = crate::fxhash::FxHashSet::default();
        let mut has_top_fn = false;
        let has_lex = program.body[split..].iter().any(|s| match s {
            Stmt::VarDecl {
                kind: VarKind::Let | VarKind::Const,
                ..
            }
            | Stmt::Class(_) => true,
            Stmt::VarDeclList(decls) => Self::eval_needs_lexical_wrapper(decls),
            _ => false,
        });
        if !Self::collect_simple_eval_vars(
            &program.body[split..],
            &mut var_names,
            &mut seen,
            &mut has_top_fn,
            true,
        ) {
            return;
        }
        if var_names.is_empty() && !has_top_fn && !has_lex {
            return;
        }
        let mut block_body = program.body.split_off(split);
        if !var_names.is_empty() {
            let mut hoisted = Vec::with_capacity(var_names.len() + block_body.len());
            for name in var_names {
                hoisted.push(Stmt::VarDecl {
                    kind: VarKind::Let,
                    pattern: Pattern::Ident(name),
                    init: None,
                    init_offset: u32::MAX,
                });
            }
            hoisted.extend(block_body);
            block_body = hoisted;
        }
        program.body.push(Stmt::Block(block_body));
    }

    fn run_direct_eval(
        &mut self,
        entry_id: u32,
        caller: &DirectEvalCtx,
        callee: JsValue,
        initial_context: Option<Handle>,
        alloc_eval_id: bool,
    ) -> EcmaResult<JsValue> {
        let (this_val, new_target) = (caller.this_val, caller.new_target);
        self.pending_exception = None;
        self.pending_error_frames = PendingErrorFrames::None;
        let reg_count = self
            .protos
            .get(entry_id as usize)
            .map_or(1, |p| p.reg_count);
        let mut frame = Frame::new(entry_id, 0, reg_count as usize, this_val);
        frame.callee = callee;
        frame.set_context(initial_context);
        let frame_idx = self.push_frame(frame)?;
        if !new_target.is_undefined()
            && let Some(extras) = self.frames.extras_or_alloc(frame_idx)
        {
            extras.new_target = new_target;
        }
        if !caller.with_stack.is_empty()
            && let Some(extras) = self.frames.extras_or_alloc(frame_idx)
        {
            extras.with_stack.clone_from(&caller.with_stack);
        }
        if alloc_eval_id {
            let eval_id = self.next_script_eval_id;
            self.next_script_eval_id = self.next_script_eval_id.wrapping_add(1).max(1);
            if let Some(e) = self.frames.extras_or_alloc(frame_idx) {
                e.eval_id = eval_id;
            }
        }
        let res = self.run_frame_loop(frame_idx);
        let updated_this = self.frames.get(frame_idx).map(|f| f.this_val);
        let _ = self.pop_frame();
        if this_val.is_empty()
            && let Some(ut) = updated_this
            && !ut.is_empty()
        {
            let target_fn = callee.as_handle();
            for i in (0..self.frames.len()).rev() {
                let matches_target = target_fn.is_some()
                    && self.frames.get(i).and_then(|f| f.callee.as_handle()) == target_fn;
                if let Some(f) = self.frames.get_mut(i)
                    && f.this_val.is_empty()
                {
                    f.this_val = ut;
                }
                if matches_target {
                    break;
                }
            }
        }
        match res {
            Ok(FrameExit::Return(v)) => Ok(v),
            Ok(FrameExit::SuspendedYield { value, .. }) => Ok(value),
            Ok(FrameExit::SuspendedAsync(p)) => Ok(JsValue::from_handle(p)),
            Err(err) => Err(err),
        }
    }

    /// Evaluates `source` as an indirect `eval` in the current realm, reporting the
    /// [`EvalPhase`] on failure. Compiled sources are cached, unlike those of direct `eval`.
    pub(crate) fn eval_indirect_with_phase(
        &mut self,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.pending_exception = None;
        self.pending_error_frames = PendingErrorFrames::None;
        if let Some((entry_pid, decls, _proto_ids)) =
            self.script_cache
                .get_and_touch(ScriptCacheKind::IndirectEval, false, None, source)
        {
            self.stats.script_cache_hits = self.stats.script_cache_hits.saturating_add(1);
            let caller = self.capture_caller_eval_info();
            if let Some(proto) = self.protos.get_mut(entry_pid as usize) {
                let needs_update = proto
                    .script_origin
                    .as_deref()
                    .map_or(caller.is_some(), |o| o.eval_caller != caller);
                if needs_update {
                    let new_origin = proto.script_origin.as_deref().map_or_else(
                        || crate::bytecode::ScriptOrigin::for_eval_caller(caller),
                        |o| o.with_eval_caller(caller),
                    );
                    proto.script_origin = Some(std::sync::Arc::new(new_origin));
                }
            }
            if !decls.is_module && !decls.is_strict_eval {
                self.predeclare_script_decls(&decls, false)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
            }
            return self
                .run_script(entry_pid, source.as_bytes().contains(&b'`'))
                .map_err(|e| (EvalPhase::Runtime, e));
        }
        self.stats.script_cache_misses = self.stats.script_cache_misses.saturating_add(1);
        let mut program =
            Parser::parse_direct_eval_source(source, false, false, false, false, false, &[], &[])
                .map_err(|e| (EvalPhase::Parse, e))?;
        let is_strict_eval = !program.is_module && Self::is_strict_script_body(&program.body);
        if is_strict_eval {
            Self::isolate_strict_eval_vars(&mut program);
        } else if !program.is_module && Self::eval_needs_lexical_wrapper(&program.body) {
            let mut split = 0usize;
            while split < program.body.len()
                && matches!(
                    &program.body[split],
                    crate::ast::Stmt::Expr(crate::ast::Expr::String(_), _)
                )
            {
                split += 1;
            }
            let block_body = program.body.split_off(split);
            program.body.push(crate::ast::Stmt::Block(block_body));
        }
        let src_arc: std::sync::Arc<str> = std::sync::Arc::from(source);
        let (mut new_protos, entry_id) = Compiler::compile_direct_eval(
            &program,
            EvalCaller::default(),
            Some(std::sync::Arc::clone(&src_arc)),
        )
        .map_err(|e| (EvalPhase::Parse, e))?;
        FunctionProto::attach_source_arc(&mut new_protos, &src_arc);
        let eval_origin = std::sync::Arc::new(crate::bytecode::ScriptOrigin::for_eval_caller(
            self.capture_caller_eval_info(),
        ));
        FunctionProto::attach_origin(&mut new_protos, &eval_origin);
        let count = new_protos.len();
        let remap = self.rebase_and_load_protos_with_map(&mut new_protos);
        let entry_pid = remap.map(entry_id);
        let proto_ids = remap.into_proto_ids(count);
        let decls = Self::extract_script_decl_meta(&program, is_strict_eval);
        if self.script_cache_cap() > 0 {
            self.script_cache.insert(
                ScriptCacheKind::IndirectEval,
                false,
                None,
                source,
                entry_pid,
                proto_ids,
                decls.clone(),
            );
            self.sync_script_cache_bytes();
            self.evict_script_cache_over_cap();
        }
        if !decls.is_module && !decls.is_strict_eval {
            self.predeclare_script_decls(&decls, false)
                .map_err(|e| (EvalPhase::Runtime, e))?;
        }
        let res = self.run_script(entry_pid, source.as_bytes().contains(&b'`'));
        self.evict_script_cache_over_cap();
        res.map_err(|e| (EvalPhase::Runtime, e))
    }

    /// Parses, compiles, and evaluates an ECMAScript script source string for `eval`,
    /// using the caller's context when the call is a direct `eval`.
    pub(crate) fn eval_source_with_strict(
        &mut self,
        source: &str,
        direct: Option<DirectEvalCtx>,
    ) -> EcmaResult<JsValue> {
        if direct.is_none() {
            return self.eval_indirect_with_phase(source).map_err(|(_, e)| e);
        }
        let strict = direct.as_ref().is_some_and(|c| c.strict);
        let strict_source;
        let eval_src = if !strict {
            source
        } else {
            let stripped = Self::strip_hashbang(source);
            if stripped.trim().is_empty() {
                return Ok(JsValue::undefined());
            }
            strict_source = format!("\"use strict\";\n{stripped}");
            &strict_source
        };
        self.pending_exception = None;
        self.pending_error_frames = PendingErrorFrames::None;
        let c = direct.as_ref();
        let mut program = Parser::parse_direct_eval_source(
            eval_src,
            strict,
            c.is_some_and(|c| c.allow_super_property),
            c.is_some_and(|c| c.allow_super_call),
            c.is_some_and(|c| c.allow_new_target),
            c.is_some_and(|c| c.in_class_field_init),
            c.and_then(|c| c.env.as_deref())
                .filter(|_| !strict && !crate::builtins::body_has_use_strict(source))
                .map_or(&[], |env| env.conflict_names.as_slice()),
            c.and_then(|c| c.env.as_deref())
                .map_or(&[], |env| env.private_names.as_slice()),
        )?;
        if strict && !program.body.is_empty() {
            program.body.insert(1, Self::void_zero_stmt());
        }
        let is_strict_eval = !program.is_module && Self::is_strict_script_body(&program.body);
        if is_strict_eval {
            Self::isolate_strict_eval_vars(&mut program);
        } else if !program.is_module && Self::eval_needs_lexical_wrapper(&program.body) {
            let mut split = 0usize;
            while split < program.body.len()
                && matches!(
                    &program.body[split],
                    crate::ast::Stmt::Expr(crate::ast::Expr::String(_), _)
                )
            {
                split += 1;
            }
            let block_body = program.body.split_off(split);
            program.body.push(crate::ast::Stmt::Block(block_body));
        }
        let env = direct.as_ref().and_then(|c| c.env.as_deref());
        let caller = EvalCaller {
            env,
            allow_new_target: direct.as_ref().is_some_and(|c| c.allow_new_target),
            in_class_field_init: direct.as_ref().is_some_and(|c| c.in_class_field_init),
        };
        let src_arc: std::sync::Arc<str> = std::sync::Arc::from(eval_src);
        let (mut new_protos, entry_id) =
            Compiler::compile_direct_eval(&program, caller, Some(std::sync::Arc::clone(&src_arc)))?;
        FunctionProto::attach_source_arc(&mut new_protos, &src_arc);
        let eval_origin = std::sync::Arc::new(crate::bytecode::ScriptOrigin::for_eval_caller(
            self.capture_caller_eval_info(),
        ));
        FunctionProto::attach_origin(&mut new_protos, &eval_origin);
        let entry_pid = self.rebase_and_load_protos(&mut new_protos, entry_id);
        if !program.is_module && !is_strict_eval {
            let mut decls = Self::extract_script_decl_meta(&program, false);
            if env.is_some_and(|env| env.var_scope.is_some()) {
                // The evaluated code declares them in the calling function itself.
                decls.fn_names.clear();
                decls.var_names.clear();
                decls.annex_b_fn_names.clear();
            } else if let Some(env) = env.filter(|env| !env.var_names.is_empty()) {
                // These declarations refer to variables of the calling function.
                let local: crate::fxhash::FxHashSet<&str> =
                    env.var_names.iter().map(String::as_str).collect();
                decls.fn_names.retain(|n| !local.contains(n.as_str()));
                decls.var_names.retain(|n| !local.contains(n.as_str()));
                decls
                    .annex_b_fn_names
                    .retain(|n| !local.contains(n.as_str()));
            }
            self.predeclare_script_decls(&decls, false)?;
        }
        if let Some(c) = direct {
            let callee = if c.env.is_some() || c.allow_super_call {
                c.callee
            } else {
                JsValue::undefined()
            };
            let initial_context = c.frame_context.or_else(|| {
                callee
                    .as_handle()
                    .and_then(|h| self.heap.func(h))
                    .and_then(|f| f.context())
            });
            self.run_direct_eval(
                entry_pid,
                &c,
                callee,
                initial_context,
                eval_src.as_bytes().contains(&b'`'),
            )
        } else {
            self.run_script(entry_pid, eval_src.as_bytes().contains(&b'`'))
        }
    }

    /// Evaluates a script source string using the specified [`ScriptCacheKind`] and
    /// [`crate::bytecode::ScriptOrigin`].
    pub(crate) fn eval_source_with_kind_and_origin(
        &mut self,
        source: &str,
        kind: ScriptCacheKind,
        origin: crate::bytecode::ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.eval_source_with_kind_and_phase_inner(source, None, kind, Some(origin))
            .map_err(|(_, e)| e)
    }

    /// Parses, compiles, and evaluates an ECMAScript script source string with caching,
    /// reporting the [`EvalPhase`] if an error occurs.
    pub(crate) fn eval_source_with_kind_and_phase(
        &mut self,
        source: &str,
        kind: ScriptCacheKind,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.eval_source_with_kind_and_phase_inner(source, None, kind, None)
    }

    fn eval_source_with_kind_and_phase_inner(
        &mut self,
        source: &str,
        shared_source: Option<&Arc<str>>,
        kind: ScriptCacheKind,
        origin: Option<crate::bytecode::ScriptOrigin>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        let prev_stack_limit = self.enter_native_stack_guard();
        let res = self.eval_source_with_kind_and_phase_body(source, shared_source, kind, origin);
        self.restore_native_stack_guard(prev_stack_limit);
        res
    }

    fn eval_source_with_kind_and_phase_body(
        &mut self,
        source: &str,
        shared_source: Option<&Arc<str>>,
        kind: ScriptCacheKind,
        origin: Option<crate::bytecode::ScriptOrigin>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.pending_exception = None;
        self.pending_error_frames = PendingErrorFrames::None;
        if let Err(err) = self.check_stop_signal() {
            self.acknowledge_stop();
            return Err((EvalPhase::Runtime, err));
        }
        let cache_origin_key = match kind {
            ScriptCacheKind::Script => origin
                .as_ref()
                .filter(|o| !o.url.is_empty() || o.start_line != 1 || o.start_column != 1)
                .map(|o| (o.url.as_ref(), o.start_line.max(1), o.start_column.max(1))),
            _ => None,
        };
        if let Some((entry_pid, decls, _proto_ids)) =
            self.script_cache
                .get_and_touch(kind, false, cache_origin_key, source)
        {
            self.stats.script_cache_hits = self.stats.script_cache_hits.saturating_add(1);
            if !decls.is_module {
                self.predeclare_script_decls(&decls, true)
                    .map_err(|e| (EvalPhase::Runtime, e))?;
            }
            let res = self
                .run_script(entry_pid, source.as_bytes().contains(&b'`'))
                .map_err(|e| (EvalPhase::Runtime, e));
            if matches!(res, Err((_, EcmaError::Timeout))) {
                self.acknowledge_stop();
            }
            return res;
        }
        self.stats.script_cache_misses = self.stats.script_cache_misses.saturating_add(1);
        let program = Parser::parse_source(source).map_err(|e| (EvalPhase::Parse, e))?;
        let src_arc: std::sync::Arc<str> = shared_source
            .map(std::sync::Arc::clone)
            .unwrap_or_else(|| std::sync::Arc::from(source));
        let (mut new_protos, entry_id) =
            Compiler::compile_with_source(&program, std::sync::Arc::clone(&src_arc))
                .map_err(|e| (EvalPhase::Parse, e))?;
        FunctionProto::attach_source_arc(&mut new_protos, &src_arc);
        let origin_arc = std::sync::Arc::new(origin.unwrap_or_default());
        FunctionProto::attach_origin(&mut new_protos, &origin_arc);
        let count = new_protos.len();
        let remap = self.rebase_and_load_protos_with_map(&mut new_protos);
        let entry_pid = remap.map(entry_id);
        let proto_ids = remap.into_proto_ids(count);
        let decls = Self::extract_script_decl_meta(&program, false);
        if self.script_cache_cap() > 0 {
            let owned_origin_key = match kind {
                ScriptCacheKind::Script
                    if !origin_arc.url.is_empty()
                        || origin_arc.start_line != 1
                        || origin_arc.start_column != 1 =>
                {
                    Some((
                        Arc::clone(&origin_arc.url),
                        origin_arc.start_line.max(1),
                        origin_arc.start_column.max(1),
                    ))
                }
                _ => None,
            };
            if let Some(shared) = shared_source {
                self.script_cache.insert_shared(
                    kind,
                    false,
                    owned_origin_key,
                    Arc::clone(shared),
                    entry_pid,
                    proto_ids,
                    decls.clone(),
                );
            } else {
                self.script_cache.insert(
                    kind,
                    false,
                    owned_origin_key,
                    source,
                    entry_pid,
                    proto_ids,
                    decls.clone(),
                );
            }
            self.sync_script_cache_bytes();
            self.evict_script_cache_over_cap();
        }
        if !decls.is_module {
            self.predeclare_script_decls(&decls, true)
                .map_err(|e| (EvalPhase::Runtime, e))?;
        }
        let res = self
            .run_script(entry_pid, source.as_bytes().contains(&b'`'))
            .map_err(|e| (EvalPhase::Runtime, e));
        self.evict_script_cache_over_cap();
        if matches!(res, Err((_, EcmaError::Timeout))) {
            self.acknowledge_stop();
        }
        res
    }

    /// Parses, compiles, and evaluates an ECMAScript script source string,
    /// reporting the [`EvalPhase`] if an error occurs.
    pub fn eval_source_with_phase(
        &mut self,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.eval_source_with_kind_and_phase(source, ScriptCacheKind::Script)
    }

    /// Parses, compiles, and evaluates a shared ECMAScript script source,
    /// retaining `source`'s `Arc<str>` allocation in the script cache without copying,
    /// and reporting the [`EvalPhase`] if an error occurs.
    pub fn eval_source_shared_with_phase(
        &mut self,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        self.eval_source_with_kind_and_phase_inner(
            &source,
            Some(&source),
            ScriptCacheKind::Script,
            None,
        )
    }

    /// Returns the identifier of the currently active realm.
    #[inline]
    pub fn current_realm(&self) -> RealmId {
        self.current_realm
    }

    /// Returns the realm that called into the running native function.
    ///
    /// A native function always runs in its own realm, which [`Self::current_realm`] returns.
    /// When script of another realm calls it, this returns the realm of that script.
    /// Read the value before the native function calls back into script.
    #[inline]
    pub fn caller_realm(&self) -> RealmId {
        self.caller_realm
    }

    /// Allocates a fresh monotonic global-binding epoch.
    #[inline]
    pub(crate) fn alloc_global_epoch(&mut self) -> u64 {
        self.next_global_epoch = self.next_global_epoch.wrapping_add(1).max(1);
        self.next_global_epoch
    }

    /// Returns `true` if `id` refers to a currently live (non-dropped) realm.
    #[inline]
    pub(crate) fn is_realm_live(&self, id: RealmId) -> bool {
        let Some(slot) = self.realms.get(id.index as usize) else {
            return false;
        };
        if slot.generation != id.generation || slot.dropped {
            return false;
        }
        id == self.current_realm || slot.state.is_some()
    }

    /// Borrows the [`RealmState`] for `id` without switching realms.
    #[inline]
    pub(crate) fn realm_state(&self, id: RealmId) -> Option<&crate::vm::RealmState> {
        if id == self.current_realm {
            return Some(&self.cur_realm);
        }
        let slot = self.realms.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.state.as_deref()
    }
    /// Mutably borrows the [`RealmState`] for `id` without switching realms.
    #[inline]
    pub(crate) fn realm_state_mut(&mut self, id: RealmId) -> Option<&mut crate::vm::RealmState> {
        if id == self.current_realm {
            return Some(&mut self.cur_realm);
        }
        let slot = self.realms.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.state.as_deref_mut()
    }

    /// Returns the realm owning `handle` if it is a live realm's `global_this` object.
    #[inline]
    pub(crate) fn realm_of_global_this(&self, handle: Handle) -> Option<RealmId> {
        if self.cur_realm.global_this.as_handle() == Some(handle) {
            return Some(self.current_realm);
        }
        if self.realms.len() <= 1 || !self.heap.is_maybe_global_this(handle) {
            return None;
        }
        for (idx, slot) in self.realms.iter().enumerate() {
            if let Some(state) = slot.state.as_deref()
                && state.global_this.as_handle() == Some(handle)
            {
                return Some(RealmId {
                    index: idx as u32,
                    generation: slot.generation,
                });
            }
        }
        None
    }

    /// Switches the active realm to `target` and returns the previously active realm.
    #[inline]
    pub(crate) fn switch_realm(&mut self, target: RealmId) -> RealmId {
        if target == self.current_realm {
            return target;
        }
        let old = self.current_realm;
        let new_idx = target.index as usize;
        let Some(slot) = self.realms.get_mut(new_idx) else {
            debug_assert!(false, "switch_realm: out-of-bounds realm index {new_idx}");
            return old;
        };
        if slot.generation != target.generation {
            debug_assert!(false, "switch_realm: stale realm generation for {target:?}");
            return old;
        }
        let Some(new_state) = slot.state.take() else {
            debug_assert!(
                false,
                "switch_realm: realm {target:?} has no inactive state"
            );
            return old;
        };
        let old_state = std::mem::replace(&mut self.cur_realm, new_state);
        self.realms[old.index as usize].state = Some(old_state);
        self.current_realm = target;
        self.caller_realm = target;
        self.bump_global_struct_epoch();
        self.sync_heap_default_protos();
        #[cfg(feature = "jit")]
        {
            self.sync_jit_ctx_realm();
            self.sync_jit_ctx_for_in_cache();
        }
        old
    }

    /// Enters the realm of a script function and returns the previous realm when it changed.
    #[inline]
    pub(crate) fn enter_script_realm(&mut self, callee: RealmId) -> Option<RealmId> {
        if callee != self.current_realm {
            return Some(self.switch_realm(callee));
        }
        // A native function can call back into script of its own realm.
        self.caller_realm = callee;
        None
    }

    /// Enters the realm of a native function and returns the previous realm when it changed.
    #[inline]
    pub(crate) fn enter_native_realm(&mut self, callee: RealmId) -> Option<RealmId> {
        if callee == self.current_realm {
            return None;
        }
        let prev = self.switch_realm(callee);
        self.caller_realm = prev;
        Some(prev)
    }

    /// Synchronizes `Heap::default_protos` (and `JitContext::alloc.array_proto`) with `self.cur_realm`.
    #[inline]
    pub(crate) fn sync_heap_default_protos(&mut self) {
        let idx = |opt: Option<Handle>| opt.map_or(0, Handle::index);
        let mut typed_array_protos = [0u32; 12];
        for (dst, src) in typed_array_protos
            .iter_mut()
            .zip(self.cur_realm.typed_array_protos.iter())
        {
            *dst = idx(*src);
        }
        self.heap.set_default_protos(crate::heap::DefaultProtos {
            array: idx(self.cur_realm.array_proto),
            promise: idx(self.cur_realm.promise_proto),
            map: idx(self.cur_realm.map_proto),
            set: idx(self.cur_realm.set_proto),
            typed_array: idx(self.cur_realm.typed_array_proto),
            typed_array_protos,
            regexp: idx(self.cur_realm.regexp_proto),
            generator: idx(self.cur_realm.generator_proto),
            async_generator: idx(self.cur_realm.async_generator_proto),
            weak_map: idx(self.cur_realm.weak_map_proto),
            weak_set: idx(self.cur_realm.weak_set_proto),
            weak_ref: idx(self.cur_realm.weak_ref_proto),
            finalization_registry: idx(self.cur_realm.finalization_registry_proto),
            data_view: idx(self
                .cur_realm
                .data_view_proto
                .or(self.cur_realm.object_proto)),
            array_buffer: idx(self
                .cur_realm
                .array_buffer_proto
                .or(self.cur_realm.object_proto)),
            shared_array_buffer: idx(self
                .cur_realm
                .shared_array_buffer_proto
                .or(self.cur_realm.object_proto)),
        });
        #[cfg(feature = "jit")]
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.alloc.array_proto = u64::from(idx(self.cur_realm.array_proto));
        }
    }

    /// Returns the owning realm of a callable or Proxy value per ECMA-262 §7.3.24.
    pub(crate) fn get_function_realm(&self, mut val: JsValue) -> EcmaResult<RealmId> {
        loop {
            let Some(h) = val.as_handle() else {
                return Ok(self.current_realm);
            };
            match h.kind() {
                HeapKind::Function => return Ok(self.heap.fn_realm(h)),
                HeapKind::NativeFn => {
                    let Some(id) = self.heap.native_fn(h) else {
                        return Ok(self.current_realm);
                    };
                    if let Some(NativeCallable::Bound { target, .. }) =
                        self.natives.get(id.0 as usize)
                    {
                        val = *target;
                        continue;
                    }
                    return Ok(self.native_realm(id));
                }
                HeapKind::Proxy => {
                    let Some(p) = self.heap.proxy(h) else {
                        return Ok(self.current_realm);
                    };
                    if p.revoked {
                        return Err(EcmaError::TypeError(
                            "Cannot perform 'GetFunctionRealm' on a revoked Proxy".into(),
                        ));
                    }
                    val = p.target;
                }
                _ => return Ok(self.current_realm),
            }
        }
    }

    /// Returns the owning realm recorded for native callable `id`.
    #[inline]
    pub(crate) fn native_realm(&self, id: crate::heap::NativeFnId) -> RealmId {
        self.native_realms
            .get(id.0 as usize)
            .copied()
            .unwrap_or(RealmId::ROOT)
    }

    /// `GetPrototypeFromConstructor` fallback: maps intrinsic prototype `proto` of realm
    /// `from` to the matching one in the realm of `new_target`.
    pub(crate) fn fallback_proto(
        &mut self,
        proto: Handle,
        from: RealmId,
        new_target: JsValue,
    ) -> EcmaResult<Handle> {
        let to = self.get_function_realm(new_target)?;
        if to == from {
            return Ok(proto);
        }
        if let Some(p) = self.intrinsic_proto_in_realm(proto, from, to) {
            return Ok(p);
        }
        // The built-in may belong to a group that realm has not needed yet.
        self.ensure_all_lazy_globals(to)?;
        Ok(self
            .intrinsic_proto_in_realm(proto, from, to)
            .unwrap_or(proto))
    }

    /// Maps intrinsic prototype `proto` of realm `from` to the matching one in realm `to`,
    /// or returns `None` if `to` does not have it (yet).
    fn intrinsic_proto_in_realm(
        &self,
        proto: Handle,
        from: RealmId,
        to: RealmId,
    ) -> Option<Handle> {
        let cur = self.realm_state(from)?;
        let target = self.realm_state(to)?;
        macro_rules! check_proto {
            ($($field:ident),+ $(,)?) => {
                $(
                    if cur.$field == Some(proto) {
                        return target.$field;
                    }
                )+
            };
        }
        check_proto!(
            object_proto,
            function_proto,
            array_proto,
            string_proto,
            number_proto,
            bool_proto,
            promise_proto,
            map_proto,
            set_proto,
            symbol_proto,
            typed_array_proto,
            regexp_proto,
            error_proto,
            generator_proto,
            generator_fn_proto,
            async_fn_proto,
            async_generator_proto,
            async_generator_fn_proto,
            weak_map_proto,
            weak_set_proto,
            weak_ref_proto,
            finalization_registry_proto,
            bigint_proto,
            data_view_proto,
            array_buffer_proto,
            shared_array_buffer_proto,
            iterator_proto,
            date_proto,
        );
        for (i, slot) in cur.typed_array_protos.iter().enumerate() {
            if *slot == Some(proto) {
                return target.typed_array_protos[i];
            }
        }
        for (from, to) in [
            (&cur.error_protos, &target.error_protos),
            (&cur.named_protos, &target.named_protos),
        ] {
            if let Some((name, _)) = from.iter().find(|(_, h)| **h == proto) {
                return to.get(name).copied();
            }
        }
        None
    }

    /// Creates a new isolated realm sharing this VM's heap, shapes, and caches.
    pub fn create_realm(&mut self) -> EcmaResult<RealmId> {
        self.bump_global_struct_epoch();
        let epoch = self.alloc_global_epoch();
        let mut new_state = Box::new(crate::vm::RealmState::new(
            epoch,
            std::sync::Arc::clone(&self.validity_cell_live_count),
        ));
        if !self.shadow_realm_enabled {
            new_state.lazy_builtins |= crate::vm::realm_state::LAZY_SHADOW_REALM;
        }
        let cur_idx = self.current_realm.index as usize;
        let reuse = self.realms.iter().enumerate().find_map(|(idx, slot)| {
            if idx != cur_idx && slot.state.is_none() && slot.is_collectable() {
                Some(idx)
            } else {
                None
            }
        });
        let new_id = if let Some(idx) = reuse {
            let slot = &mut self.realms[idx];
            slot.generation = slot.generation.wrapping_add(1);
            slot.dropped = false;
            slot.script_owned = false;
            slot.data = None;
            slot.state = Some(new_state);
            if let Some(table) = self.global_lex_tables.get_mut(idx) {
                table.cells.clear();
                table.slots.clear();
            }
            RealmId {
                index: idx as u32,
                generation: slot.generation,
            }
        } else {
            let idx = u32::try_from(self.realms.len()).map_err(|_| EcmaError::OutOfMemory)?;
            self.realms.push(crate::vm::RealmSlot {
                generation: 0,
                state: Some(new_state),
                dropped: false,
                script_owned: false,
                data: None,
            });
            RealmId {
                index: idx,
                generation: 0,
            }
        };

        let prev = self.switch_realm(new_id);
        let init_res = (|| -> EcmaResult<()> {
            crate::builtins::install_builtins(self)?;
            if self.cur_realm.global_this.is_undefined() {
                let h = self.heap.alloc_object(self.cur_realm.object_proto)?;
                self.heap.mark_global_object(h);
                let v = JsValue::from_handle(h);
                self.cur_realm.global_this = v;
                self.cur_realm.globals.insert("globalThis".to_owned(), v);
                self.bump_global_epoch();
            }
            Ok(())
        })();
        self.switch_realm(prev);
        if let Err(e) = init_res {
            let slot = &mut self.realms[new_id.index as usize];
            slot.state = None;
            slot.dropped = true;
            slot.data = None;
            return Err(e);
        }
        Ok(new_id)
    }

    /// Creates a realm owned by a script object, which lives until nothing refers to it.
    pub(crate) fn create_script_realm(&mut self) -> EcmaResult<RealmId> {
        let id = self.create_realm()?;
        if let Some(slot) = self.realms.get_mut(id.index as usize) {
            slot.script_owned = true;
        }
        Ok(id)
    }

    /// Returns `true` if `id` was created by [`Self::create_script_realm`].
    #[inline]
    pub(crate) fn is_script_realm(&self, id: RealmId) -> bool {
        self.realms
            .get(id.index as usize)
            .is_some_and(|slot| slot.generation == id.generation && slot.script_owned)
    }

    /// Detaches and schedules reclamation of `id`. Returns `false` if invalid, active, or root.
    pub fn drop_realm(&mut self, id: RealmId) -> bool {
        if id == RealmId::ROOT || id == self.current_realm || !self.is_realm_live(id) {
            return false;
        }
        let Some(slot) = self.realms.get_mut(id.index as usize) else {
            return false;
        };
        let cancelled = slot
            .state
            .as_mut()
            .map(|state| state.pending_modules.cancel_all())
            .unwrap_or_default();
        slot.dropped = true;
        slot.data = None;
        self.cancelled_module_requests.extend(cancelled);
        true
    }

    /// Runs `f` with `id` installed as the current realm, restoring the previous realm on exit.
    pub fn with_realm<R>(
        &mut self,
        id: RealmId,
        f: impl FnOnce(&mut Self) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        if !self.is_realm_live(id) {
            return Err(EcmaError::TypeError("unknown realm".into()));
        }
        self.run_in_realm(id, f)
    }

    /// Runs `f` in realm `id` like [`Self::with_realm`], also after `drop_realm`.
    ///
    /// A dropped realm stays usable while script still refers to one of its functions. Returns an
    /// error when `id` is stale or the garbage collector already reclaimed the realm.
    pub fn with_retained_realm<R>(
        &mut self,
        id: RealmId,
        f: impl FnOnce(&mut Self) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        let retained = id == self.current_realm
            || self
                .realms
                .get(id.index as usize)
                .is_some_and(|slot| slot.generation == id.generation && slot.state.is_some());
        if !retained {
            return Err(EcmaError::TypeError("unknown realm".into()));
        }
        self.run_in_realm(id, f)
    }

    fn run_in_realm<R>(
        &mut self,
        id: RealmId,
        f: impl FnOnce(&mut Self) -> EcmaResult<R>,
    ) -> EcmaResult<R> {
        let caller = self.caller_realm;
        let prev = self.switch_realm(id);
        let res = f(self);
        self.switch_realm(prev);
        self.caller_realm = caller;
        res
    }

    /// Evaluates `source` inside realm `id`.
    pub fn eval_in_realm(&mut self, id: RealmId, source: &str) -> EcmaResult<JsValue> {
        self.with_realm(id, |vm| vm.eval_source(source))
    }

    /// Evaluates a shared `source` inside realm `id` without copying it into the script cache.
    pub fn eval_in_realm_shared(&mut self, id: RealmId, source: Arc<str>) -> EcmaResult<JsValue> {
        self.with_realm(id, |vm| vm.eval_source_shared(source))
    }

    /// Evaluates `source` inside realm `id` with an explicit [`crate::bytecode::ScriptOrigin`].
    pub fn eval_in_realm_with_origin(
        &mut self,
        id: RealmId,
        source: &str,
        origin: crate::bytecode::ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.with_realm(id, |vm| vm.eval_with_origin(source, origin))
    }

    /// Evaluates a shared `source` inside realm `id` with an explicit
    /// [`crate::bytecode::ScriptOrigin`].
    pub fn eval_in_realm_shared_with_origin(
        &mut self,
        id: RealmId,
        source: Arc<str>,
        origin: crate::bytecode::ScriptOrigin,
    ) -> EcmaResult<JsValue> {
        self.with_realm(id, |vm| vm.eval_shared_with_origin(source, origin))
    }

    /// Evaluates `source` inside realm `id`, reporting the [`EvalPhase`] on failure.
    pub fn eval_in_realm_with_phase(
        &mut self,
        id: RealmId,
        source: &str,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        if !self.is_realm_live(id) {
            return Err((
                EvalPhase::Runtime,
                EcmaError::TypeError("unknown realm".into()),
            ));
        }
        let prev = self.switch_realm(id);
        let res = self.eval_source_with_phase(source);
        self.switch_realm(prev);
        res
    }

    /// Evaluates a shared `source` inside realm `id` without copying it into the script cache,
    /// reporting the [`EvalPhase`] on failure.
    pub fn eval_in_realm_shared_with_phase(
        &mut self,
        id: RealmId,
        source: Arc<str>,
    ) -> Result<JsValue, (EvalPhase, EcmaError)> {
        if !self.is_realm_live(id) {
            return Err((
                EvalPhase::Runtime,
                EcmaError::TypeError("unknown realm".into()),
            ));
        }
        let prev = self.switch_realm(id);
        let res = self.eval_source_shared_with_phase(source);
        self.switch_realm(prev);
        res
    }

    /// Stores opaque host data typed as `T` on realm `id`. Returns `false` if unavailable.
    pub fn set_realm_data<T: std::any::Any + 'static>(&mut self, id: RealmId, data: T) -> bool {
        let is_cur = id == self.current_realm;
        let Some(slot) = self.realms.get_mut(id.index as usize) else {
            return false;
        };
        if slot.generation != id.generation || slot.dropped || (!is_cur && slot.state.is_none()) {
            return false;
        }
        slot.data = Some(Box::new(data));
        true
    }

    /// Returns a shared reference to the host data stored on realm `id`, if present and typed `T`.
    pub fn realm_data<T: std::any::Any + 'static>(&self, id: RealmId) -> Option<&T> {
        let is_cur = id == self.current_realm;
        let slot = self.realms.get(id.index as usize)?;
        if slot.generation != id.generation || slot.dropped || (!is_cur && slot.state.is_none()) {
            return None;
        }
        slot.data.as_deref().and_then(|d| d.downcast_ref::<T>())
    }

    /// Returns a mutable reference to the host data stored on realm `id`, if present and typed `T`.
    pub fn realm_data_mut<T: std::any::Any + 'static>(&mut self, id: RealmId) -> Option<&mut T> {
        let is_cur = id == self.current_realm;
        let slot = self.realms.get_mut(id.index as usize)?;
        if slot.generation != id.generation || slot.dropped || (!is_cur && slot.state.is_none()) {
            return None;
        }
        slot.data.as_deref_mut().and_then(|d| d.downcast_mut::<T>())
    }

    /// Returns the global object of realm `id`, or `None` if `id` is not live.
    #[inline]
    pub fn realm_global(&self, id: RealmId) -> Option<JsValue> {
        if !self.is_realm_live(id) {
            return None;
        }
        let state = self.realm_state(id)?;
        if state.global_this.is_undefined() {
            None
        } else {
            Some(state.global_this)
        }
    }

    /// Returns the persistent global proxy object for realm `id`.
    pub fn global_proxy(&mut self, id: RealmId) -> EcmaResult<JsValue> {
        if !self.is_realm_live(id) {
            return Err(EcmaError::TypeError("unknown or dropped realm".into()));
        }
        if let Some(h) = self.realm_state(id).and_then(|s| s.global_proxy) {
            return Ok(JsValue::from_handle(h));
        }
        let (target, object_proto) = match self.realm_state(id) {
            Some(s) if !s.global_this.is_undefined() => (s.global_this, s.object_proto),
            _ => {
                return Err(EcmaError::TypeError("unknown or dropped realm".into()));
            }
        };
        let handler_h = self.heap.alloc_object(object_proto)?;
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(handler_h));
        let proxy_res = self.heap.alloc(HeapObject::Proxy(crate::heap::JsProxy {
            target,
            handler: JsValue::from_handle(handler_h),
            revoked: false,
            callable: false,
            private_bag: None,
        }));
        self.restore_roots(root_mark);
        let proxy_h = proxy_res?;
        if let Some(state) = self.realm_state_mut(id) {
            state.global_proxy = Some(proxy_h);
        }
        Ok(JsValue::from_handle(proxy_h))
    }

    /// Re-targets `proxy` to delegate to `new_realm` while keeping its identity stable.
    pub fn navigate_global_proxy(&mut self, proxy: JsValue, new_realm: RealmId) -> EcmaResult<()> {
        if !self.is_realm_live(new_realm) {
            return Err(EcmaError::TypeError("unknown or dropped realm".into()));
        }
        let Some(new_global) = self.realm_global(new_realm) else {
            return Err(EcmaError::TypeError("unknown or dropped realm".into()));
        };
        let Some(ph) = proxy.as_handle().filter(|h| h.kind() == HeapKind::Proxy) else {
            return Err(EcmaError::TypeError("expected global proxy".into()));
        };
        self.heap.set_proxy_target(ph, new_global);
        if let Some(state) = self.realm_state_mut(new_realm) {
            state.global_proxy = Some(ph);
        }
        Ok(())
    }

    /// Returns `true` if the script body starts with a `"use strict"` directive.
    fn is_strict_script_body(stmts: &[crate::ast::Stmt]) -> bool {
        use crate::ast::{Expr, Stmt};
        for stmt in stmts {
            match stmt {
                Stmt::Expr(Expr::String(s), _) => {
                    if s == "use strict" {
                        return true;
                    }
                }
                _ => break,
            }
        }
        false
    }

    /// Collects bound names from a destructuring/identifier pattern.
    fn collect_pattern_names(pattern: &crate::ast::Pattern, out: &mut Vec<String>) {
        use crate::ast::{ObjectPatProp, Pattern};
        match pattern {
            Pattern::Ident(name) => out.push(name.clone()),
            Pattern::Array(elems) => {
                for elem in elems {
                    if let Some(pat) = &elem.pattern {
                        Self::collect_pattern_names(pat, out);
                    }
                }
            }
            Pattern::Object(props) => {
                for prop in props {
                    match prop {
                        ObjectPatProp::Key { pattern, .. } => {
                            Self::collect_pattern_names(pattern, out);
                        }
                        ObjectPatProp::Rest(name) => out.push(name.clone()),
                    }
                }
            }
        }
    }

    /// Collects top-level lexical declaration names (`let`, `const`, `class`).
    fn collect_script_lex_names(stmts: &[crate::ast::Stmt], out: &mut Vec<String>) {
        use crate::ast::{Stmt, VarKind};
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl {
                    kind: VarKind::Let | VarKind::Const,
                    pattern,
                    ..
                } => Self::collect_pattern_names(pattern, out),
                Stmt::Class(cls) => {
                    if let Some(name) = &cls.name {
                        out.push(name.clone());
                    }
                }
                Stmt::VarDeclList(decls) => Self::collect_script_lex_names(decls, out),
                _ => {}
            }
        }
    }

    /// Collects hoisted `var` names and (when `annex_b_fns` is `Some`) Annex B
    /// block-level hoisted function declaration names.
    fn collect_script_var_names_stmts(
        stmts: &[crate::ast::Stmt],
        var_out: &mut Vec<String>,
        mut annex_b_fns: Option<&mut Vec<String>>,
        is_top_level: bool,
    ) {
        for stmt in stmts {
            Self::collect_script_var_names_stmt(
                stmt,
                var_out,
                annex_b_fns.as_deref_mut(),
                is_top_level,
            );
        }
    }

    fn collect_script_var_names_stmt(
        stmt: &crate::ast::Stmt,
        var_out: &mut Vec<String>,
        mut annex_b_fns: Option<&mut Vec<String>>,
        is_top_level: bool,
    ) {
        use crate::ast::{ForInit, Stmt, VarKind};
        match stmt {
            Stmt::Function(func) if !is_top_level => {
                if let Some(out) = annex_b_fns
                    && let Some(name) = &func.name
                {
                    out.push(name.clone());
                }
            }
            Stmt::VarDecl {
                kind: VarKind::Var,
                pattern,
                ..
            } => Self::collect_pattern_names(pattern, var_out),
            Stmt::VarDeclList(decls) => {
                Self::collect_script_var_names_stmts(decls, var_out, annex_b_fns, is_top_level);
            }
            Stmt::Block(decls) => {
                Self::collect_script_var_names_stmts(decls, var_out, annex_b_fns, false);
            }
            Stmt::If {
                then_branch,
                else_branch,
                ..
            } => {
                Self::collect_script_var_names_stmt(
                    then_branch,
                    var_out,
                    annex_b_fns.as_deref_mut(),
                    false,
                );
                if let Some(els) = else_branch {
                    Self::collect_script_var_names_stmt(els, var_out, annex_b_fns, false);
                }
            }
            Stmt::While { body, .. }
            | Stmt::DoWhile { body, .. }
            | Stmt::Labeled { body, .. }
            | Stmt::With { body, .. } => {
                Self::collect_script_var_names_stmt(body, var_out, annex_b_fns, false);
            }
            Stmt::For(f) => {
                if let Some(ForInit::Vars(VarKind::Var, decls)) = &f.init {
                    for (pattern, _) in decls {
                        Self::collect_pattern_names(pattern, var_out);
                    }
                }
                Self::collect_script_var_names_stmt(&f.body, var_out, annex_b_fns, false);
            }
            Stmt::ForIn(fi) => {
                if fi.kind == Some(VarKind::Var) {
                    Self::collect_pattern_names(&fi.pattern, var_out);
                }
                Self::collect_script_var_names_stmt(&fi.body, var_out, annex_b_fns, false);
            }
            Stmt::ForOf(fo) => {
                if fo.kind == Some(VarKind::Var) {
                    Self::collect_pattern_names(&fo.pattern, var_out);
                }
                Self::collect_script_var_names_stmt(&fo.body, var_out, annex_b_fns, false);
            }
            Stmt::Switch(sw) => {
                for case in &sw.cases {
                    Self::collect_script_var_names_stmts(
                        &case.body,
                        var_out,
                        annex_b_fns.as_deref_mut(),
                        false,
                    );
                }
            }
            Stmt::Try(try_stmt) => {
                Self::collect_script_var_names_stmts(
                    &try_stmt.block,
                    var_out,
                    annex_b_fns.as_deref_mut(),
                    false,
                );
                if let Some(catch_body) = &try_stmt.catch_body {
                    Self::collect_script_var_names_stmts(
                        catch_body,
                        var_out,
                        annex_b_fns.as_deref_mut(),
                        false,
                    );
                }
                if let Some(finally_body) = &try_stmt.finally_body {
                    Self::collect_script_var_names_stmts(finally_body, var_out, annex_b_fns, false);
                }
            }
            _ => {}
        }
    }

    /// Validates `CanDeclareGlobalFunction(name)` without mutating global state.
    fn check_can_declare_global_fn(&mut self, name: &str) -> EcmaResult<()> {
        if matches!(name, "NaN" | "Infinity" | "undefined")
            && self.cur_realm.globals.contains_key(name)
            && self
                .cur_realm
                .global_this
                .as_handle()
                .is_none_or(|gt| self.heap.get_own_property(gt, name, &self.shapes).is_none())
        {
            return Err(EcmaError::TypeError(format!(
                "Cannot redefine non-configurable property '{name}'"
            )));
        }
        if let Some(gt) = self.cur_realm.global_this.as_handle() {
            if let Some((_, desc)) = self.heap.get_property_descriptor(gt, name, &self.shapes) {
                if !desc.attrs.configurable
                    && (matches!(desc.kind, crate::property::PropertyKind::Accessor { .. })
                        || !desc.attrs.writable
                        || !desc.attrs.enumerable)
                {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot redefine non-configurable property '{name}'"
                    )));
                }
            } else if !self.cur_realm.globals.contains_key(name)
                && !crate::builtins::is_extensible_value(self, self.cur_realm.global_this)?
            {
                return Err(EcmaError::TypeError(format!(
                    "Cannot declare global function '{name}' on non-extensible global object"
                )));
            }
        }
        Ok(())
    }

    /// Validates `CanDeclareGlobalVar(name)` without mutating global state.
    fn check_can_declare_global_var(&mut self, name: &str) -> EcmaResult<()> {
        if let Some(gt) = self.cur_realm.global_this.as_handle()
            && self.heap.get_own_property(gt, name, &self.shapes).is_none()
            && !self.cur_realm.globals.contains_key(name)
            && !crate::builtins::is_extensible_value(self, self.cur_realm.global_this)?
        {
            return Err(EcmaError::TypeError(format!(
                "Cannot declare global variable '{name}' on non-extensible global object"
            )));
        }
        Ok(())
    }

    /// Extracts top-level declaration metadata from a parsed program for caching.
    fn extract_script_decl_meta(
        program: &crate::ast::Program,
        is_strict_eval: bool,
    ) -> ScriptDeclMeta {
        let mut lex_names = Vec::new();
        Self::collect_script_lex_names(&program.body, &mut lex_names);

        let mut fn_names = Vec::new();
        for stmt in &program.body {
            if let crate::ast::Stmt::Function(func) = stmt
                && let Some(name) = &func.name
            {
                fn_names.push(name.clone());
            }
        }

        let is_strict = Self::is_strict_script_body(&program.body);
        let mut var_names = Vec::new();
        let mut annex_b_fn_names = Vec::new();
        Self::collect_script_var_names_stmts(
            &program.body,
            &mut var_names,
            if is_strict {
                None
            } else {
                Some(&mut annex_b_fn_names)
            },
            true,
        );

        let mut const_names = Vec::new();
        Self::collect_script_const_names_stmts(&program.body, &mut const_names);

        ScriptDeclMeta {
            is_module: program.is_module,
            is_strict,
            is_strict_eval,
            lex_names,
            fn_names,
            var_names,
            annex_b_fn_names,
            const_names,
        }
    }

    /// Replays `GlobalDeclarationInstantiation` from cached [`ScriptDeclMeta`]
    /// without re-parsing or re-compiling.
    fn predeclare_script_decls(
        &mut self,
        meta: &ScriptDeclMeta,
        is_script: bool,
    ) -> EcmaResult<()> {
        // Step 1: Check lexical name collisions against existing var/lex declarations
        // and non-configurable own properties on `globalThis`.
        for name in &meta.lex_names {
            if self.cur_realm.global_var_decls.contains(name)
                || self.cur_realm.global_lex_decls.contains(name)
            {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
            let has_restricted_global = if let Some(gt) = self.cur_realm.global_this.as_handle() {
                match self.heap.get_property_descriptor(gt, name, &self.shapes) {
                    Some((_, desc)) => !desc.attrs.configurable,
                    None => {
                        matches!(name.as_str(), "NaN" | "Infinity" | "undefined")
                            && self.cur_realm.globals.contains_key(name)
                    }
                }
            } else {
                matches!(name.as_str(), "NaN" | "Infinity" | "undefined")
                    && self.cur_realm.globals.contains_key(name)
            };
            if has_restricted_global {
                return Err(EcmaError::SyntaxError(format!(
                    "Identifier '{name}' has already been declared"
                )));
            }
        }

        // Step 2: Check var/function name collisions against existing lexical declarations.
        if is_script || !meta.is_strict {
            for name in meta.fn_names.iter().chain(&meta.var_names) {
                if self.cur_realm.global_lex_decls.contains(name) {
                    return Err(EcmaError::SyntaxError(format!(
                        "Identifier '{name}' has already been declared"
                    )));
                }
            }
        }

        // Step 3: Validate `CanDeclareGlobalFunction` and `CanDeclareGlobalVar` before mutating.
        for name in &meta.fn_names {
            self.check_can_declare_global_fn(name)?;
        }
        for name in &meta.var_names {
            if !meta.fn_names.contains(name) {
                self.check_can_declare_global_var(name)?;
            }
        }

        // Step 4: Commit validated declarations.
        let mut changed = false;
        let global_var_desc = crate::property::PropertyDescriptor::data(
            crate::property::PropertyAttributes::new(true, true, !is_script),
        );
        for name in &meta.fn_names {
            self.ensure_lazy_global(name)?;
            let existed_in_globals = self.cur_realm.globals.contains_key(name);
            let existing_global_val = self.cur_realm.globals.get(name).copied();
            self.predeclare_script_var_name(name, &mut changed);
            if let Some(gt) = self.cur_realm.global_this.as_handle() {
                match self.heap.get_property_descriptor(gt, name, &self.shapes) {
                    Some((val, desc)) if desc.attrs.configurable => {
                        let _ = self.heap.define_property(
                            gt,
                            name,
                            val,
                            global_var_desc,
                            &mut self.shapes,
                        );
                    }
                    None if !existed_in_globals => {
                        let _ = self.heap.define_property(
                            gt,
                            name,
                            JsValue::undefined(),
                            global_var_desc,
                            &mut self.shapes,
                        );
                    }
                    None if !matches!(name.as_str(), "NaN" | "Infinity" | "undefined") => {
                        let _ = self.heap.define_property(
                            gt,
                            name,
                            existing_global_val.unwrap_or_else(JsValue::undefined),
                            global_var_desc,
                            &mut self.shapes,
                        );
                    }
                    _ => {}
                }
            }
            if is_script {
                self.cur_realm.global_var_decls.insert(name.to_string());
            }
        }
        for name in &meta.var_names {
            if meta.fn_names.contains(name) {
                continue;
            }
            let existed_in_globals = self.cur_realm.globals.contains_key(name);
            self.predeclare_script_var_name(name, &mut changed);
            if !existed_in_globals
                && let Some(gt) = self.cur_realm.global_this.as_handle()
                && self.heap.get_own_property(gt, name, &self.shapes).is_none()
            {
                let _ = self.heap.define_property(
                    gt,
                    name,
                    JsValue::undefined(),
                    global_var_desc,
                    &mut self.shapes,
                );
            }
            if is_script {
                self.cur_realm.global_var_decls.insert(name.to_string());
            }
        }
        if is_script {
            for name in &meta.annex_b_fn_names {
                if !meta.lex_names.contains(name) {
                    self.cur_realm.global_var_decls.insert(name.to_string());
                }
            }
            for name in &meta.lex_names {
                if self.cur_realm.globals.remove(name).is_some() {
                    changed = true;
                }
                self.cur_realm.global_lex_decls.insert(name.clone());
                let is_const = meta.const_names.contains(name);
                self.alloc_global_lex_slot(name, is_const);
            }
        }
        for name in &meta.const_names {
            self.cur_realm.globals.remove(name);
            self.cur_realm.global_consts.insert(name.clone());
        }
        if changed {
            self.bump_global_epoch();
        }
        Ok(())
    }

    fn collect_script_const_names_stmts(stmts: &[crate::ast::Stmt], out: &mut Vec<String>) {
        use crate::ast::{Stmt, VarKind};
        for stmt in stmts {
            match stmt {
                Stmt::VarDecl {
                    kind: VarKind::Const,
                    pattern,
                    ..
                } => Self::collect_pattern_names(pattern, out),
                Stmt::VarDeclList(decls) => Self::collect_script_const_names_stmts(decls, out),
                _ => {}
            }
        }
    }

    fn predeclare_script_var_name(&mut self, name: &str, added: &mut bool) {
        if !self.cur_realm.globals.contains_key(name)
            && (self.cur_realm.global_this.is_undefined()
                || !self.has_property_str(self.cur_realm.global_this, name))
        {
            self.cur_realm
                .globals
                .insert(name.to_owned(), JsValue::undefined());
            *added = true;
        }
    }

    /// Takes and clears the pending thrown exception value, if any.
    pub fn take_pending_exception(&mut self) -> Option<JsValue> {
        self.pending_exception.take()
    }

    /// Detaches an `ArrayBuffer`, clearing its backing store and marking it dirty.
    pub fn detach_array_buffer(&mut self, value: JsValue) -> EcmaResult<()> {
        if let Some(handle) = value.as_handle()
            && let Some(buf) = self.heap.array_buffer_mut(handle)
        {
            buf.detached = true;
            buf.data.clear();
            buf.dirty = true;
            self.heap.sync_typed_arrays_for_buffer(handle);
            return Ok(());
        }
        Err(EcmaError::TypeError("Expected ArrayBuffer".into()))
    }

    /// Records the most recent successful `RegExp` match for lazy static getters.
    pub(crate) fn record_regexp_match(
        &mut self,
        input: Handle,
        start: usize,
        end: usize,
        groups: [Option<(usize, usize)>; 10],
        last_paren: Option<(usize, usize)>,
    ) {
        self.cur_realm.last_regexp_match = Some(LastRegExpMatch {
            input,
            start,
            end,
            groups,
            last_paren,
            pending_regex: None,
            utf16_offsets: false,
        });
    }

    /// Records the most recent successful `RegExp` match with UTF-16 code-unit offsets.
    pub(crate) fn record_regexp_match_utf16(
        &mut self,
        input: Handle,
        start: usize,
        end: usize,
        groups: [Option<(usize, usize)>; 10],
        last_paren: Option<(usize, usize)>,
    ) {
        self.cur_realm.last_regexp_match = Some(LastRegExpMatch {
            input,
            start,
            end,
            groups,
            last_paren,
            pending_regex: None,
            utf16_offsets: true,
        });
    }

    /// Records a match lazily from `RegExp.prototype.test` without running capture extraction.
    pub(crate) fn record_regexp_match_lazy(
        &mut self,
        input: Handle,
        regex: std::sync::Arc<regexr::Regex>,
        start_byte: usize,
    ) {
        self.cur_realm.last_regexp_match = Some(LastRegExpMatch {
            input,
            start: 0,
            end: 0,
            groups: [None; 10],
            last_paren: None,
            pending_regex: Some((regex, start_byte)),
            utf16_offsets: false,
        });
    }

    #[inline]
    fn last_regexp_hit_slot_bytes(regex_ptr: usize, bytes: &[u8], start_byte: usize) -> usize {
        let mut h = (regex_ptr as u64) ^ (start_byte as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        h ^= (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        ((h ^ (h >> 32)) as usize) & (LAST_REGEXP_HIT_CACHE_LEN - 1)
    }

    #[inline]
    fn last_regexp_hit_slot_handle(regex_ptr: usize, input: Handle, start_byte: usize) -> usize {
        let h = regex_ptr.rotate_left(17)
            ^ (input.index() as usize).wrapping_mul(0x9e37_79b9)
            ^ start_byte.wrapping_mul(0x517c_c1b7);
        (h ^ (h >> 16)) & (LAST_REGEXP_HIT_CACHE_LEN - 1)
    }

    /// Looks up the 16-slot direct-mapped zero-alloc regex hit cache entry for
    /// `(regex_ptr, input, start_byte)`, matching by content bytes for short flat strings.
    #[inline]
    pub(crate) fn lookup_last_regexp_hit_entry(
        &self,
        regex_ptr: usize,
        input: Handle,
        start_byte: usize,
    ) -> Option<&LastRegexpHit> {
        if let Some(s) = self.heap.string_as_flat_str(input) {
            let bytes = s.as_bytes();
            if bytes.len() <= 32 {
                let slot = Self::last_regexp_hit_slot_bytes(regex_ptr, bytes, start_byte);
                if let Some(hit) = self.last_regexp_hit[slot].as_ref()
                    && hit.regex_ptr == regex_ptr
                    && hit.start_byte == start_byte
                    && (hit.input == input
                        || (hit.key_len as usize == bytes.len()
                            && &hit.key_bytes[..bytes.len()] == bytes))
                {
                    return Some(hit);
                }
                return None;
            }
        }
        let slot = Self::last_regexp_hit_slot_handle(regex_ptr, input, start_byte);
        let hit = self.last_regexp_hit[slot].as_ref()?;
        if hit.regex_ptr == regex_ptr && hit.input == input && hit.start_byte == start_byte {
            Some(hit)
        } else {
            None
        }
    }

    /// Looks up the 16-slot direct-mapped zero-alloc regex hit cache for `(regex, input, start_byte)`.
    #[inline]
    pub(crate) fn lookup_last_regexp_hit(
        &self,
        regex: &regexr::Regex,
        input: Handle,
        start_byte: usize,
    ) -> Option<(bool, Option<&[OptCaptureSpan]>)> {
        let hit = self.lookup_last_regexp_hit_entry(
            std::ptr::from_ref(regex) as usize,
            input,
            start_byte,
        )?;
        let spans = if hit.has_spans {
            Some(&hit.spans[..hit.spans_len as usize])
        } else {
            None
        };
        Some((hit.matched, spans))
    }

    /// Stores a regex result in the 16-slot direct-mapped zero-alloc cache when `spans` fits in 8 slots.
    /// Never downgrades an existing `Some(spans)` entry to `None` for the same key.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn store_last_regexp_hit_raw(
        &mut self,
        regex_ptr: usize,
        input: Handle,
        start_byte: usize,
        matched: bool,
        has_spans: bool,
        spans_len: u8,
        spans: [OptCaptureSpan; 8],
    ) {
        let mut key_bytes = [0u8; 32];
        let (slot, key_len) = match self.heap.string_as_flat_str(input) {
            Some(s) if s.len() <= 32 => {
                let bytes = s.as_bytes();
                key_bytes[..bytes.len()].copy_from_slice(bytes);
                (
                    Self::last_regexp_hit_slot_bytes(regex_ptr, bytes, start_byte),
                    bytes.len() as u8,
                )
            }
            _ => (
                Self::last_regexp_hit_slot_handle(regex_ptr, input, start_byte),
                u8::MAX,
            ),
        };
        if !has_spans
            && self.last_regexp_hit[slot].as_ref().is_some_and(|prev| {
                prev.regex_ptr == regex_ptr
                    && prev.start_byte == start_byte
                    && prev.has_spans
                    && (prev.input == input
                        || (key_len != u8::MAX
                            && prev.key_len == key_len
                            && prev.key_bytes[..key_len as usize] == key_bytes[..key_len as usize]))
            })
        {
            return;
        }
        self.last_regexp_hit[slot] = Some(LastRegexpHit {
            regex_ptr,
            input,
            start_byte,
            key_len,
            key_bytes,
            matched,
            has_spans,
            spans_len,
            spans,
        });
    }

    /// Stores a regex result in the 1-slot zero-alloc cache when `spans` fits in 8 slots.
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn store_last_regexp_hit(
        &mut self,
        regex: &regexr::Regex,
        input: Handle,
        start_byte: usize,
        matched: bool,
        spans: Option<&[OptCaptureSpan]>,
    ) {
        let mut buf = [None; 8];
        let (has_spans, spans_len) = match spans {
            Some(s) if s.len() <= buf.len() => {
                buf[..s.len()].copy_from_slice(s);
                (true, s.len() as u8)
            }
            Some(_) => return,
            None => (false, 0),
        };
        self.store_last_regexp_hit_raw(
            std::ptr::from_ref(regex) as usize,
            input,
            start_byte,
            matched,
            has_spans,
            spans_len,
            buf,
        );
    }

    /// Inserts or updates a slot in the lazy 256-slot content-keyed `RegExpResultsCache`.
    /// Never downgrades an existing `Some(spans)` entry to `None` for the same key.
    #[inline]
    pub(crate) fn store_regexp_results_cache(
        &mut self,
        regex: &std::sync::Arc<regexr::Regex>,
        subject: Handle,
        start_byte: usize,
        matched: bool,
        spans: Option<&[OptCaptureSpan]>,
    ) {
        let Some(input) = self
            .heap
            .string_as_flat_str(subject)
            .filter(|s| s.len() <= 128)
        else {
            return;
        };
        if self.regexp_results_cache.is_empty() {
            self.regexp_results_cache.resize_with(256, || None);
        }
        let slot = regexp_cache_slot(regex, input, start_byte);
        if let Some(existing) = self.regexp_results_cache.get(slot).and_then(|o| o.as_ref())
            && std::sync::Arc::ptr_eq(&existing.regex, regex)
            && existing.start_byte == start_byte
            && existing.key_eq(input)
            && spans.is_none()
            && existing.has_spans
        {
            return;
        }
        let (key_len, key_bytes, key_overflow) = if input.len() <= 32 {
            let mut buf = [0u8; 32];
            buf[..input.len()].copy_from_slice(input.as_bytes());
            (input.len() as u8, buf, None)
        } else {
            (0u8, [0u8; 32], Some(input.into()))
        };
        let (has_spans, spans_len, spans_inline, spans_overflow) = match spans {
            None => (false, 0u8, [None; 8], None),
            Some(v) if v.len() <= 8 => {
                let mut arr = [None; 8];
                arr[..v.len()].copy_from_slice(v);
                (true, v.len() as u8, arr, None)
            }
            Some(v) => (true, 0u8, [None; 8], Some(v.into())),
        };
        if let Some(cell) = self.regexp_results_cache.get_mut(slot) {
            if let Some(entry) = cell.as_mut() {
                if !std::sync::Arc::ptr_eq(&entry.regex, regex) {
                    entry.regex = std::sync::Arc::clone(regex);
                }
                entry.start_byte = start_byte;
                entry.key_len = key_len;
                entry.key_bytes = key_bytes;
                entry.key_overflow = key_overflow;
                entry.matched = matched;
                entry.has_spans = has_spans;
                entry.spans_len = spans_len;
                entry.spans_inline = spans_inline;
                entry.spans_overflow = spans_overflow;
            } else {
                *cell = Some(RegExpResultCacheEntry {
                    regex: std::sync::Arc::clone(regex),
                    start_byte,
                    key_len,
                    key_bytes,
                    key_overflow,
                    matched,
                    has_spans,
                    spans_len,
                    spans_inline,
                    spans_overflow,
                });
            }
        }
    }

    /// Returns the cached hidden class for `{ index, input, groups }` bags on `RegExp.exec` results.
    pub(crate) fn regexp_match_bag_shape(&mut self) -> EcmaResult<ShapeId> {
        if let Some(shape) = self.regexp_match_bag_shape {
            return Ok(shape);
        }
        let (s1, _, _) = self.shapes.try_transition(ShapeId::ROOT, "index")?;
        let (s2, _, _) = self.shapes.try_transition(s1, "input")?;
        let (s3, _, _) = self.shapes.try_transition(s2, "groups")?;
        self.regexp_match_bag_shape = Some(s3);
        Ok(s3)
    }

    /// Returns the cached hidden class for `{ value, done }` iterator result objects.
    pub(crate) fn iter_result_shape(&mut self) -> EcmaResult<ShapeId> {
        if let Some(shape) = self.iter_result_shape {
            return Ok(shape);
        }
        let (s1, _, _) = self.shapes.try_transition(ShapeId::ROOT, "value")?;
        let (s2, _, _) = self.shapes.try_transition(s1, "done")?;
        self.iter_result_shape = Some(s2);
        Ok(s2)
    }

    /// Attaches a static property onto a native function or constructor by `NativeFnId`.
    pub(crate) fn set_native_prop(
        &mut self,
        native_id: u32,
        key: &str,
        value: JsValue,
    ) -> EcmaResult<()> {
        let bag = match self.native_props.get(&native_id).copied() {
            Some(h) => h,
            None => {
                let h = self.heap.alloc_object(self.cur_realm.object_proto)?;
                self.native_props.insert(native_id, h);
                self.mark_native_prop_dirty(native_id);
                h
            }
        };
        self.heap.define_property(
            bag,
            key,
            value,
            PropertyDescriptor::data(PropertyAttributes::new(true, false, true)),
            &mut self.shapes,
        )?;
        Ok(())
    }

    /// Inserts `callable` into a free slot of [`Vm::natives`] (reusing tombstoned slots)
    /// and returns its [`crate::heap::NativeFnId`].
    pub(crate) fn alloc_native_id(&mut self, callable: NativeCallable) -> crate::heap::NativeFnId {
        while let Some(id) = self.free_natives.pop() {
            if let Some(slot) = self.natives.get_mut(id as usize)
                && matches!(slot, NativeCallable::Dead)
            {
                *slot = callable;
                if let Some(r) = self.native_realms.get_mut(id as usize) {
                    *r = self.current_realm;
                }
                self.mark_native_dirty(id);
                return crate::heap::NativeFnId(id);
            }
        }
        let id = self.natives.len() as u32;
        self.natives.push(callable);
        self.native_realms.push(self.current_realm);
        self.mark_native_dirty(id);
        crate::heap::NativeFnId(id)
    }

    /// Inserts `callable` into a free slot of [`Vm::natives`] (reusing tombstoned slots)
    /// and returns its [`crate::heap::NativeFnId`].
    pub(crate) fn alloc_native(
        &mut self,
        callable: NativeCallable,
    ) -> EcmaResult<crate::heap::NativeFnId> {
        while let Some(id) = self.free_natives.pop() {
            if let Some(slot) = self.natives.get_mut(id as usize)
                && matches!(slot, NativeCallable::Dead)
            {
                *slot = callable;
                if let Some(r) = self.native_realms.get_mut(id as usize) {
                    *r = self.current_realm;
                }
                self.mark_native_dirty(id);
                return Ok(crate::heap::NativeFnId(id));
            }
        }
        let id = u32::try_from(self.natives.len()).map_err(|_| EcmaError::OutOfMemory)?;
        self.natives.push(callable);
        self.native_realms.push(self.current_realm);
        self.mark_native_dirty(id);
        Ok(crate::heap::NativeFnId(id))
    }

    /// Registers a builtin native function and returns its callable [`JsValue`].
    pub(crate) fn alloc_builtin(&mut self, f: BuiltinFn) -> EcmaResult<JsValue> {
        let id = self.alloc_native(NativeCallable::Builtin(f, None))?;
        let handle = self.heap.alloc(HeapObject::NativeFn(id))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Tags an already-allocated builtin callable with a [`crate::ic::BuiltinId`].
    pub(crate) fn tag_builtin(&mut self, fn_val: JsValue, tag: crate::ic::BuiltinId) {
        if let Some(handle) = fn_val.as_handle()
            && let Some(id) = self.heap.native_fn(handle)
            && let Some(NativeCallable::Builtin(_, slot)) = self.natives.get_mut(id.0 as usize)
        {
            *slot = Some(tag);
            let bits = fn_val.to_bits();
            self.cur_realm.builtin_fn_bits[tag.index()] = bits;
            #[cfg(feature = "jit")]
            if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                ctx.builtin_fn_bits[tag.index()] = bits;
            }
        }
    }

    /// Caches the built-in `Function.prototype.call` and `Function.prototype.apply`
    /// handles so JIT call guards can identify them with a single compare.
    #[cfg(feature = "jit")]
    pub(crate) fn sync_fn_call_apply_bits(&mut self) {
        let Some(fp) = self.cur_realm.function_proto else {
            return;
        };
        let lookup_builtin = |this: &Self, name: &str, target: BuiltinFn| -> u64 {
            let key = this.shapes.atoms.lookup_key(name);
            match this.own_property_of_handle(fp, name, key) {
                super::ops::OwnPropLookup::Data { value, .. } => {
                    if let Some(h) = value.as_handle()
                        && let Some(id) = this.heap.native_fn(h)
                        && matches!(
                            this.natives.get(id.0 as usize),
                            Some(NativeCallable::Builtin(f, _))
                                if std::ptr::fn_addr_eq(*f, target)
                        )
                    {
                        return value.to_bits();
                    }
                    0
                }
                _ => 0,
            }
        };
        let call_bits = lookup_builtin(self, "call", crate::builtins::fn_call as BuiltinFn);
        let apply_bits = lookup_builtin(self, "apply", crate::builtins::fn_apply as BuiltinFn);
        self.cur_realm.fn_call_bits = call_bits;
        self.cur_realm.fn_apply_bits = apply_bits;
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.fn_call_bits = call_bits;
            ctx.fn_apply_bits = apply_bits;
        }
        self.sync_obj_has_own_prop_bits();
    }

    /// Returns `true` when `Function.prototype.call` and `Array.prototype.slice` are
    /// both untouched builtins so `[].slice.call(arguments[, start[, end]])` can allocate
    /// a dense array directly from the caller's unescaped argument slice.
    #[cfg(feature = "jit")]
    pub(crate) fn is_array_slice_call_intact(&self) -> bool {
        if self.cur_realm.fn_call_bits == 0 {
            return false;
        }
        let Some(ap) = self.cur_realm.array_proto else {
            return false;
        };
        let key = self.shapes.atoms.lookup_key("slice");
        let slice_val = match self.own_property_of_handle(ap, "slice", key) {
            super::ops::OwnPropLookup::Data { value, .. } => value,
            _ => return false,
        };
        let Some(h) = slice_val.as_handle() else {
            return false;
        };
        let Some(id) = self.heap.native_fn(h) else {
            return false;
        };
        if !self.native_protos.is_empty() && self.native_protos.contains_key(&id.0) {
            return false;
        }
        if let Some(&bag) = self.native_props.get(&id.0)
            && let Some(call_key) = self.shapes.atoms.lookup_key("call")
            && !matches!(
                self.own_property_of_handle(bag, "call", Some(call_key)),
                super::ops::OwnPropLookup::Absent
            )
        {
            return false;
        }
        matches!(
            self.natives.get(id.0 as usize),
            Some(NativeCallable::Builtin(f, _))
                if std::ptr::fn_addr_eq(*f, crate::builtins::arr_slice as BuiltinFn)
        )
    }

    #[cfg(not(feature = "jit"))]
    pub(crate) fn is_array_slice_call_intact(&self) -> bool {
        false
    }

    /// Computes and syncs `JitContext::obj_has_own_prop_bits` and `object_proto_clean`.
    #[cfg(feature = "jit")]
    pub(crate) fn sync_obj_has_own_prop_bits(&mut self) {
        let bits = self.current_obj_has_own_prop_bits();
        let clean = u32::from(self.is_virtual_alloc_proto_clean());
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.obj_has_own_prop_bits = bits;
            ctx.object_proto_clean = clean;
        }
    }

    /// Returns the raw bits of `Object.prototype.hasOwnProperty` if intact, else `0`.
    #[cfg(feature = "jit")]
    pub(crate) fn current_obj_has_own_prop_bits(&self) -> u64 {
        let Some(op) = self.cur_realm.object_proto else {
            return 0;
        };
        let key = self.shapes.atoms.lookup_key("hasOwnProperty");
        match self.own_property_of_handle(op, "hasOwnProperty", key) {
            super::ops::OwnPropLookup::Data { value, .. } => {
                if let Some(h) = value.as_handle()
                    && let Some(id) = self.heap.native_fn(h)
                    && matches!(
                        self.natives.get(id.0 as usize),
                        Some(NativeCallable::Builtin(f, _))
                            if std::ptr::fn_addr_eq(
                                *f,
                                crate::builtins::object_math::obj_proto_has_own_property as BuiltinFn,
                            )
                    )
                {
                    if self.callable_proto(h) != self.cur_realm.function_proto {
                        return 0;
                    }
                    let call_key = self.shapes.atoms.lookup_key("call");
                    if self.native_props.get(&id.0).is_some_and(|&bag| {
                        !matches!(
                            self.own_property_of_handle(bag, "call", call_key),
                            super::ops::OwnPropLookup::Absent
                        )
                    }) {
                        return 0;
                    }
                    return value.to_bits();
                }
                0
            }
            _ => 0,
        }
    }

    /// Records the observed callee for a call-site inline cache on `proto_id`.
    ///
    /// Performs zero writes when the call IC already holds this callee or is polymorphic.
    pub(crate) fn record_call_ic(&mut self, proto_id: u32, call_ic_idx: u16, callee: JsValue) {
        if call_ic_idx == u16::MAX {
            return;
        }
        let target = match self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.call_ics.get(call_ic_idx as usize))
        {
            Some(ic) => ic.target,
            None => return,
        };
        if target == crate::ic::CallTarget::Polymorphic {
            return;
        }
        enum CallIcUpdate {
            JsProto(u32),
            Builtin(crate::ic::BuiltinId),
            HostMethod { native_id: u32, callee_bits: u64 },
            FastHost { fast_id: u32, callee_bits: u64 },
            BoundFn(crate::ic::BoundCallIc),
            Other,
        }
        let update = match callee.as_handle() {
            Some(handle) if handle.kind() == HeapKind::Function => {
                let Some(f) = self.heap.func(handle) else {
                    return;
                };
                let pid = f.proto_id();
                if target == (crate::ic::CallTarget::JsProto { proto_id: pid }) {
                    return;
                }
                if let crate::ic::CallTarget::PolyJs { targets, len } = target
                    && targets[..usize::from(len)].contains(&pid)
                {
                    return;
                }
                CallIcUpdate::JsProto(pid)
            }
            Some(handle) if handle.kind() == HeapKind::NativeFn => {
                let Some(id) = self.heap.native_fn(handle) else {
                    return;
                };
                match self.natives.get(id.0 as usize) {
                    Some(NativeCallable::Builtin(_, Some(bid))) => {
                        if target == (crate::ic::CallTarget::NativeBuiltin { id: *bid }) {
                            return;
                        }
                        CallIcUpdate::Builtin(*bid)
                    }
                    Some(NativeCallable::BuiltinCtor { .. })
                        if {
                            let s_bits = self.cur_realm.builtin_fn_bits
                                [crate::ic::BuiltinId::StringCtor.index()];
                            s_bits != 0 && callee.to_bits() == s_bits
                        } =>
                    {
                        let bid = crate::ic::BuiltinId::StringCtor;
                        if target == (crate::ic::CallTarget::NativeBuiltin { id: bid }) {
                            return;
                        }
                        CallIcUpdate::Builtin(bid)
                    }
                    Some(NativeCallable::HostMethod(_)) => {
                        let bits = callee.to_bits();
                        if target
                            == (crate::ic::CallTarget::HostMethod {
                                native_id: id.0,
                                callee_bits: bits,
                            })
                        {
                            return;
                        }
                        CallIcUpdate::HostMethod {
                            native_id: id.0,
                            callee_bits: bits,
                        }
                    }
                    Some(NativeCallable::HostMethodFast { fast_id, .. }) => {
                        let bits = callee.to_bits();
                        if target
                            == (crate::ic::CallTarget::FastHost {
                                fast_id: *fast_id,
                                callee_bits: bits,
                            })
                        {
                            return;
                        }
                        CallIcUpdate::FastHost {
                            fast_id: *fast_id,
                            callee_bits: bits,
                        }
                    }
                    Some(NativeCallable::Bound { .. }) => {
                        let callee_bits = callee.to_bits();
                        if matches!(
                            target,
                            crate::ic::CallTarget::BoundFn {
                                callee_bits: prev_bits,
                                ..
                            } if prev_bits == callee_bits
                        ) {
                            return;
                        }
                        // Unwrap up to 4 chained `bind` wrappers (innermost `this` wins,
                        // earlier bound args precede later ones per ECMA-262).
                        let mut cur = callee;
                        let mut bound_this = JsValue::undefined();
                        let mut arg_chunks: Vec<&[JsValue]> = Vec::new();
                        let mut total_bound_args = 0usize;
                        let mut hops = 0u8;
                        let mut valid_chain = true;
                        while let Some(h) = cur.as_handle() {
                            if h.kind() != HeapKind::NativeFn {
                                break;
                            }
                            let Some(nid) = self.heap.native_fn(h) else {
                                valid_chain = false;
                                break;
                            };
                            match self.natives.get(nid.0 as usize) {
                                Some(NativeCallable::Bound {
                                    target: inner_target,
                                    this_arg,
                                    bound_args,
                                }) => {
                                    hops = hops.saturating_add(1);
                                    if hops > 4 {
                                        valid_chain = false;
                                        break;
                                    }
                                    total_bound_args =
                                        total_bound_args.saturating_add(bound_args.len());
                                    if total_bound_args > 4 {
                                        valid_chain = false;
                                        break;
                                    }
                                    bound_this = *this_arg;
                                    arg_chunks.push(bound_args.as_slice());
                                    cur = *inner_target;
                                }
                                _ => {
                                    valid_chain = false;
                                    break;
                                }
                            }
                        }
                        let bound_info = if valid_chain
                            && let Some(th) = cur.as_handle()
                            && th.kind() == HeapKind::Function
                            && let Some(f) = self.heap.func(th)
                            && !f.is_async()
                            && !f.is_generator()
                            && f.bound_new_target().is_none_or(|v| v.is_undefined())
                            && f.super_ctor().is_none()
                            && f.captured_with_stack().is_none_or(|ws| ws.is_empty())
                        {
                            let tpid = f.proto_id();
                            self.protos
                                .get(tpid as usize)
                                .filter(|tp| tp.arguments_reg.is_none() && !tp.is_class_ctor)
                                .map(|_| {
                                    let mut bound_args = [0u64; 4];
                                    let mut pos = 0usize;
                                    for chunk in arg_chunks.into_iter().rev() {
                                        for &v in chunk {
                                            bound_args[pos] = v.to_bits();
                                            pos += 1;
                                        }
                                    }
                                    crate::ic::BoundCallIc {
                                        callee_bits,
                                        target_proto_id: tpid,
                                        target_bits: cur.to_bits(),
                                        bound_this_bits: bound_this.to_bits(),
                                        bound_argc: pos as u8,
                                        bound_args,
                                    }
                                })
                        } else {
                            None
                        };
                        match bound_info {
                            Some(info) => CallIcUpdate::BoundFn(info),
                            None => CallIcUpdate::Other,
                        }
                    }
                    _ => CallIcUpdate::Other,
                }
            }
            _ => CallIcUpdate::Other,
        };
        let Some(proto) = self.protos.get_mut(proto_id as usize) else {
            return;
        };
        let Some(ic) = proto.call_ics.get_mut(call_ic_idx as usize) else {
            return;
        };
        let mut ext_delta = 0usize;
        let mut force_mark_young = false;
        let (transitioned, mark_young) = match update {
            CallIcUpdate::JsProto(pid) => (ic.record_js_proto(pid), false),
            CallIcUpdate::Builtin(bid) => (ic.record_builtin(bid), false),
            CallIcUpdate::HostMethod {
                native_id,
                callee_bits,
            } => (ic.record_host_method(native_id, callee_bits), true),
            CallIcUpdate::FastHost {
                fast_id,
                callee_bits,
            } => (ic.record_fast_host(fast_id, callee_bits), true),
            CallIcUpdate::BoundFn(info) => {
                let changed = ic.record_bound_fn(info.callee_bits, info.target_proto_id);
                if matches!(ic.target, crate::ic::CallTarget::BoundFn { .. }) {
                    ext_delta = proto.set_bound_call_ic(call_ic_idx, info);
                    force_mark_young = true;
                    (changed, true)
                } else {
                    proto.clear_bound_call_ic(call_ic_idx);
                    (changed, false)
                }
            }
            CallIcUpdate::Other => {
                let changed = ic.record_other();
                if changed {
                    proto.clear_bound_call_ic(call_ic_idx);
                }
                (changed, false)
            }
        };
        let new_ic_epoch = if transitioned {
            proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
            Some(proto.ic_epoch)
        } else {
            None
        };
        if force_mark_young || (transitioned && mark_young) {
            self.mark_proto_ic_young(proto_id);
        }
        if ext_delta != 0 {
            self.add_proto_external_bytes(proto_id as usize, ext_delta);
        }
        #[cfg(feature = "jit")]
        if let Some(ic_epoch) = new_ic_epoch
            && let Some(Some(entry)) = self.jit_table.get(proto_id as usize)
            && entry.optimized
            && !entry.disabled
            && entry.compiled_ic_epoch != ic_epoch
            && entry.recompile_count == 0
        {
            self.maybe_compile_native_jit(proto_id);
        }
        #[cfg(not(feature = "jit"))]
        let _ = new_ic_epoch;
    }

    /// Allocates a host function callable and returns its [`JsValue`].
    pub fn alloc_host_fn(&mut self, f: HostFn) -> EcmaResult<JsValue> {
        let id = self.alloc_native(NativeCallable::Host(std::rc::Rc::from(f)))?;
        let handle = self.heap.alloc(HeapObject::NativeFn(id))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates a re-entrant host function with attached [`HostData`], `name`, and `length`.
    ///
    /// The returned function has no `prototype` property and is not constructable (`new f()`
    /// throws `TypeError`).
    pub fn alloc_host_fn_with_data(
        &mut self,
        f: HostDataFn,
        data: Box<dyn HostData>,
        name: &str,
        length: usize,
    ) -> EcmaResult<JsValue> {
        let id = self.alloc_native(NativeCallable::HostWithData(f))?;
        let handle = self.heap.alloc(HeapObject::NativeFn(id))?;
        let root_mark = self.save_roots();
        self.push_root(JsValue::from_handle(handle));
        let res = (|| -> EcmaResult<()> {
            self.heap.set_host_data(handle, data)?;
            let bag = self.resolve_prop_target(handle)?;
            let desc = PropertyDescriptor::data(PropertyAttributes::new(false, false, true));
            let name_val = self.heap.alloc_string(name)?;
            self.heap
                .define_property(bag, "name", name_val, desc, &mut self.shapes)?;
            self.heap.define_property(
                bag,
                "length",
                JsValue::from_f64(length as f64),
                desc,
                &mut self.shapes,
            )?;
            Ok(())
        })();
        self.restore_roots(root_mark);
        res?;
        Ok(JsValue::from_handle(handle))
    }

    /// Registers a host function as a global binding.
    pub fn register_host_fn(&mut self, name: &str, f: HostFn) -> EcmaResult<()> {
        let val = self.alloc_host_fn(f)?;
        self.cur_realm.globals.insert(name.to_owned(), val);
        self.bump_global_epoch();
        Ok(())
    }

    /// Reads a global binding by name.
    pub fn get_global(&self, name: &str) -> Option<JsValue> {
        if self.cur_realm.globals.contains_key(name)
            && let Some(gt) = self.cur_realm.global_this.as_handle()
            && let Some(gt_val) = self.heap.get_own_property(gt, name, &self.shapes)
        {
            return Some(gt_val);
        }
        self.cur_realm.globals.get(name).copied()
    }

    /// Sets or overwrites a global binding by name.
    ///
    /// Clears any prior top-level `const` lock for `name` so embedders can reset
    /// global bindings across iframe teardowns without triggering `TypeError:
    /// Assignment to constant variable` on subsequent scripts.
    pub fn set_global(&mut self, name: impl Into<String>, value: JsValue) {
        let key = name.into();
        if key == "globalThis" {
            if let Some(h) = value.as_handle() {
                self.heap.mark_global_object(h);
            }
            self.cur_realm.global_this = value;
        }
        self.cur_realm.global_consts.remove(&key);
        self.cur_realm.global_lex_decls.remove(&key);
        self.cur_realm.global_var_decls.remove(&key);
        self.remove_global_lex_slot(&key);
        self.cur_realm.globals.insert(key, value);
        self.bump_global_epoch();
    }

    /// Removes a global binding and any top-level `const` lock for `name`.
    pub fn remove_global(&mut self, name: &str) {
        self.cur_realm.global_consts.remove(name);
        self.cur_realm.global_lex_decls.remove(name);
        self.cur_realm.global_var_decls.remove(name);
        self.remove_global_lex_slot(name);
        if self.cur_realm.globals.remove(name).is_some() {
            self.bump_global_epoch();
        }
    }

    /// Returns `true` if `name` is a plain binding in `self.cur_realm.globals` not shadowed
    /// by an accessor on `globalThis` (safe to cache in `proto_global_ic`).
    #[inline]
    pub(crate) fn is_cacheable_plain_global(&self, name: &str) -> bool {
        if !self.cur_realm.globals.contains_key(name) {
            return false;
        }
        if self.cur_realm.global_non_plain.is_empty()
            || !self.cur_realm.global_non_plain.contains(name)
        {
            return true;
        }
        if let Some(gt) = self.cur_realm.global_this.as_handle()
            && let Some((_, desc)) = self.heap.get_property_descriptor(gt, name, &self.shapes)
            && matches!(desc.kind, crate::property::PropertyKind::Accessor { .. })
        {
            return false;
        }
        true
    }

    /// Returns the resolved ES module URL for `frame_idx`.
    ///
    /// For functions compiled inside a module (`CALL_FLAG_MODULE`), reads `mod_ctx[1]`
    /// from the outermost context in the frame's closure chain so closures retain the
    /// correct URL even after module evaluation returns or another module with identical
    /// source text is loaded.
    pub(crate) fn current_module_url_for_frame(&self, frame_idx: usize) -> String {
        let frame = if frame_idx == usize::MAX {
            self.frames.last().filter(|f| f.is_jit())
        } else {
            self.frames.get(frame_idx)
        };
        if let Some(f) = frame {
            let is_mod = self
                .protos
                .get(f.proto_id as usize)
                .is_some_and(|p| (p.call_flags & crate::bytecode::CALL_FLAG_MODULE) != 0);
            if is_mod {
                let mut cur = f.context().or_else(|| {
                    f.callee
                        .as_handle()
                        .and_then(|h| self.heap.func(h))
                        .and_then(|fn_obj| fn_obj.context())
                });
                while let Some(c) = cur {
                    match self.heap.context_parent(c) {
                        Some(p) => cur = Some(p),
                        None => {
                            if let Some(url_val) = self.heap.context_slot(c, 1)
                                && let Some(h) = url_val.as_handle()
                                && let Some(s) = self.heap.get_string(h)
                            {
                                return s.into_owned();
                            }
                            break;
                        }
                    }
                }
            }
        }
        self.cur_realm
            .current_module_url
            .clone()
            .unwrap_or_default()
    }

    /// Maps a global name to its `LAZY_*` bitmask if it belongs to a deferred built-in group.
    #[inline]
    pub(crate) fn lazy_builtin_bit(name: &str) -> u16 {
        use crate::vm::realm_state::*;
        let Some(&b) = name.as_bytes().first() else {
            return 0;
        };
        match b {
            b'T' if name == "Temporal" => LAZY_TEMPORAL,
            b'I' => match name {
                "Intl" => LAZY_INTL,
                "Int8Array" | "Int16Array" | "Int32Array" => LAZY_TYPED_ARRAY,
                _ => 0,
            },
            b'D' => match name {
                "Date" => LAZY_DATE,
                "DisposableStack" => LAZY_DISPOSABLE,
                "DataView" => LAZY_TYPED_ARRAY,
                _ => 0,
            },
            b'A' => match name {
                "AsyncDisposableStack" => LAZY_DISPOSABLE,
                "ArrayBuffer" | "Atomics" => LAZY_TYPED_ARRAY,
                _ => 0,
            },
            b'S' => match name {
                "SuppressedError" => LAZY_DISPOSABLE,
                "SharedArrayBuffer" => LAZY_TYPED_ARRAY,
                "ShadowRealm" => LAZY_SHADOW_REALM,
                _ => 0,
            },
            b'W' => match name {
                "WeakMap" | "WeakSet" | "WeakRef" => LAZY_WEAK,
                _ => 0,
            },
            b'F' => match name {
                "FinalizationRegistry" => LAZY_WEAK,
                "Float16Array" | "Float32Array" | "Float64Array" => LAZY_TYPED_ARRAY,
                _ => 0,
            },
            b'B' => match name {
                "BigInt" => LAZY_BIGINT,
                "BigInt64Array" | "BigUint64Array" => LAZY_TYPED_ARRAY,
                _ => 0,
            },
            b'U' => match name {
                "Uint8Array" | "Uint8ClampedArray" | "Uint16Array" | "Uint32Array" => {
                    LAZY_TYPED_ARRAY
                }
                _ => 0,
            },
            b'P' if name == "Proxy" => LAZY_PROXY,
            b'R' if name == "Reflect" => LAZY_PROXY,
            _ => 0,
        }
    }

    /// Ensures the lazy built-in group owning `name` (if any) is installed in the current realm.
    #[inline]
    pub(crate) fn ensure_lazy_global(&mut self, name: &str) -> EcmaResult<()> {
        if self.cur_realm.lazy_builtins == crate::vm::realm_state::LAZY_ALL {
            return Ok(());
        }
        let bit = Self::lazy_builtin_bit(name);
        if bit != 0 && (self.cur_realm.lazy_builtins & bit) == 0 {
            return crate::builtins::install::install_lazy_group(self, bit);
        }
        Ok(())
    }

    /// Ensures the lazy built-in group owning `name` (if any) is installed in `target_realm`.
    #[inline]
    pub(crate) fn ensure_lazy_global_in_realm(
        &mut self,
        target_realm: RealmId,
        name: &str,
    ) -> EcmaResult<()> {
        let bit = Self::lazy_builtin_bit(name);
        if bit == 0 {
            return Ok(());
        }
        let already = self
            .realm_state(target_realm)
            .is_some_and(|s| (s.lazy_builtins & bit) != 0);
        if already {
            return Ok(());
        }
        if target_realm == self.current_realm {
            return crate::builtins::install::install_lazy_group(self, bit);
        }
        let prev = self.switch_realm(target_realm);
        let res = crate::builtins::install::install_lazy_group(self, bit);
        self.switch_realm(prev);
        res
    }

    /// Ensures all deferred built-in groups are installed in `target_realm`.
    pub(crate) fn ensure_all_lazy_globals(&mut self, target_realm: RealmId) -> EcmaResult<()> {
        use crate::vm::realm_state::*;
        let missing = match self.realm_state(target_realm) {
            Some(s) => LAZY_ALL & !s.lazy_builtins,
            None => return Ok(()),
        };
        if missing == 0 {
            return Ok(());
        }
        let prev = if target_realm != self.current_realm {
            Some(self.switch_realm(target_realm))
        } else {
            None
        };
        let mut res = Ok(());
        for bit in [
            LAZY_TEMPORAL,
            LAZY_INTL,
            LAZY_DISPOSABLE,
            LAZY_WEAK,
            LAZY_BIGINT,
            LAZY_TYPED_ARRAY,
            LAZY_PROXY,
            LAZY_DATE,
            LAZY_SHADOW_REALM,
        ] {
            if (missing & bit) != 0 {
                res = crate::builtins::install::install_lazy_group(self, bit);
                if res.is_err() {
                    break;
                }
            }
        }
        if let Some(p) = prev {
            self.switch_realm(p);
        }
        res
    }

    /// Ensures `BigInt.prototype` is installed in the current realm.
    #[inline]
    pub(crate) fn ensure_lazy_bigint(&mut self) -> EcmaResult<()> {
        if (self.cur_realm.lazy_builtins & crate::vm::realm_state::LAZY_BIGINT) == 0 {
            return crate::builtins::install::install_lazy_group(
                self,
                crate::vm::realm_state::LAZY_BIGINT,
            );
        }
        Ok(())
    }

    /// Returns `globalThis` when the embedder installed a `Proxy` in its place.
    #[inline]
    fn direct_proxy_global_this(&self) -> Option<Handle> {
        self.cur_realm
            .global_this
            .as_handle()
            .filter(|h| h.kind() == crate::value::HeapKind::Proxy)
    }

    /// Walks `globalThis` and its `[[Prototype]]` chain, returning the first `Proxy`
    /// or host collection (or the last visited link if the chain exceeds 64 hops).
    #[inline]
    pub(crate) fn global_proto_chain_dynamic_link(&self) -> Option<Handle> {
        let mut cur = self.cur_realm.global_this.as_handle()?;
        let mut guard = 0usize;
        while guard <= 64 {
            guard += 1;
            if cur.kind() == crate::value::HeapKind::Proxy || self.heap.is_host_collection(cur) {
                return Some(cur);
            }
            cur = self.direct_proto_of_handle(cur)?;
        }
        Some(cur)
    }

    /// Returns the first `Proxy` on `start`'s `[[Prototype]]` chain, if any.
    #[inline]
    fn first_proxy_in_proto_chain(&self, start: Handle) -> Option<Handle> {
        let mut cur = self.direct_proto_of_handle(start);
        let mut guard = 0usize;
        while let Some(h) = cur {
            if guard > 64 {
                break;
            }
            guard += 1;
            if h.kind() == crate::value::HeapKind::Proxy {
                return Some(h);
            }
            cur = self.direct_proto_of_handle(h);
        }
        None
    }

    /// Returns a handle when `globalThis` or its `[[Prototype]]` chain contains a
    /// `Proxy` or host collection, preventing missing-global `typeof` IC caching.
    #[inline]
    #[cfg(feature = "jit")]
    pub(crate) fn proxy_global_this(&self) -> Option<Handle> {
        self.global_proto_chain_dynamic_link()
    }

    pub(crate) fn get_global_value(
        &mut self,
        name: &str,
        allow_missing_for_typeof: bool,
    ) -> EcmaResult<JsValue> {
        if let Some(table) = self
            .global_lex_tables
            .get(self.current_realm.index as usize)
            && let Some(&slot) = table.slots.get(name)
            && let Some(cell) = table.cells.get(slot as usize)
        {
            if cell.initialized != 0 {
                return Ok(JsValue::from_bits(cell.value_bits));
            }
            return Err(EcmaError::ReferenceError(format!("{name} is not defined")));
        }
        self.ensure_lazy_global(name)?;
        if let Some(v) = self.cur_realm.globals.get(name).copied() {
            if let Some(gt) = self.cur_realm.global_this.as_handle() {
                if !self.cur_realm.global_non_plain.is_empty()
                    && self.cur_realm.global_non_plain.contains(name)
                    && let Some((_, desc)) =
                        self.heap.get_property_descriptor(gt, name, &self.shapes)
                    && matches!(desc.kind, crate::property::PropertyKind::Accessor { .. })
                {
                    let name_owned = name.to_owned();
                    return self.get_property(self.cur_realm.global_this, &name_owned);
                }
                if let Some(gt_val) = self.heap.get_own_property(gt, name, &self.shapes) {
                    return Ok(gt_val);
                }
            }
            return Ok(v);
        }
        if let Some(proxy) = self.direct_proxy_global_this() {
            let receiver = self.cur_realm.global_this;
            let key = self.heap.alloc_string(name)?;
            let found = self.with_temp_roots(&[receiver, key], |vm| {
                if !crate::builtins::proxy_has(vm, proxy, key)? {
                    return Ok(None);
                }
                let Some(key_h) = key.as_handle() else {
                    return Ok(None);
                };
                crate::builtins::proxy_get_with_handle(vm, proxy, key_h, receiver).map(Some)
            })?;
            if let Some(val) = found {
                return Ok(val);
            }
        } else if let Some(gt) = self.cur_realm.global_this.as_handle() {
            if self.first_proxy_in_proto_chain(gt).is_some() {
                let shape_key = self.shapes.atoms.lookup_key(name);
                match self.reflect_has_walk(gt, name, shape_key, 64)? {
                    Ok(true) => {
                        let name_owned = name.to_owned();
                        return self.get_property(self.cur_realm.global_this, &name_owned);
                    }
                    Ok(false) => {}
                    Err(proxy_h) => {
                        let receiver = self.cur_realm.global_this;
                        let key = self.heap.alloc_string(name)?;
                        let found = self.with_temp_roots(&[receiver, key], |vm| {
                            if !crate::builtins::proxy_has(vm, proxy_h, key)? {
                                return Ok(None);
                            }
                            let Some(key_h) = key.as_handle() else {
                                return Ok(None);
                            };
                            crate::builtins::proxy_get_with_handle(vm, proxy_h, key_h, receiver)
                                .map(Some)
                        })?;
                        if let Some(val) = found {
                            return Ok(val);
                        }
                    }
                }
            } else if self.has_property_str(self.cur_realm.global_this, name) {
                let name_owned = name.to_owned();
                return self.get_property(self.cur_realm.global_this, &name_owned);
            }
        }
        if allow_missing_for_typeof {
            return Ok(JsValue::undefined());
        }
        Err(EcmaError::ReferenceError(format!("{name} is not defined")))
    }

    /// Writes a global binding by `name`.
    ///
    /// Handles constant bindings, own/inherited accessors on `globalThis` (rooting
    /// `val` across setter calls), read-only data properties, writable data
    /// properties, and missing bindings (strict `ReferenceError` vs sloppy creation).
    pub(crate) fn set_global_value(
        &mut self,
        name: &str,
        val: JsValue,
        strict: bool,
        allow_missing_create: bool,
    ) -> EcmaResult<()> {
        if let Some(table) = self
            .global_lex_tables
            .get_mut(self.current_realm.index as usize)
            && let Some(&slot) = table.slots.get(name)
            && let Some(cell) = table.cells.get_mut(slot as usize)
        {
            if cell.is_const != 0 && cell.initialized != 0 {
                return Err(EcmaError::TypeError(
                    "Assignment to constant variable.".into(),
                ));
            }
            cell.value_bits = val.to_bits();
            cell.initialized = 1;
            return Ok(());
        }
        self.ensure_lazy_global(name)?;
        if self.cur_realm.global_consts.contains(name) && self.cur_realm.globals.contains_key(name)
        {
            return Err(EcmaError::TypeError(
                "Assignment to constant variable.".into(),
            ));
        }

        // Fast path (§3.2): plain writable global binding in `self.cur_realm.globals`.
        // Skip descriptor lookup on `globalThis` when `globalThis` is not sealed
        // and `name` has not been marked non-plain via `defineProperty`.
        if !self.cur_realm.global_this_sealed
            && !matches!(name, "NaN" | "Infinity" | "undefined")
            && (self.cur_realm.global_non_plain.is_empty()
                || !self.cur_realm.global_non_plain.contains(name))
            && let Some(slot) = self.cur_realm.globals.get_mut(name)
        {
            *slot = val;
            if let Some(gt) = self.cur_realm.global_this.as_handle()
                && self.heap.get_own_property(gt, name, &self.shapes).is_some()
            {
                let _ = self.heap.set_property(gt, name, val, &mut self.shapes);
                self.heap.refresh_fast_meta(gt);
            }
            self.bump_global_value_epoch();
            return Ok(());
        }

        if let Some(proxy) = self.direct_proxy_global_this()
            && !self.cur_realm.globals.contains_key(name)
        {
            let receiver = self.cur_realm.global_this;
            let key = self.heap.alloc_string(name)?;
            let stored = self.with_temp_roots(&[receiver, key, val], |vm| {
                if !crate::builtins::proxy_has(vm, proxy, key)? {
                    return Ok(None);
                }
                let Some(key_h) = key.as_handle() else {
                    return Ok(None);
                };
                crate::builtins::proxy_set_with_handle(vm, proxy, key_h, val, receiver).map(Some)
            })?;
            match stored {
                Some(true) => {
                    self.bump_global_epoch();
                    return Ok(());
                }
                Some(false) if strict => {
                    return Err(EcmaError::TypeError(format!(
                        "Cannot assign to read only property '{name}' of object '#<Object>'"
                    )));
                }
                Some(false) => return Ok(()),
                None => {}
            }
        }

        let gt_opt = self.cur_realm.global_this.as_handle();

        if let Some(gt) = gt_opt
            && let Some((_, desc)) = self.heap.get_property_descriptor(gt, name, &self.shapes)
        {
            match desc.kind {
                crate::property::PropertyKind::Accessor { setter, .. } => {
                    if let Some(setter) = setter {
                        let this_val = self.cur_realm.global_this;
                        self.with_temp_roots(&[val], |vm| vm.call_value(setter, this_val, &[val]))?;
                        self.bump_global_epoch();
                        return Ok(());
                    }
                    if strict {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{name}' which has only a getter"
                        )));
                    }
                    return Ok(());
                }
                crate::property::PropertyKind::Data if !desc.attrs.writable => {
                    if strict {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{name}' of object '#<Object>'"
                        )));
                    }
                    return Ok(());
                }
                crate::property::PropertyKind::Data => {
                    if let Some(slot) = self.cur_realm.globals.get_mut(name) {
                        *slot = val;
                    }
                    let _ = self.heap.set_property(gt, name, val, &mut self.shapes);
                    self.heap.refresh_fast_meta(gt);
                    self.bump_global_value_epoch();
                    return Ok(());
                }
            }
        }

        if matches!(name, "NaN" | "Infinity" | "undefined") {
            if strict {
                return Err(EcmaError::TypeError(format!(
                    "Cannot assign to read only property '{name}' of object '#<Object>'"
                )));
            }
            return Ok(());
        }

        if let Some(gt) = gt_opt
            && let Some(prop_key) = self.shapes.atoms.lookup_key(name)
        {
            match self.lookup_for_set(gt, prop_key) {
                super::ops::SetPropLookup::Setter(setter_opt) => {
                    if let Some(setter) = setter_opt {
                        let this_val = self.cur_realm.global_this;
                        self.with_temp_roots(&[val], |vm| vm.call_value(setter, this_val, &[val]))?;
                        self.bump_global_epoch();
                        return Ok(());
                    }
                    if strict {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot set property '{name}' which has only a getter"
                        )));
                    }
                    return Ok(());
                }
                super::ops::SetPropLookup::ReadOnly => {
                    if strict {
                        return Err(EcmaError::TypeError(format!(
                            "Cannot assign to read only property '{name}' of object '#<Object>'"
                        )));
                    }
                    return Ok(());
                }
                super::ops::SetPropLookup::OwnDataWritable
                | super::ops::SetPropLookup::ProtoProxy(_)
                | super::ops::SetPropLookup::Absent => {}
            }
        }

        if let Some(slot) = self.cur_realm.globals.get_mut(name) {
            *slot = val;
            self.bump_global_epoch();
            return Ok(());
        }

        if strict && !allow_missing_create {
            return Err(EcmaError::ReferenceError(format!("{name} is not defined")));
        }

        self.cur_realm.globals.insert(name.to_owned(), val);
        if let Some(gt) = gt_opt {
            let desc = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(true, true, true),
            );
            let _ = self
                .heap
                .define_property(gt, name, val, desc, &mut self.shapes);
            self.heap.refresh_fast_meta(gt);
        }
        self.bump_global_epoch();
        Ok(())
    }

    /// Advances `global_epoch` without invalidating direct `globalThis` slot pointers.
    #[inline]
    #[allow(dead_code)]
    fn bump_global_value_epoch(&mut self) {
        self.heap.bump_global_value_epoch();
        self.next_global_epoch = self.next_global_epoch.wrapping_add(1).max(1);
        self.cur_realm.global_epoch = self.next_global_epoch;
    }

    /// Advances `global_struct_epoch`, skipping `0` so zeroed IC slots always miss.
    #[inline]
    pub(crate) fn bump_global_struct_epoch(&mut self) {
        self.heap.bump_global_struct_epoch();
        self.next_global_epoch = self.next_global_epoch.wrapping_add(1).max(1);
        self.cur_realm.global_epoch = self.next_global_epoch;
    }

    /// Advances `global_epoch` and `global_struct_epoch`, skipping `0` so zeroed IC slots always miss.
    #[inline]
    pub(crate) fn bump_global_epoch(&mut self) {
        self.bump_global_struct_epoch();
    }

    /// Returns a direct pointer to an existing own data property slot on realm 0's `globalThis`
    /// together with its writable flag (`1` = writable data property, `0` = read-only).
    ///
    /// Returns `None` for non-root realms, lexical globals, missing/inherited properties,
    /// and accessors. Shape-mode properties return an arena pointer; dictionary-mode properties
    /// return an entry index into `DictProperties::entries` (no raw pointer cached in IC).
    #[cfg(feature = "jit")]
    pub(crate) fn global_var_cell_info(&mut self, name: &str) -> Option<GlobalVarSlot> {
        if self.current_realm.index() != 0 {
            return None;
        }
        if self
            .global_lex_tables
            .first()
            .is_some_and(|t| t.slots.contains_key(name))
        {
            return None;
        }
        let gt = self.cur_realm.global_this.as_handle()?;
        if name == "globalThis"
            && self.cur_realm.globals.get("globalThis").copied() == Some(self.cur_realm.global_this)
            && self
                .heap
                .get_own_property(gt, "globalThis", &self.shapes)
                .is_none()
        {
            let gt_key = self.shapes.atoms.key("globalThis");
            let desc = crate::property::PropertyDescriptor::data(
                crate::property::PropertyAttributes::new(true, false, true),
            );
            let _ = self.heap.define_property_key(
                gt,
                gt_key,
                self.cur_realm.global_this,
                desc,
                &mut self.shapes,
            );
        }
        let cell = gt.index();
        let key = self.shapes.atoms.lookup_key(name)?;
        let w0 = self.heap.arena().read(cell, 0);
        let kind = ((w0 >> crate::gc::header::KIND_SHIFT) & 0xFF) as u8;
        if kind != crate::value::HeapKind::Object as u8 {
            return None;
        }
        let flags =
            crate::gc::CellFlags::from_bits(((w0 >> crate::gc::header::FLAGS_SHIFT) & 0xFF) as u8);
        if flags.contains(crate::gc::CellFlags::DICT_MODE) {
            let dict = self.heap.side_tables().dict_props.get(&cell)?;
            let idx = dict.get_index(key)?;
            let (_, _, opt_desc) = dict.get_entry(idx)?;
            let desc = opt_desc.unwrap_or_else(crate::property::PropertyDescriptor::data_default);
            let is_writable = match desc.kind {
                crate::property::PropertyKind::Data => {
                    desc.attrs.writable && !self.cur_realm.global_consts.contains(name)
                }
                crate::property::PropertyKind::Accessor { .. } => return None,
            };
            return Some(GlobalVarSlot::DictIdx(idx as u32, u8::from(is_writable)));
        }
        let shape = (w0 >> crate::gc::header::SHAPE_SHIFT) as u32;
        let slot = self.shapes.lookup_key(crate::shape::ShapeId(shape), key)?;
        if self.heap.get_accessor(cell, slot).is_some() {
            return None;
        }
        let (_, desc) = self.heap.get_property_descriptor(gt, name, &self.shapes)?;
        let is_writable = match desc.kind {
            crate::property::PropertyKind::Data => {
                desc.attrs.writable && !self.cur_realm.global_consts.contains(name)
            }
            crate::property::PropertyKind::Accessor { .. } => return None,
        };
        let slot_len =
            self.heap
                .arena()
                .read(cell, crate::heap::arena_store::OBJ_SLOT_LEN_OFFSET) as u32;
        if slot >= slot_len {
            return None;
        }
        let mask = self.heap.arena_mask() as usize;
        if (slot as usize) < crate::heap::INLINE_PROP_SLOTS {
            let word_off =
                (cell + crate::heap::arena_store::OBJ_INLINE_OFFSET + slot) as usize & mask;
            let base = self.heap.arena_base_mut();
            return Some(GlobalVarSlot::ArenaPtr(
                base.wrapping_add(word_off),
                slot,
                u8::from(is_writable),
            ));
        }
        let w1 = self.heap.arena().read(cell, 1);
        let storage = (w1 >> crate::gc::header::STORAGE_SHIFT) as u32;
        if storage == 0 {
            return None;
        }
        let ov_idx = slot - crate::heap::INLINE_PROP_SLOTS as u32;
        let ov_len = self
            .heap
            .arena()
            .read(storage, crate::heap::arena_store::SLOTS_LEN_OFFSET) as u32;
        if ov_idx >= ov_len {
            return None;
        }
        let word_off =
            (storage + crate::heap::arena_store::SLOTS_DATA_OFFSET + ov_idx) as usize & mask;
        let base = self.heap.arena_base_mut();
        Some(GlobalVarSlot::ArenaPtr(
            base.wrapping_add(word_off),
            slot,
            u8::from(is_writable),
        ))
    }

    /// Returns `(entries_ptr, entries_len)` for realm 0 `globalThis`'s `DictProperties::entries`,
    /// or `(null, 0)` if not in realm 0 or not in dictionary mode.
    #[cfg(feature = "jit")]
    pub(crate) fn global_dict_entries_raw(&mut self) -> (*mut u8, u32) {
        if self.current_realm.index() == 0 {
            (
                self.heap.root_global_dict_ptr,
                self.heap.root_global_dict_len,
            )
        } else {
            (std::ptr::null_mut(), 0)
        }
    }

    /// Ensures realm 0's `globalThis` is in the sticky-mark remembered set before minor GC
    /// so young handles written directly into its slots by JIT `SetGlobal` are always traced.
    #[inline]
    fn remember_root_global_this(&mut self) {
        let gt_opt = if self.current_realm.index() == 0 {
            self.cur_realm.global_this.as_handle()
        } else {
            self.realms
                .first()
                .and_then(|s| s.state.as_ref())
                .and_then(|s| s.global_this.as_handle())
        };
        if let Some(gt) = gt_opt {
            let cell = gt.index();
            self.heap.write_barrier(cell as usize);
            if self.heap.obj(gt).is_some_and(|o| !o.is_dict()) {
                let storage = crate::gc::header::word1_storage(self.heap.arena().read(cell, 1));
                if storage != 0 {
                    self.heap.write_barrier(storage as usize);
                }
            }
        }
    }

    /// Returns the total approximate bytes held by live [`crate::vm::ValidityCell`] instances.
    #[inline]
    pub fn validity_cell_bytes(&self) -> usize {
        self.validity_cell_live_count
            .load(std::sync::atomic::Ordering::Relaxed)
            * crate::vm::VALIDITY_CELL_BYTES
    }

    /// Returns the per-evaluation template ID active in `frame_idx`, or `0` if none.
    #[inline]
    pub(crate) fn frame_eval_id(&self, frame_idx: usize) -> u64 {
        if let Some(eid) = self
            .frames
            .extras(frame_idx)
            .map(|e| e.eval_id)
            .filter(|&id| id != 0)
        {
            return eid;
        }
        if let Some(h) = self
            .frames
            .get(frame_idx)
            .and_then(|f| f.callee.as_handle())
            && h.kind() == HeapKind::Function
        {
            return self.heap.fn_eval_id(h);
        }
        0
    }

    /// Reconciles `heap`'s external-bytes total with [`Self::validity_cell_bytes`].
    #[inline]
    pub(crate) fn sync_validity_cell_bytes(&mut self) {
        let cur = self.validity_cell_bytes();
        let prev = self.accounted_validity_cell_bytes;
        if cur > prev {
            self.heap.add_external_bytes(cur - prev);
            self.accounted_validity_cell_bytes = cur;
        } else if prev > cur {
            self.heap.sub_external_bytes(prev - cur);
            self.accounted_validity_cell_bytes = cur;
        }
    }

    /// Reconciles `heap`'s external-bytes total with [`ScriptCache::metadata_bytes`].
    #[inline]
    pub(crate) fn sync_script_cache_bytes(&mut self) {
        let cur = self.script_cache.metadata_bytes();
        let prev = self.accounted_script_cache_bytes;
        if cur > prev {
            self.heap.add_external_bytes(cur - prev);
            self.accounted_script_cache_bytes = cur;
        } else if prev > cur {
            self.heap.sub_external_bytes(prev - cur);
            self.accounted_script_cache_bytes = cur;
        }
    }

    /// Returns the configured byte cap for the per-VM script cache.
    #[inline]
    pub(crate) fn script_cache_cap(&self) -> usize {
        self.max_script_cache_bytes
            .unwrap_or_else(|| ScriptCache::cap_for_heap(self.heap.max_heap_bytes()))
    }

    /// Returns total bytes attributed to cached scripts (metadata + bytecode/proto external).
    pub(crate) fn script_cache_total_bytes(&self) -> usize {
        let mut total = self.script_cache.metadata_bytes();
        for pid_u32 in self.script_cache.pinned_proto_ids() {
            total = total.saturating_add(self.proto_bytes_for_script_cache(pid_u32));
        }
        total
    }

    #[inline]
    fn proto_bytes_for_script_cache(&self, pid_u32: u32) -> usize {
        let pid = pid_u32 as usize;
        self.proto_external_bytes.get(pid).copied().unwrap_or(0)
    }

    /// Evicts unused cached scripts (one-shot first, then oldest `last_used`) until
    /// total cached bytes fit under the cap (or no evictable entries remain).
    /// Returns the number of evicted entries.
    fn evict_script_cache_with_liveness(
        &mut self,
        live_mask: Option<&[bool]>,
        force_all_unused: bool,
    ) -> usize {
        if self.script_cache.is_empty() {
            return 0;
        }
        let cap = self.script_cache_cap();
        let mut total = self.script_cache_total_bytes();
        if !force_all_unused && total <= cap {
            return 0;
        }
        let target = if force_all_unused {
            0
        } else {
            cap.saturating_mul(3) / 4
        };
        let candidates = self
            .script_cache
            .eviction_candidates(|pid| match live_mask {
                Some(mask) => mask.get(pid as usize).copied().unwrap_or(false),
                None => self.frames.iter().any(|f| f.proto_id == pid),
            });
        let mut evicted = 0usize;
        for (id, proto_ids, meta_bytes) in candidates {
            if !force_all_unused && total <= target {
                break;
            }
            let mut freed = meta_bytes;
            for pid in proto_ids {
                freed = freed.saturating_add(self.proto_bytes_for_script_cache(pid));
            }
            if self.script_cache.remove(id) > 0 {
                total = total.saturating_sub(freed);
                evicted = evicted.saturating_add(1);
                self.stats.script_cache_evictions =
                    self.stats.script_cache_evictions.saturating_add(1);
            }
        }
        self.sync_script_cache_bytes();
        evicted
    }

    /// Fast cap check after inserting a new script into the cache.
    pub(crate) fn evict_script_cache_over_cap(&mut self) {
        if self.script_cache_total_bytes() > self.script_cache_cap() {
            self.evict_script_cache_with_liveness(None, false);
        }
    }

    /// Returns the `[[Prototype]]` of the function or native function `h`. The default comes
    /// from the realm of `h`, not from the running one.
    pub(crate) fn callable_proto(&self, h: Handle) -> Option<Handle> {
        if let Some(f) = self.heap.func(h) {
            if f.has_null_proto() {
                return None;
            }
            return f
                .proto()
                .or_else(|| self.fn_default_proto(f.is_async(), f.is_generator()));
        }
        let id = self.heap.native_fn(h)?;
        if self.native_null_protos.contains(&id.0) {
            return None;
        }
        self.native_protos.get(&id.0).copied().or_else(|| {
            let realm = self
                .realm_state(self.native_realm(id))
                .unwrap_or(&self.cur_realm);
            // `Function.prototype` itself inherits from `Object.prototype`.
            realm
                .function_proto
                .filter(|&p| p != h)
                .or(realm.object_proto)
        })
    }

    /// Returns the direct `[[Prototype]]` handle of `h`, or `None` if null or unknown.
    #[inline]
    pub(crate) fn direct_proto_of(&self, h: Handle) -> Option<Handle> {
        match h.kind() {
            HeapKind::Object => self.heap.obj(h)?.proto(),
            HeapKind::Function | HeapKind::NativeFn => self.callable_proto(h),
            HeapKind::Array => self.effective_builtin_proto(h, self.cur_realm.array_proto),
            HeapKind::Map => self.effective_builtin_proto(h, self.cur_realm.map_proto),
            HeapKind::Set => self.effective_builtin_proto(h, self.cur_realm.set_proto),
            HeapKind::RegExp => self.effective_builtin_proto(h, self.cur_realm.regexp_proto),
            HeapKind::DataView => self.effective_builtin_proto(h, self.cur_realm.data_view_proto),
            HeapKind::Promise => self.effective_builtin_proto(h, self.cur_realm.promise_proto),
            HeapKind::ArrayBuffer => {
                self.effective_builtin_proto(h, self.cur_realm.array_buffer_proto)
            }
            HeapKind::SharedArrayBuffer => {
                self.effective_builtin_proto(h, self.cur_realm.shared_array_buffer_proto)
            }
            HeapKind::WeakMap => self.effective_builtin_proto(h, self.cur_realm.weak_map_proto),
            HeapKind::WeakSet => self.effective_builtin_proto(h, self.cur_realm.weak_set_proto),
            HeapKind::WeakRef => self.effective_builtin_proto(h, self.cur_realm.weak_ref_proto),
            HeapKind::FinalizationRegistry => {
                self.effective_builtin_proto(h, self.cur_realm.finalization_registry_proto)
            }
            HeapKind::TypedArray => self.instance_protos.get(&h).copied().flatten(),
            _ => None,
        }
    }

    /// Returns the existing [`crate::vm::ValidityCell`] for `proto` or allocates one,
    /// registering `proto` in each ancestor prototype's `dependants` list (cycle-safe).
    /// Creating a cell for an object becoming a prototype for the first time bumps NO cells.
    pub(crate) fn validity_cell_for(
        &mut self,
        proto: Handle,
    ) -> std::sync::Arc<crate::vm::ValidityCell> {
        if let Some(node) = self.proto_cells.get(&proto) {
            return std::sync::Arc::clone(&node.cell);
        }
        let cell = std::sync::Arc::new(crate::vm::ValidityCell::new(std::sync::Arc::clone(
            &self.validity_cell_live_count,
        )));
        self.proto_cells.insert(
            proto,
            ProtoCellNode {
                cell: std::sync::Arc::clone(&cell),
                dependants: Vec::new(),
            },
        );
        self.heap.mark_as_prototype(proto);
        // Walk ancestors and register each node as a dependant of its direct prototype.
        let mut child = proto;
        let mut cur = self.direct_proto_of(child);
        let mut visited = crate::fxhash::FxHashSet::default();
        visited.insert(proto);
        while let Some(parent) = cur {
            if !visited.insert(parent) || visited.len() > 64 {
                break;
            }
            let parent_existed = self.proto_cells.contains_key(&parent);
            if !parent_existed {
                let pcell = std::sync::Arc::new(crate::vm::ValidityCell::new(
                    std::sync::Arc::clone(&self.validity_cell_live_count),
                ));
                self.proto_cells.insert(
                    parent,
                    ProtoCellNode {
                        cell: pcell,
                        dependants: vec![child],
                    },
                );
                self.heap.mark_as_prototype(parent);
            } else if let Some(pnode) = self.proto_cells.get_mut(&parent)
                && !pnode.dependants.contains(&child)
            {
                pnode.dependants.push(child);
            }
            if parent_existed {
                break;
            }
            child = parent;
            cur = self.direct_proto_of(child);
        }
        self.sync_validity_cell_bytes();
        cell
    }

    /// Captures a [`crate::vm::ValidityCellGuard`] for `proto` (`None` returns `None`).
    #[inline]
    pub(crate) fn validity_cell_guard_for(
        &mut self,
        proto: Option<Handle>,
    ) -> Option<crate::vm::ValidityCellGuard> {
        let h = proto?;
        let cell = self.validity_cell_for(h);
        Some(crate::vm::ValidityCellGuard::capture(cell))
    }

    /// Captures a [`crate::vm::ValidityCellGuard`] for `self.cur_realm.scalar_repl_cell`.
    #[inline]
    #[cfg(feature = "jit")]
    pub(crate) fn scalar_repl_guard(&self) -> crate::vm::ValidityCellGuard {
        crate::vm::ValidityCellGuard::capture(std::sync::Arc::clone(
            &self.cur_realm.scalar_repl_cell,
        ))
    }

    /// Returns the validity cell for `String.prototype`, creating it on demand.
    #[inline]
    #[cfg(feature = "jit")]
    pub(crate) fn string_proto_cell(&mut self) -> Option<std::sync::Arc<crate::vm::ValidityCell>> {
        let sp = self.cur_realm.string_proto?;
        Some(self.validity_cell_for(sp))
    }

    /// Bumps `for_in_proto_ver`, skipping `0`.
    #[inline]
    fn bump_for_in_proto_ver(&mut self) {
        self.cur_realm.for_in_proto_ver = self.cur_realm.for_in_proto_ver.wrapping_add(1);
        if self.cur_realm.for_in_proto_ver == 0 {
            self.cur_realm.for_in_proto_ver = 1;
        }
        #[cfg(feature = "jit")]
        self.sync_jit_ctx_for_in_cache();
    }

    /// Invalidates `obj`'s validity cell and every transitive dependant via BFS (cycle-safe).
    ///
    /// Does nothing if `obj` is not tracked in `self.proto_cells` (except bumping
    /// `scalar_repl_cell` if `obj` is `Object.prototype` or `Array.prototype`).
    pub(crate) fn invalidate_proto(&mut self, obj: Handle) {
        let is_scalar_owner =
            Some(obj) == self.cur_realm.object_proto || Some(obj) == self.cur_realm.array_proto;
        if !self.proto_cells.contains_key(&obj) {
            if is_scalar_owner {
                self.cur_realm.scalar_repl_cell.bump();
                self.array_species_cell.bump();
                #[cfg(feature = "jit")]
                self.clear_mega_prop_cache();
            } else if Some(obj) == self.array_species_cache.get().ctor_bag {
                self.array_species_cell.bump();
            }
            if self.heap.is_prototype_cell(obj) {
                self.bump_for_in_proto_ver();
            }
            return;
        }
        let mut queue = VecDeque::new();
        let mut visited = crate::fxhash::FxHashSet::default();
        queue.push_back(obj);
        visited.insert(obj);
        let mut hit_scalar = is_scalar_owner;
        while let Some(cur) = queue.pop_front() {
            if Some(cur) == self.cur_realm.object_proto || Some(cur) == self.cur_realm.array_proto {
                hit_scalar = true;
            }
            if let Some(node) = self.proto_cells.get(&cur) {
                node.cell.bump();
                for &dep in &node.dependants {
                    if visited.insert(dep) {
                        queue.push_back(dep);
                    }
                }
            }
        }
        if hit_scalar {
            self.cur_realm.scalar_repl_cell.bump();
            self.array_species_cell.bump();
        } else if Some(obj) == self.array_species_cache.get().ctor_bag {
            self.array_species_cell.bump();
        }
        #[cfg(feature = "jit")]
        self.clear_mega_prop_cache();
        self.bump_for_in_proto_ver();
    }

    /// Handles a `[[Prototype]]` change on `obj`.
    ///
    /// Marks `new_proto`'s chain as `IS_PROTOTYPE` and bumps `global_struct_epoch`
    /// whenever `obj` is a global object or already marked `IS_PROTOTYPE`.
    pub(crate) fn on_set_prototype_of(
        &mut self,
        obj: Handle,
        old_proto: Option<Handle>,
        new_proto: Option<Handle>,
    ) {
        if old_proto == new_proto {
            return;
        }
        if let Some(new_p) = new_proto {
            self.mark_proto_chain_as_prototype(new_p);
        }
        if self.heap.is_global_cell(obj.index()) || self.heap.is_prototype_cell(obj) {
            self.bump_global_struct_epoch();
        }
        if !self.proto_cells.contains_key(&obj) {
            return;
        }
        if let Some(old_p) = old_proto
            && let Some(old_node) = self.proto_cells.get_mut(&old_p)
        {
            old_node.dependants.retain(|&d| d != obj);
        }
        if let Some(new_p) = new_proto {
            let _ = self.validity_cell_for(new_p);
            if let Some(new_node) = self.proto_cells.get_mut(&new_p)
                && !new_node.dependants.contains(&obj)
            {
                new_node.dependants.push(obj);
            }
        }
        self.invalidate_proto(obj);
    }

    /// `iteration_intact` bit: `Array.prototype[Symbol.iterator]` and `%ArrayIteratorPrototype%.next` intact.
    pub(crate) const ITER_INTACT_ARRAY: u8 = 1 << 0;
    /// `iteration_intact` bit: `Map.prototype[Symbol.iterator]`, `entries`, and `%MapIteratorPrototype%.next` intact.
    pub(crate) const ITER_INTACT_MAP: u8 = 1 << 1;
    /// `iteration_intact` bit: `Set.prototype[Symbol.iterator]`, `values`, and `%SetIteratorPrototype%.next` intact.
    pub(crate) const ITER_INTACT_SET: u8 = 1 << 2;
    /// `iteration_intact` bit: `String.prototype[Symbol.iterator]` and `%StringIteratorPrototype%.next` intact.
    pub(crate) const ITER_INTACT_STRING: u8 = 1 << 3;
    /// `iteration_intact` bit: watched prototypes have been flagged and bits initialized.
    pub(crate) const ITER_GUARD_INIT: u8 = 1 << 7;

    /// Invalidates `handle`'s validity cell (if tracked) and updates `iteration_intact`
    /// and `fn_call_bits`/`fn_apply_bits` when watched.
    #[inline]
    pub(crate) fn on_proto_mutated(&mut self, handle: Handle) {
        self.invalidate_proto(handle);
        if self.heap.is_iter_watched(handle) {
            self.recompute_iteration_intact();
        }
        if let Some(pc) = self.cur_realm.promise_ctor
            && handle != pc
            && self
                .heap
                .native_fn(pc)
                .and_then(|id| self.native_props.get(&id.0).copied())
                == Some(handle)
        {
            self.invalidate_proto(pc);
        }
        #[cfg(feature = "jit")]
        {
            if Some(handle) == self.cur_realm.object_proto
                || Some(handle) == self.cur_realm.array_proto
            {
                self.sync_obj_has_own_prop_bits();
            }
            if let Some(fp) = self.cur_realm.function_proto {
                let is_fp = handle == fp
                    || self
                        .heap
                        .native_fn(fp)
                        .and_then(|id| self.native_props.get(&id.0).copied())
                        == Some(handle);
                if is_fp {
                    self.sync_fn_call_apply_bits();
                    if is_fp && handle != fp {
                        self.invalidate_proto(fp);
                    }
                }
            }
        }
    }

    /// Marks `start` and every reachable ancestor on its `[[Prototype]]` chain as a prototype.
    ///
    /// Also marks attached property bags (for `Function`, `NativeFn`, `Array`, etc.) so
    /// mutations to those bags invalidate prototype-chain inline caches.
    pub(crate) fn mark_proto_chain_as_prototype(&mut self, start: Handle) {
        let mut cur_opt = Some(start);
        let mut guard = 0usize;
        while let Some(cur) = cur_opt {
            if guard > 64 {
                break;
            }
            guard += 1;
            self.heap.mark_as_prototype(cur);
            if cur.kind() == HeapKind::Function
                && let Some(props) = self.heap.func(cur).and_then(|f| f.props())
            {
                self.heap.mark_as_prototype(props);
            }
            if cur.kind() == HeapKind::NativeFn
                && let Some(id) = self.heap.native_fn(cur)
                && let Some(bag) = self.native_props.get(&id.0).copied()
            {
                self.heap.mark_as_prototype(bag);
            }
            if let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&cur).copied() {
                self.heap.mark_as_prototype(bag);
            }
            cur_opt = self.direct_proto_of_handle(cur);
        }
    }

    /// Initializes the iteration-intact guard on first use.
    #[inline]
    pub(crate) fn ensure_iteration_guard(&mut self) {
        if self.cur_realm.iteration_intact & Self::ITER_GUARD_INIT == 0 {
            self.recompute_iteration_intact();
        }
    }

    /// Returns `true` when `val` is the exact built-in function `f`.
    #[inline]
    pub(crate) fn is_builtin_fn_addr(&self, val: JsValue, f: BuiltinFn) -> bool {
        let Some(h) = val.as_handle().filter(|h| h.kind() == HeapKind::NativeFn) else {
            return false;
        };
        let Some(id) = self.heap.native_fn(h) else {
            return false;
        };
        matches!(
            self.natives.get(id.0 as usize),
            Some(NativeCallable::Builtin(g, _)) if std::ptr::fn_addr_eq(*g, f)
        )
    }

    /// Registers the built-in iteration prototypes in the heap's watched prototype
    /// table and recomputes all `ITER_INTACT_*` bits.
    pub(crate) fn recompute_iteration_intact(&mut self) {
        let iter_proto = self.cur_realm.iterator_proto;
        let arr_iter_proto = crate::builtins::array_iter_proto(self);
        let map_iter_proto = crate::builtins::map_iter_proto(self);
        let set_iter_proto = crate::builtins::set_iter_proto(self);
        let str_iter_proto = crate::builtins::string_iter_proto(self);

        for p in [
            self.cur_realm.object_proto,
            self.cur_realm.array_proto,
            self.cur_realm.map_proto,
            self.cur_realm.set_proto,
            self.cur_realm.string_proto,
            iter_proto,
            arr_iter_proto,
            map_iter_proto,
            set_iter_proto,
            str_iter_proto,
        ]
        .into_iter()
        .flatten()
        {
            self.heap.mark_iter_watched(p);
        }

        let Some(sym_iter) = self.wk.symbol_iterator else {
            self.cur_realm.iteration_intact = Self::ITER_GUARD_INIT;
            return;
        };
        let Some(ip) = iter_proto else {
            self.cur_realm.iteration_intact = Self::ITER_GUARD_INIT;
            return;
        };
        let base_next_clean = self
            .heap
            .get_own_property_key(ip, self.wk.next, &self.shapes)
            .is_none();
        let base_ret_clean = self
            .heap
            .get_own_property_key(ip, self.wk.ret, &self.shapes)
            .is_none()
            && self.cur_realm.object_proto.is_none_or(|op| {
                self.heap
                    .get_own_property_key(op, self.wk.ret, &self.shapes)
                    .is_none()
            });

        let sub_proto_clean = |sub: Option<Handle>| -> bool {
            let Some(sp) = sub else {
                return false;
            };
            self.heap.obj(sp).is_some_and(|o| o.proto() == Some(ip))
                && self
                    .heap
                    .get_own_property_key(sp, self.wk.ret, &self.shapes)
                    .is_none()
                && self
                    .heap
                    .get_own_property_key(sp, self.wk.next, &self.shapes)
                    .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::iter_next_method))
        };

        let mut bits = Self::ITER_GUARD_INIT;
        if base_next_clean && base_ret_clean {
            if sub_proto_clean(arr_iter_proto)
                && self.cur_realm.array_proto.is_some_and(|ap| {
                    self.heap
                        .get_own_property_key(ap, sym_iter, &self.shapes)
                        .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::arr_values))
                })
            {
                bits |= Self::ITER_INTACT_ARRAY;
            }
            if map_iter_proto.is_some_and(|sp| {
                self.heap.obj(sp).is_some_and(|o| o.proto() == Some(ip))
                    && self
                        .heap
                        .get_own_property_key(sp, self.wk.ret, &self.shapes)
                        .is_none()
                    && self
                        .heap
                        .get_own_property_key(sp, self.wk.next, &self.shapes)
                        .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::map_iter_next))
            }) && self.cur_realm.map_proto.is_some_and(|mp| {
                let sym_ok = self
                    .heap
                    .get_own_property_key(mp, sym_iter, &self.shapes)
                    .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::map_entries));
                let entries_ok = self
                    .heap
                    .get_own_property(mp, "entries", &self.shapes)
                    .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::map_entries));
                sym_ok && entries_ok
            }) {
                bits |= Self::ITER_INTACT_MAP;
            }
            if set_iter_proto.is_some_and(|sp| {
                self.heap.obj(sp).is_some_and(|o| o.proto() == Some(ip))
                    && self
                        .heap
                        .get_own_property_key(sp, self.wk.ret, &self.shapes)
                        .is_none()
                    && self
                        .heap
                        .get_own_property_key(sp, self.wk.next, &self.shapes)
                        .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::set_iter_next))
            }) && self.cur_realm.set_proto.is_some_and(|sp| {
                let sym_ok = self
                    .heap
                    .get_own_property_key(sp, sym_iter, &self.shapes)
                    .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::set_values));
                let values_ok = self
                    .heap
                    .get_own_property_key(sp, self.wk.values, &self.shapes)
                    .is_some_and(|v| self.is_builtin_fn_addr(v, crate::builtins::set_values));
                sym_ok && values_ok
            }) {
                bits |= Self::ITER_INTACT_SET;
            }
            if sub_proto_clean(str_iter_proto)
                && self.cur_realm.string_proto.is_some_and(|stp| {
                    self.heap
                        .get_own_property_key(stp, sym_iter, &self.shapes)
                        .is_some_and(|v| {
                            self.is_builtin_fn_addr(v, crate::builtins::string_symbol_iterator)
                        })
                })
            {
                bits |= Self::ITER_INTACT_STRING;
            }
        }
        self.cur_realm.iteration_intact = bits;
    }

    /// Registers an array iterator in the direct-mapped fast cursor table at `index`.
    #[inline]
    pub(crate) fn record_fast_array_iter_at(
        &mut self,
        iter_h: Handle,
        array_h: Handle,
        index: u32,
    ) {
        let slot = (iter_h.index() as usize) & (crate::heap::FAST_ARRAY_ITER_SLOTS - 1);
        let prev = self.cur_realm.fast_array_iters[slot];
        if prev.iter_bits != 0 {
            self.write_back_fast_array_iter(prev);
        }
        self.cur_realm.fast_array_iters[slot] = crate::heap::FastArrayIter {
            iter_bits: JsValue::from_handle(iter_h).to_bits(),
            array_bits: JsValue::from_handle(array_h).to_bits(),
            index,
            _pad: 0,
        };
    }

    /// Registers an array iterator in the direct-mapped fast cursor table.
    #[inline]
    pub(crate) fn record_fast_array_iter(&mut self, iter_h: Handle, array_h: Handle) {
        self.record_fast_array_iter_at(iter_h, array_h, 0);
    }

    #[inline]
    fn write_back_fast_array_iter(&mut self, entry: crate::heap::FastArrayIter) {
        if let Some(prev_h) = JsValue::from_bits(entry.iter_bits).as_handle()
            && prev_h.kind() == HeapKind::Iterator
            && let Some(it) = self.heap.iterator_mut(prev_h)
            && let crate::heap::IteratorSource::Array { index, .. } = &mut it.source
        {
            *index = entry.index as usize;
        }
    }

    /// Flushes any cached fast cursor for `iter_h` back to its `JsIterator` and clears the slot.
    #[inline]
    pub(crate) fn sync_fast_array_iter(&mut self, iter_h: Handle) {
        let slot = (iter_h.index() as usize) & (crate::heap::FAST_ARRAY_ITER_SLOTS - 1);
        let entry = self.cur_realm.fast_array_iters[slot];
        let want = JsValue::from_handle(iter_h).to_bits();
        if entry.iter_bits == want {
            self.cur_realm.fast_array_iters[slot] = crate::heap::FastArrayIter::default();
            self.write_back_fast_array_iter(entry);
        }
    }

    /// Flushes and clears all cached fast array iterator cursors (called before GC).
    #[inline]
    pub(crate) fn sync_and_clear_fast_array_iters(&mut self) {
        for slot in 0..crate::heap::FAST_ARRAY_ITER_SLOTS {
            let entry = self.cur_realm.fast_array_iters[slot];
            if entry.iter_bits != 0 {
                self.cur_realm.fast_array_iters[slot] = crate::heap::FastArrayIter::default();
                self.write_back_fast_array_iter(entry);
            }
        }
    }

    /// Returns raw pointer and length for `proto_global_ic[proto_id]`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn global_ic_raw(&self, proto_id: u32) -> (*const crate::ic::GlobalIcSlot, usize) {
        match self.proto_global_ic.get(proto_id as usize) {
            Some(row) if !row.is_empty() => (row.as_ptr(), row.len()),
            _ => (std::ptr::null(), 0),
        }
    }

    /// Returns raw mutable pointer and length for the active realm's `global_lex_cells`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn global_lex_raw(&mut self) -> (*mut crate::ic::GlobalLexCell, u32) {
        match self
            .global_lex_tables
            .get_mut(self.current_realm.index as usize)
        {
            Some(table) if !table.cells.is_empty() => {
                (table.cells.as_mut_ptr(), table.cells.len() as u32)
            }
            _ => (std::ptr::null_mut(), 0),
        }
    }

    /// Refreshes `JitContext::global_lex_ptr` and `global_lex_len` if `jit_ctx` is initialized.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn sync_jit_ctx_global_lex(&mut self) {
        if self.jit_ctx.is_none() {
            return;
        }
        let (ptr, len) = self.global_lex_raw();
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.global_lex_ptr = ptr;
            ctx.global_lex_len = len;
        }
    }

    /// Refreshes `JitContext`'s cached shape enum key array table and `for..in` proto cleanliness flag.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn sync_jit_ctx_for_in_cache(&mut self) {
        if self.jit_ctx.is_none() {
            return;
        }
        let ptr = self.shape_enum_arrays.as_ptr();
        let len = self.shape_enum_arrays.len();
        let obj_proto = self.object_proto();
        let object_proto_idx = obj_proto.map_or(0, Handle::index);
        let for_in_proto_clean = u32::from(self.proto_chain_has_no_enum_keys(obj_proto));
        if let Some(ctx) = self.jit_ctx.as_deref_mut() {
            ctx.shape_enum_arrays_ptr = ptr;
            ctx.shape_enum_arrays_len = len;
            ctx.object_proto_idx = object_proto_idx;
            ctx.for_in_proto_clean = for_in_proto_clean;
        }
    }

    /// Clears all cached shape enum key arrays in O(populated) and syncs `jit_ctx`.
    pub(crate) fn clear_shape_enum_arrays(&mut self) {
        for idx in self.shape_enum_array_indices.drain(..) {
            if let Some(slot) = self.shape_enum_arrays.get_mut(idx as usize) {
                *slot = 0;
            }
        }
        #[cfg(feature = "jit")]
        self.sync_jit_ctx_for_in_cache();
    }

    /// Allocates (or resets on re-declaration) a `GlobalLexCell` slot for `name` in the active realm.
    pub(crate) fn alloc_global_lex_slot(&mut self, name: &str, is_const: bool) -> u32 {
        let ridx = self.current_realm.index as usize;
        if self.global_lex_tables.len() <= ridx {
            self.global_lex_tables
                .resize_with(ridx + 1, GlobalLexTable::default);
        }
        let table = &mut self.global_lex_tables[ridx];
        let slot = if let Some(&existing) = table.slots.get(name) {
            if let Some(cell) = table.cells.get_mut(existing as usize) {
                cell.value_bits = JsValue::undefined().to_bits();
                cell.initialized = 0;
                cell.is_const = u8::from(is_const);
            }
            existing
        } else {
            let slot = table.cells.len() as u32;
            table.cells.push(crate::ic::GlobalLexCell {
                value_bits: JsValue::undefined().to_bits(),
                initialized: 0,
                is_const: u8::from(is_const),
                _pad: [0; 6],
            });
            table.slots.insert(name.to_owned(), slot);
            slot
        };
        self.bump_global_struct_epoch();
        #[cfg(feature = "jit")]
        self.sync_jit_ctx_global_lex();
        slot
    }

    /// Removes `name` from the active realm's `global_lex_tables` slot map (leaving the cell dense).
    #[inline]
    pub(crate) fn remove_global_lex_slot(&mut self, name: &str) {
        if let Some(table) = self
            .global_lex_tables
            .get_mut(self.current_realm.index as usize)
            && let Some(slot) = table.slots.remove(name)
            && let Some(cell) = table.cells.get_mut(slot as usize)
        {
            cell.value_bits = JsValue::undefined().to_bits();
            cell.initialized = 0;
            cell.is_const = 0;
        }
    }

    /// Looks up `(slot_idx, is_const)` for a script-level lexical global in the active realm.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn lookup_global_lex_slot(&self, name: &str) -> Option<(u32, bool)> {
        let table = self
            .global_lex_tables
            .get(self.current_realm.index as usize)?;
        let &slot = table.slots.get(name)?;
        let cell = table.cells.get(slot as usize)?;
        Some((slot, cell.is_const != 0))
    }

    /// Records `val` as the active thrown exception and returns an [`EcmaError::Thrown`]
    /// preserving `.name` and `.message` for JS `catch` blocks.
    pub fn throw_value(&mut self, val: JsValue) -> EcmaError {
        self.pending_exception = Some(val);
        self.pending_error_frames = PendingErrorFrames::None;
        EcmaError::Thrown(
            crate::builtins::format_error_object(self, val)
                .unwrap_or_else(|| self.format_value(val)),
        )
    }

    /// Captures stack frames at the throw site before any frame is popped.
    #[inline]
    pub(crate) fn record_error_frames_if_needed(&mut self, err: &EcmaError) {
        if self.pending_exception.is_some()
            || !matches!(self.pending_error_frames, PendingErrorFrames::None)
            || matches!(
                err,
                EcmaError::OutOfMemory | EcmaError::Timeout | EcmaError::FuelExhausted
            )
        {
            return;
        }
        self.pending_error_frames =
            PendingErrorFrames::Captured(crate::builtins::capture_stack_frames_now(self));
    }

    /// Consumes throw-site frames if they were captured before unwinding.
    #[inline]
    pub(crate) fn take_pending_error_frames(
        &mut self,
    ) -> Option<Option<crate::builtins::CapturedFrames>> {
        match std::mem::take(&mut self.pending_error_frames) {
            PendingErrorFrames::None => None,
            PendingErrorFrames::Captured(opt) => Some(opt),
        }
    }

    /// Returns the cached `Object.prototype` handle for this VM.
    pub fn object_proto(&self) -> Option<Handle> {
        self.cur_realm.object_proto
    }

    /// Returns the cached `Array.prototype` handle for this VM.
    pub fn array_proto(&self) -> Option<Handle> {
        self.cur_realm.array_proto
    }

    /// Reads property `key` from `receiver` through prototype chains, getters, and proxies.
    pub fn get_property(&mut self, receiver: JsValue, key: &str) -> EcmaResult<JsValue> {
        self.get_prop_ic(receiver, key, u32::MAX, 0)
    }

    /// Writes property `key` on `receiver` through setters, descriptors, and proxies.
    pub fn set_property(&mut self, receiver: JsValue, key: &str, value: JsValue) -> EcmaResult<()> {
        self.set_prop_ic(receiver, key, value, u32::MAX, 0)
    }

    /// Sets the function that builds the script object for an [`EcmaError::Host`].
    ///
    /// Without a factory, script catches an `Error` whose `name` is the host error name.
    pub fn set_host_error_factory(&mut self, factory: HostErrorFactory) {
        self.set_host_state(HostErrorFactoryState(factory));
    }

    /// Converts `err` to the value that a script `catch` clause receives, and clears it.
    ///
    /// Embedders use this to reject a promise with an error that a native call returned.
    pub fn take_error_value(&mut self, err: &EcmaError) -> EcmaResult<JsValue> {
        self.error_to_js_value(err)
    }

    pub(crate) fn host_error_to_js_value(
        &mut self,
        name: &str,
        message: &str,
    ) -> EcmaResult<JsValue> {
        match self.host_state::<HostErrorFactoryState>().map(|s| s.0) {
            Some(factory) => {
                self.pending_error_frames = PendingErrorFrames::None;
                factory(self, name, message)
            }
            None => crate::builtins::alloc_error_object_from_vm_error(self, name, message),
        }
    }

    /// Stores opaque embedder host state of type `T` on this VM.
    pub fn set_host_state<T: 'static>(&mut self, data: T) {
        self.host_states
            .insert(std::any::TypeId::of::<T>(), Box::new(data));
    }

    /// Borrows opaque embedder host state of type `T` from this VM.
    pub fn host_state<T: 'static>(&self) -> Option<&T> {
        self.host_states
            .get(&std::any::TypeId::of::<T>())
            .and_then(|b| b.downcast_ref::<T>())
    }

    /// Mutably borrows opaque embedder host state of type `T` from this VM.
    pub fn host_state_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.host_states
            .get_mut(&std::any::TypeId::of::<T>())
            .and_then(|b| b.downcast_mut::<T>())
    }

    /// Allocates a `this`-receiving host method callable and returns its [`JsValue`].
    pub fn alloc_host_method(&mut self, f: HostMethodFn) -> EcmaResult<JsValue> {
        let id = self.alloc_native(NativeCallable::HostMethod(std::rc::Rc::from(f)))?;
        let handle = self.heap.alloc(HeapObject::NativeFn(id))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates a `this`-receiving host method callable with extra GC roots kept alive as long
    /// as the returned callable remains reachable.
    pub fn alloc_host_method_rooted(
        &mut self,
        f: HostMethodFn,
        roots: &[JsValue],
    ) -> EcmaResult<JsValue> {
        let id = self.alloc_native(NativeCallable::HostMethod(std::rc::Rc::from(f)))?;
        let handle = self
            .heap
            .alloc_native_fn_rooted(id, roots.to_vec().into_boxed_slice())?;
        Ok(JsValue::from_handle(handle))
    }

    /// Allocates a re-entrancy-safe stateless `this`-receiving native method.
    pub fn alloc_stateless_method(
        &mut self,
        f: fn(&mut Vm, JsValue, &[JsValue]) -> EcmaResult<JsValue>,
    ) -> EcmaResult<JsValue> {
        self.alloc_builtin(f)
    }

    /// Resolves `obj` to its backing property bag (`native_props` for `NativeFn`,
    /// `f.props` for JS `Function`, or `obj` itself for ordinary objects).
    pub(crate) fn resolve_prop_target(&mut self, obj: Handle) -> EcmaResult<Handle> {
        match obj.kind() {
            crate::value::HeapKind::NativeFn => {
                let Some(id) = self.heap.native_fn(obj) else {
                    return Ok(obj);
                };
                let nid = id.0;
                if let Some(bag) = self.native_props.get(&nid).copied() {
                    return Ok(bag);
                }
                let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                self.native_props.insert(nid, bag);
                self.mark_native_prop_dirty(nid);
                if self.heap.is_prototype_cell(obj) {
                    self.heap.mark_as_prototype(bag);
                    self.invalidate_proto(obj);
                }
                Ok(bag)
            }
            crate::value::HeapKind::Function => {
                let existing = match self.heap.func(obj) {
                    Some(f) => f.props(),
                    _ => return Ok(obj),
                };
                if let Some(bag) = existing {
                    return Ok(bag);
                }
                let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                if let Some(mut f) = self.heap.func_mut(obj) {
                    f.set_props(Some(bag));
                }
                if self.heap.is_prototype_cell(obj) {
                    self.heap.mark_as_prototype(bag);
                    self.invalidate_proto(obj);
                }
                Ok(bag)
            }
            crate::value::HeapKind::Array
            | crate::value::HeapKind::RegExp
            | crate::value::HeapKind::TypedArray
            | crate::value::HeapKind::Map
            | crate::value::HeapKind::Set
            | crate::value::HeapKind::WeakMap
            | crate::value::HeapKind::WeakSet
            | crate::value::HeapKind::ArrayBuffer
            | crate::value::HeapKind::SharedArrayBuffer
            | crate::value::HeapKind::DataView
            | crate::value::HeapKind::WeakRef
            | crate::value::HeapKind::FinalizationRegistry
            | crate::value::HeapKind::Promise
            | crate::value::HeapKind::Generator
            | crate::value::HeapKind::Iterator => {
                if let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&obj).copied() {
                    return Ok(bag);
                }
                if let Some(RegExpMatchMeta {
                    index,
                    input,
                    groups,
                }) = self.take_regexp_match(obj)
                {
                    let shape = self.regexp_match_bag_shape()?;
                    let index_val = i32::try_from(index)
                        .map(JsValue::from_int)
                        .unwrap_or_else(|_| JsValue::from_f64(f64::from(index)));
                    let saved = self.save_roots();
                    self.push_root(input);
                    self.push_root(groups);
                    let bag = self.heap.alloc_object_with_inline_3(
                        self.cur_realm.object_proto,
                        shape,
                        [index_val, input, groups],
                    );
                    self.restore_roots(saved);
                    let bag = bag?;
                    self.insert_array_prop_bag(obj, bag);
                    return Ok(bag);
                }
                let bag = self.heap.alloc_object(self.cur_realm.object_proto)?;
                self.insert_array_prop_bag(obj, bag);
                Ok(bag)
            }
            _ => Ok(obj),
        }
    }

    /// Inserts `bag` into `self.array_props`, updates `array_props_len`, fires the write barrier,
    /// and marks array cells `FAST_META_SLOW` so JIT fast paths fall back to the slow path.
    #[inline]
    pub(crate) fn insert_array_prop_bag(&mut self, obj: Handle, bag: Handle) {
        self.array_props.insert(obj, ArrayPropBag::Obj(bag));
        self.array_props_len = self.array_props.len() as u64;
        if obj.kind() == crate::value::HeapKind::RegExp {
            self.has_regexp_own_props = true;
        } else if obj.kind() == crate::value::HeapKind::Array {
            self.heap.mark_array_slow(obj);
        } else if matches!(
            obj.kind(),
            crate::value::HeapKind::Map | crate::value::HeapKind::Set
        ) {
            self.heap.mark_collection_slow(obj);
        }
        self.heap.write_barrier(obj.index() as usize);
    }

    /// Returns `true` if `bag` has no own properties and retains default extensibility flags.
    #[inline]
    pub(crate) fn array_bag_is_empty(&self, bag: Handle) -> bool {
        let Some(o) = self.heap.obj(bag) else {
            return false;
        };
        if o.frozen() || !o.extensible() {
            return false;
        }
        if let Some(dict) = o.dict() {
            dict.is_empty()
        } else {
            self.shapes.keys(o.shape()).is_empty()
        }
    }

    /// Removes `obj` from `self.array_props`, updates `array_props_len`, and restores
    /// array fast meta so JIT fast paths re-activate.
    #[inline]
    pub(crate) fn remove_array_prop_bag(&mut self, obj: Handle) {
        if self.array_props.remove(&obj).is_some() {
            self.array_props_len = self.array_props.len() as u64;
            match obj.kind() {
                crate::value::HeapKind::Array => {
                    let default = self.cur_realm.array_proto;
                    if self.effective_builtin_proto(obj, default) == default {
                        self.heap.mark_array_fast(obj);
                    }
                }
                crate::value::HeapKind::Map => {
                    let default = self.cur_realm.map_proto;
                    if self.effective_builtin_proto(obj, default) == default {
                        self.heap.mark_collection_fast(obj);
                    }
                }
                crate::value::HeapKind::Set => {
                    let default = self.cur_realm.set_proto;
                    if self.effective_builtin_proto(obj, default) == default {
                        self.heap.mark_collection_fast(obj);
                    }
                }
                _ => {}
            }
        }
    }

    /// Attaches a `this`-receiving host method onto an object, function, or prototype.
    pub fn register_host_method(
        &mut self,
        target: Handle,
        name: &str,
        f: HostMethodFn,
    ) -> EcmaResult<()> {
        let val = self.alloc_host_method(f)?;
        let bag = self.resolve_prop_target(target)?;
        let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
        Ok(())
    }

    /// Sets the embedder internal slot for `obj`.
    pub fn set_embedder_slot(&mut self, obj: Handle, val: u64) {
        self.heap.set_embedder_slot(obj.index(), val);
    }

    /// Reads the embedder internal slot for `obj`, returning `0` if unset.
    pub fn get_embedder_slot(&self, obj: Handle) -> u64 {
        self.heap.get_embedder_slot(obj.index())
    }

    /// Allocates a V8-style fast-path host method paired with its `slow` fallback closure.
    ///
    /// # Safety
    /// - `fast.func` must uphold the [`FastHostFn`] contract and must not trigger GC, mutate
    ///   JS objects, or hold references into `embedder_slots` beyond the call.
    /// - `fast.user_data` must remain valid for the lifetime of this [`Vm`] until
    ///   `fast.user_data_drop` (if `Some`) is invoked once on drop.
    #[allow(unsafe_code)]
    pub unsafe fn alloc_host_method_fast(
        &mut self,
        slow: HostMethodFn,
        fast: FastHostSpec,
    ) -> EcmaResult<JsValue> {
        let fast_id = u32::try_from(self.fast_hosts.len()).map_err(|_| EcmaError::OutOfMemory)?;
        let fallback_native_id = self.alloc_native(NativeCallable::HostMethodFast {
            f: std::rc::Rc::from(slow),
            fast_id,
        })?;
        self.fast_hosts.push(fast);
        let handle = self.heap.alloc(HeapObject::NativeFn(fallback_native_id))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Attaches a V8-style fast-path host method onto an object, function, or prototype.
    ///
    /// # Safety
    /// Same safety requirements as [`Self::alloc_host_method_fast`].
    #[allow(unsafe_code)]
    pub unsafe fn register_host_method_fast(
        &mut self,
        target: Handle,
        name: &str,
        slow: HostMethodFn,
        fast: FastHostSpec,
    ) -> EcmaResult<()> {
        // SAFETY: Caller upholds `alloc_host_method_fast`'s contract.
        #[allow(unsafe_code)]
        let val = unsafe { self.alloc_host_method_fast(slow, fast)? };
        let bag = self.resolve_prop_target(target)?;
        let _ = self.heap.set_property(bag, name, val, &mut self.shapes)?;
        Ok(())
    }

    /// Allocates a V8-style fast-path host getter paired with its `slow` fallback closure.
    ///
    /// # Safety
    /// - `fast.func` must uphold the [`FastGetterFn`] contract and must not trigger GC, mutate
    ///   JS objects, or hold references into `embedder_slots` beyond the call.
    /// - `fast.user_data` must remain valid for the lifetime of this [`Vm`] until
    ///   `fast.user_data_drop` (if `Some`) is invoked once on drop.
    #[allow(unsafe_code)]
    pub unsafe fn alloc_host_getter_fast(
        &mut self,
        slow: HostMethodFn,
        fast: FastGetterSpec,
    ) -> EcmaResult<JsValue> {
        let fast_getter_id =
            u32::try_from(self.fast_getters.len()).map_err(|_| EcmaError::OutOfMemory)?;
        let native_id = self.alloc_native(NativeCallable::HostGetterFast {
            f: std::rc::Rc::from(slow),
            fast_getter_id,
        })?;
        self.fast_getters.push(fast);
        let handle = self.heap.alloc(HeapObject::NativeFn(native_id))?;
        Ok(JsValue::from_handle(handle))
    }

    /// Creates a native host constructor paired with a fresh `.prototype` object.
    ///
    /// Returns `(constructor_handle, prototype_handle)`.
    pub fn create_constructor(&mut self, ctor: HostMethodFn) -> EcmaResult<(Handle, Handle)> {
        let prototype = self.heap.alloc_object(self.cur_realm.object_proto)?;
        let id = self.alloc_native(NativeCallable::HostCtor {
            ctor: std::rc::Rc::from(ctor),
            prototype,
        })?;
        let ctor_handle = self.heap.alloc(HeapObject::NativeFn(id))?;
        Ok((ctor_handle, prototype))
    }

    /// Creates a native host constructor, binds it to `name` in globals, and
    /// returns its `.prototype` handle for attaching instance methods.
    pub fn register_constructor(&mut self, name: &str, ctor: HostMethodFn) -> EcmaResult<Handle> {
        let (ctor_handle, prototype) = self.create_constructor(ctor)?;
        self.cur_realm
            .globals
            .insert(name.to_owned(), JsValue::from_handle(ctor_handle));
        self.bump_global_epoch();
        Ok(prototype)
    }

    /// Defines a data property with explicit attributes on `obj` (or its static bag if callable).
    pub fn define_property(
        &mut self,
        obj: Handle,
        key: &str,
        value: JsValue,
        attrs: PropertyAttributes,
    ) -> EcmaResult<()> {
        let bag = self.resolve_prop_target(obj)?;
        let _ = self.heap.define_property(
            bag,
            key,
            value,
            PropertyDescriptor::data(attrs),
            &mut self.shapes,
        )?;
        let cache = self.array_species_cache.get();
        if Some(obj) == self.cur_realm.array_proto
            || Some(obj) == self.cur_realm.object_proto
            || Some(bag) == cache.ctor_bag
            || Some(obj) == cache.orig_ctor
        {
            self.array_species_cell.bump();
        }
        Ok(())
    }

    /// Defines an accessor property (getter and/or setter) on `obj` (or its static bag if callable).
    pub fn define_accessor(
        &mut self,
        obj: Handle,
        key: &str,
        getter: Option<JsValue>,
        setter: Option<JsValue>,
        attrs: PropertyAttributes,
    ) -> EcmaResult<()> {
        let bag = self.resolve_prop_target(obj)?;
        let _ = self.heap.define_property(
            bag,
            key,
            JsValue::undefined(),
            PropertyDescriptor::accessor(getter, setter, attrs),
            &mut self.shapes,
        )?;
        let cache = self.array_species_cache.get();
        if Some(obj) == self.cur_realm.array_proto
            || Some(obj) == self.cur_realm.object_proto
            || Some(bag) == cache.ctor_bag
            || Some(obj) == cache.orig_ctor
        {
            self.array_species_cell.bump();
        }
        if self.heap.is_prototype_cell(obj) || self.heap.is_prototype_cell(bag) {
            self.on_proto_mutated(obj);
        }
        Ok(())
    }

    /// Attaches opaque Rust [`HostData`] to an ordinary object.
    pub fn set_host_data(&mut self, obj: Handle, data: Box<dyn HostData>) -> EcmaResult<()> {
        self.heap.set_host_data(obj, data)
    }

    /// Returns a typed shared reference to the [`HostData`] attached to `obj`.
    pub fn host_data<T: HostData>(&self, obj: Handle) -> Option<&T> {
        self.heap.host_data::<T>(obj)
    }

    /// Returns a typed mutable reference to the [`HostData`] attached to `obj`.
    pub fn host_data_mut<T: HostData>(&mut self, obj: Handle) -> Option<&mut T> {
        self.heap.host_data_mut::<T>(obj)
    }

    /// Attaches a [`HostCollection`] to an ordinary object while keeping it in
    /// normal shape mode so non-overridden own and prototype inline caches stay fast.
    pub fn set_host_collection(
        &mut self,
        obj: Handle,
        coll: std::rc::Rc<dyn HostCollection>,
    ) -> EcmaResult<()> {
        self.heap.set_host_collection(obj, coll)
    }

    /// Returns a cloned [`Rc`](std::rc::Rc) handle to the [`HostCollection`] attached to `obj`.
    #[inline]
    pub fn host_collection_rc(&self, obj: Handle) -> Option<std::rc::Rc<dyn HostCollection>> {
        self.heap.host_collection_rc(obj)
    }

    /// Enqueues a standalone callback onto the FIFO microtask queue.
    pub fn enqueue_microtask(&mut self, callback: JsValue) {
        self.microtasks.push_back(Microtask::RunCallback(callback));
    }

    /// Returns a cloneable, `Send + Sync` handle for requesting stops from another thread.
    #[inline]
    pub fn stop_handle(&self) -> StopHandle {
        StopHandle {
            state: std::sync::Arc::clone(&self.stop_word),
        }
    }

    /// Advances to a fresh turn identifier, clears any pending stop bit, and returns the new turn.
    ///
    /// Pass the returned turn to [`StopHandle::request_stop`] so a late timer from an
    /// earlier turn cannot interrupt a newer turn.
    #[inline]
    pub fn begin_turn(&mut self) -> u64 {
        let next = self.next_stop_turn();
        self.stop_word
            .store(next << 1, std::sync::atomic::Ordering::Release);
        next
    }

    /// Ends the current turn by advancing the turn identifier and clearing any pending stop bit.
    ///
    /// Subsequent [`StopHandle::request_stop`] calls carrying the old turn number do nothing.
    #[inline]
    pub fn end_turn(&mut self) {
        let _ = self.begin_turn();
    }

    /// Returns the active turn identifier.
    #[inline]
    pub fn current_turn(&self) -> u64 {
        self.stop_turn
    }

    /// Advances `stop_turn` modulo `2^63`, skipping `0`.
    #[inline]
    fn next_stop_turn(&mut self) -> u64 {
        let mut next = self.stop_turn.wrapping_add(1) & ((1u64 << 63) - 1);
        if next == 0 {
            next = 1;
        }
        self.stop_turn = next;
        next
    }

    /// Clears a triggered stop signal after returning [`EcmaError::Timeout`] from a top-level call.
    ///
    /// Advances the turn so any late request for the stopped turn also has no effect.
    #[inline]
    pub(crate) fn acknowledge_stop(&mut self) {
        let _ = self.begin_turn();
    }

    /// Returns a raw pointer to the shared stop word (`u64` layout identical to `AtomicU64`).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn stop_word_ptr(&self) -> *const u64 {
        self.stop_word.as_ptr().cast_const()
    }

    /// Returns `true` if the cooperative stop bit is set on the active turn.
    #[inline]
    pub(crate) fn is_stop_requested(&self) -> bool {
        (self.stop_word.load(std::sync::atomic::Ordering::Relaxed) & 1) != 0
    }

    /// Checks the cooperative stop signal, returning [`EcmaError::Timeout`] if requested.
    #[inline]
    pub(crate) fn check_stop_signal(&self) -> EcmaResult<()> {
        if self.is_stop_requested() {
            return Err(EcmaError::Timeout);
        }
        Ok(())
    }

    /// Decrements fuel by 1, returning [`EcmaError::FuelExhausted`] when depleted.
    #[inline]
    pub(crate) fn consume_fuel(&mut self) -> EcmaResult<()> {
        if self.fuel == 0 {
            return Err(EcmaError::FuelExhausted);
        }
        self.fuel -= 1;
        Ok(())
    }

    /// Updates `max_call_depth`.
    ///
    /// While compiled JIT code is active (`jit_ctx_depth > 0`), the frame buffer is never
    /// reallocated, so the effective limit is capped at its reserved capacity.
    #[allow(dead_code)]
    pub fn set_max_call_depth(&mut self, new_limit: usize) {
        let limit = new_limit.clamp(1, crate::vm::frame::MAX_FRAME_STACK);
        #[cfg(feature = "jit")]
        let jit_active = self.jit_ctx_depth > 0;
        #[cfg(not(feature = "jit"))]
        let jit_active = false;
        if !jit_active {
            self.frames.reserve_idle(limit);
        }
        self.max_call_depth = limit.min(self.frames.reserved_capacity());
    }

    /// Extends the initialized prefix of `reg_stack` to at least `needed` slots.
    ///
    /// `reg_stack` is reserved once for `MAX_REG_STACK` slots at VM creation, so this never
    /// reallocates. Returns `false` if `needed` exceeds the reserved capacity.
    #[inline]
    pub(crate) fn grow_reg_stack(&mut self, needed: usize) -> bool {
        if needed <= self.reg_stack.len() {
            return true;
        }
        if needed > self.reg_stack.capacity() {
            return false;
        }
        let old_ptr = self.reg_stack.as_ptr();
        self.reg_stack.resize(needed, JsValue::undefined());
        debug_assert_eq!(
            old_ptr,
            self.reg_stack.as_ptr(),
            "Vm::reg_stack must never reallocate"
        );
        true
    }

    /// Ensures `reg_stack` has initialized headroom for direct native-to-native JIT frames.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn ensure_jit_reg_headroom(&mut self) {
        let target = self
            .reg_top
            .saturating_add(4096)
            .min(MAX_REG_STACK)
            .min(self.reg_stack.capacity());
        if self.reg_stack.len() < target {
            let _ = self.grow_reg_stack(target);
        }
    }

    /// Synchronizes `jit_direct_targets[proto_id]` with `jit_table[proto_id]` and `protos[proto_id]`.
    #[cfg(feature = "jit")]
    pub(crate) fn update_direct_call_target(&mut self, proto_id: u32) {
        use crate::jit::runtime::DirectCallTarget;
        self.invalidate_jit_code_ranges();
        let idx = proto_id as usize;
        if self.jit_direct_targets.len() <= idx {
            self.jit_direct_targets
                .resize_with(idx + 1, DirectCallTarget::default);
        }
        let Some(prev_runs) = self.jit_direct_targets.get(idx).map(|s| s.runs) else {
            return;
        };
        let Some(proto) = self.protos.get(idx) else {
            if let Some(slot) = self.jit_direct_targets.get_mut(idx) {
                *slot = DirectCallTarget::default();
            }
            return;
        };
        // A direct call pushes a plain `FRAME_JIT` record: no `arguments` object,
        // no suspension, and no `with` scope state. `try`-only callees are allowed
        // because the direct-call return path releases pooled `FrameExtras` when
        // attached. Class constructors leave `fn_ptr` null so calling without `new`
        // still throws, while non-derived non-baseline constructors populate
        // `construct_fn_ptr`. Arrows that capture `this` never carry `FN_FLAG_DIRECT`,
        // so the caller guard rejects them.
        let has_try_or_with = (proto.call_flags & crate::bytecode::CALL_FLAG_HAS_TRY_OR_WITH) != 0;
        let has_with = has_try_or_with
            && proto.code.iter().any(|op| {
                matches!(
                    op,
                    crate::bytecode::OpCode::PushWith { .. } | crate::bytecode::OpCode::PopWith
                )
            });
        let has_new_target = (proto.call_flags & crate::bytecode::CALL_FLAG_USES_NEW_TARGET) != 0;
        let has_super_call = (proto.call_flags & crate::bytecode::CALL_FLAG_USES_SUPER_CALL) != 0;
        let base_eligible =
            !proto.is_generator && !proto.is_async && proto.arguments_reg.is_none() && !has_with;
        let is_large_fn = proto.code.len() > 512 || proto.reg_count > 64;
        // Publish all eligible Baseline targets to DirectCallTarget so compiled callers
        // avoid `no_direct_target` exits; `flush_direct_call_runs` folds direct-call runs
        // into `fast_execs` and triggers Tier-2 promotion when ready.
        let baseline_direct_ok = !proto.has_loop || self.hot_threshold >= 10_000_000;
        let jit_entry = if base_eligible {
            self.jit_table
                .get(idx)
                .and_then(Option::as_ref)
                .filter(|e| {
                    !e.disabled
                        && (e.optimized || !is_large_fn)
                        && (e.tier != JitCodeTier::Baseline || baseline_direct_ok)
                })
        } else {
            None
        };
        let entry_ptr = jit_entry
            .and_then(|e| e.compiled.as_ref())
            .map_or(std::ptr::null(), |c| c.entry_ptr());
        let fn_ptr = if !proto.is_class_ctor {
            entry_ptr
        } else {
            std::ptr::null()
        };
        let fast_fn_ptr = if !proto.is_class_ctor {
            jit_entry
                .and_then(|e| e.compiled.as_ref())
                .map_or(std::ptr::null(), |c| c.fast_fn_ptr())
        } else {
            std::ptr::null()
        };
        let construct_fn_ptr = if !proto.is_arrow && !has_new_target {
            entry_ptr
        } else {
            std::ptr::null()
        };
        let (global_ics_ptr, global_ics_len) = self
            .proto_global_ic
            .get(idx)
            .map_or((std::ptr::null(), 0), |v| (v.as_ptr(), v.len()));
        let reg_count = u32::from(proto.reg_count);
        let param_count = u32::from(proto.param_count);
        let is_strict = u32::from(proto.is_strict || proto.is_arrow);
        let is_baseline = jit_entry.is_some_and(|e| e.tier == JitCodeTier::Baseline);
        let unescaped_args = (proto.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0;
        let has_rest = u32::from(proto.has_rest)
            | if unescaped_args {
                crate::jit::runtime::DT_FLAG_UNESCAPED_ARGS
            } else {
                0
            }
            | if is_baseline {
                crate::jit::runtime::DT_FLAG_IS_BASELINE
            } else {
                0
            }
            | if !is_baseline
                && !unescaped_args
                && !proto.has_rest
                && jit_entry.is_some_and(|e| {
                    e.compiled.as_ref().is_some_and(|c| {
                        c.used_opt()
                            || (e.optimized && proto.reg_count <= 64 && proto.code.len() <= 512)
                    })
                })
            {
                crate::jit::runtime::DT_FLAG_SKIP_LOCAL_INIT
            } else {
                0
            };
        let run_limit = if let Some(e) = jit_entry
            && !e.disabled
            && !e.optimized
            && (self.sync_jit || !e.bg_pending)
            && self.hot_threshold < 10_000_000
        {
            let threshold =
                self.baseline_tier_up_threshold(proto_id, proto.has_loop, proto.code.len());
            let remaining = threshold.saturating_sub(e.fast_execs);
            prev_runs.saturating_add(remaining.max(1)).min(u32::MAX - 1)
        } else {
            u32::MAX
        };
        if let Some(slot) = self.jit_direct_targets.get_mut(idx) {
            *slot = DirectCallTarget {
                fn_ptr,
                fast_fn_ptr,
                construct_fn_ptr,
                reg_count,
                param_count,
                is_strict,
                has_rest,
                uses_new_target: u32::from(has_new_target || has_super_call),
                runs: prev_runs,
                run_limit,
                global_ics_ptr,
                global_ics_len,
            };
        }
    }

    /// Signals and clears a per-job background compile cancel token, if present.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn cancel_entry_bg_job(
        cancel_slot: &mut Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) {
        if let Some(flag) = cancel_slot.take() {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
    }

    /// Records that `proto_id` crossed its direct-call `run_limit` threshold.
    #[cfg(feature = "jit")]
    pub(crate) fn record_hot_direct_call(&mut self, proto_id: u32) {
        if let Some(slot) = self.jit_direct_targets.get_mut(proto_id as usize) {
            slot.run_limit = u32::MAX;
        }
        self.jit_direct_promote_queue.push(proto_id);
    }

    /// Drains `jit_direct_promote_queue`, folds `DirectCallTarget::runs` into
    /// `JitTableEntry::fast_execs` for queued hot prototypes, triggers Tier-2
    /// promotion when ready, and refreshes `run_limit`.
    #[cfg(feature = "jit")]
    pub(crate) fn flush_hot_direct_call_runs(&mut self) {
        if self.jit_direct_promote_queue.is_empty() {
            return;
        }
        let queue = std::mem::take(&mut self.jit_direct_promote_queue);
        for pid in queue {
            let idx = pid as usize;
            let Some(slot) = self.jit_direct_targets.get_mut(idx) else {
                continue;
            };
            let direct_runs = std::mem::take(&mut slot.runs);
            let mut fast_execs = 0u32;
            let mut check_promote = false;
            if let Some(Some(entry)) = self.jit_table.get_mut(idx) {
                entry.fast_execs = entry.fast_execs.saturating_add(direct_runs);
                fast_execs = entry.fast_execs;
                check_promote =
                    !entry.disabled && !entry.optimized && (self.sync_jit || !entry.bg_pending);
            }
            if direct_runs > 0
                && self.jit_stats_enabled
                && let Some(d) = self.jit_detail_stats.as_deref_mut()
            {
                d.record_fn_runs(pid, u64::from(direct_runs));
            }
            if check_promote {
                let (has_loop, code_len) = self
                    .protos
                    .get(idx)
                    .map_or((false, 0), |p| (p.has_loop, p.code.len()));
                if self.baseline_tier_up_ready(pid, has_loop, code_len, fast_execs) {
                    self.maybe_compile_native_jit(pid);
                }
                let still_eligible = self
                    .jit_table
                    .get(idx)
                    .and_then(Option::as_ref)
                    .is_some_and(|e| {
                        !e.disabled && !e.optimized && (self.sync_jit || !e.bg_pending)
                    });
                if still_eligible {
                    self.update_direct_call_target(pid);
                }
            }
        }
    }

    /// Folds accumulated `DirectCallTarget::runs` into `JitTableEntry::fast_execs`,
    /// updates detailed `JITSTATS` telemetry, and triggers Tier-2 promotion for
    /// eligible Baseline-compiled functions whose direct-call run count crossed
    /// the tier-up threshold.
    #[cfg(feature = "jit")]
    pub(crate) fn flush_direct_call_runs(&mut self) {
        self.jit_direct_promote_queue.clear();
        let len = self.jit_direct_targets.len().min(self.jit_table.len());
        let mut promote = Vec::new();
        for pid in 0..len {
            let direct_runs = std::mem::take(&mut self.jit_direct_targets[pid].runs);
            if direct_runs == 0 {
                continue;
            }
            let mut check_promote = false;
            let mut fast_execs = 0u32;
            if let Some(Some(entry)) = self.jit_table.get_mut(pid) {
                entry.fast_execs = entry.fast_execs.saturating_add(direct_runs);
                fast_execs = entry.fast_execs;
                check_promote =
                    !entry.disabled && !entry.optimized && (self.sync_jit || !entry.bg_pending);
            }
            if check_promote {
                let (has_loop, code_len) = self
                    .protos
                    .get(pid)
                    .map_or((false, 0), |p| (p.has_loop, p.code.len()));
                if self.baseline_tier_up_ready(pid as u32, has_loop, code_len, fast_execs) {
                    promote.push(pid as u32);
                } else {
                    let threshold = self.baseline_tier_up_threshold(pid as u32, has_loop, code_len);
                    let remaining = threshold.saturating_sub(fast_execs);
                    self.jit_direct_targets[pid].run_limit = remaining.clamp(1, u32::MAX - 1);
                }
            } else {
                self.jit_direct_targets[pid].run_limit = u32::MAX;
            }
            if self.jit_stats_enabled
                && let Some(d) = self.jit_detail_stats.as_deref_mut()
            {
                d.record_fn_runs(pid as u32, u64::from(direct_runs));
            }
        }
        for pid in promote {
            self.maybe_compile_native_jit(pid);
            let still_eligible = self
                .jit_table
                .get(pid as usize)
                .and_then(Option::as_ref)
                .is_some_and(|e| {
                    !e.disabled
                        && !e.optimized
                        && e.tier == JitCodeTier::Baseline
                        && (self.sync_jit || !e.bg_pending)
                });
            if still_eligible {
                self.update_direct_call_target(pid);
            }
        }
    }

    /// Clears the native entry pointer in `jit_direct_targets[proto_id]`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn disable_direct_call_target(&mut self, proto_id: u32) {
        if let Some(slot) = self.jit_direct_targets.get_mut(proto_id as usize) {
            slot.fn_ptr = std::ptr::null();
            slot.construct_fn_ptr = std::ptr::null();
            slot.fast_fn_ptr = std::ptr::null();
        }
    }

    /// Pushes an execution frame onto the call stack, ensuring its prototype's
    /// weak inline-cache handles are fresh with respect to the latest full GC.
    #[inline]
    pub(crate) fn push_raw_frame(&mut self, frame: Frame) -> EcmaResult<usize> {
        self.ensure_proto_ics_fresh(frame.proto_id);
        self.frames.push(frame)
    }

    /// Samples the current native stack pointer using a non-inlined stack probe.
    #[inline(never)]
    pub(crate) fn current_stack_ptr() -> usize {
        let probe = 0u8;
        std::hint::black_box(&raw const probe) as usize
    }

    /// Initializes the native stack guard if inactive and returns the previous limit.
    #[inline]
    pub(crate) fn enter_native_stack_guard(&mut self) -> usize {
        let prev = self.native_stack_limit;
        if prev == 0 {
            self.native_stack_limit = self.compute_native_stack_limit();
        }
        prev
    }

    #[cold]
    #[inline(never)]
    fn compute_native_stack_limit(&self) -> usize {
        super::stack_guard::compute_thread_stack_limit(self.max_native_stack_bytes)
    }

    /// Restores a previously saved native stack guard limit.
    #[inline]
    pub(crate) fn restore_native_stack_guard(&mut self, prev: usize) {
        self.native_stack_limit = prev;
    }

    /// Returns `RangeError` if the native stack pointer crossed below the guard limit.
    #[inline]
    pub(crate) fn check_native_stack(&self) -> EcmaResult<()> {
        if self.native_stack_limit != 0 && Self::current_stack_ptr() < self.native_stack_limit {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        Ok(())
    }

    /// Sets the embedder-configured native stack size budget in bytes (`0` = default 8 MiB).
    #[inline]
    pub fn set_native_stack_size(&mut self, bytes: usize) {
        self.max_native_stack_bytes = bytes;
    }

    /// Pushes `frame` onto the call stack and allocates `frame.reg_count` `undefined` slots
    /// on [`Vm::reg_stack`].
    #[inline]
    pub(crate) fn push_frame(&mut self, mut frame: Frame) -> EcmaResult<usize> {
        self.check_native_stack()?;
        let base = self.reg_top;
        let Some(new_top) = base.checked_add(frame.reg_count) else {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        };
        if new_top > MAX_REG_STACK {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        if new_top > self.reg_stack.len() {
            if !self.grow_reg_stack(new_top) {
                return Err(EcmaError::RangeError(
                    "Maximum call stack size exceeded".to_owned(),
                ));
            }
        } else if let Some(slice) = self.reg_stack.get_mut(base..new_top) {
            slice.fill(JsValue::undefined());
        }
        self.reg_top = new_top;
        frame.reg_base = base;
        let idx = self.push_raw_frame(frame);
        if idx.is_err() {
            self.reg_top = base;
        }
        idx
    }

    /// Pushes a saved frame with its extras and locals, initializing its registers from `regs`.
    pub(crate) fn push_saved_frame_with_regs(
        &mut self,
        mut saved: SavedFrame,
        regs: &[JsValue],
    ) -> EcmaResult<usize> {
        self.check_native_stack()?;
        let base = self.reg_top;
        let Some(new_top) = base.checked_add(regs.len()) else {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        };
        if new_top > MAX_REG_STACK || !self.grow_reg_stack(new_top) {
            return Err(EcmaError::RangeError(
                "Maximum call stack size exceeded".to_owned(),
            ));
        }
        if let Some(slice) = self.reg_stack.get_mut(base..new_top) {
            slice.copy_from_slice(regs);
        }
        self.reg_top = new_top;
        saved.frame.reg_base = base;
        saved.frame.reg_count = regs.len();
        self.ensure_proto_ics_fresh(saved.frame.proto_id);
        let idx = self.frames.push_saved(saved);
        if idx.is_err() {
            self.reg_top = base;
        }
        idx
    }

    /// Pops the top call frame and rewinds [`Vm::reg_top`] to its `reg_base`.
    ///
    /// The frame's extras return to the pool.
    #[inline]
    pub(crate) fn pop_frame(&mut self) -> Option<Frame> {
        let caller_realm = self
            .frames
            .len()
            .checked_sub(1)
            .and_then(|idx| self.frames.extras(idx))
            .and_then(|e| e.caller_realm);
        let popped = self.frames.pop()?;
        self.after_frame_pop(popped.reg_base);
        if let Some(prev) = caller_realm {
            self.switch_realm(prev);
        }
        Some(popped)
    }

    /// Pops the top call frame and keeps its extras and locals, for generators and `await`.
    pub(crate) fn pop_frame_saved(&mut self) -> Option<SavedFrame> {
        let popped = self.frames.pop_saved()?;
        self.after_frame_pop(popped.frame.reg_base);
        if let Some(prev) = popped.extras.as_ref().and_then(|e| e.caller_realm) {
            self.switch_realm(prev);
        }
        Some(popped)
    }

    /// Rewinds [`Vm::reg_top`] after a pop, keeping initialized register headroom between entries.
    #[inline]
    fn after_frame_pop(&mut self, reg_base: usize) {
        self.reg_top = reg_base;
        if self.reg_top == 0 && self.frames.is_empty() {
            if self.reg_stack.len() > 8192 {
                self.reg_stack.truncate(8192);
            }
            #[cfg(feature = "jit")]
            if !self.jit_retired_code.is_empty() {
                self.jit_retired_code.clear();
                self.invalidate_jit_code_ranges();
            }
        }
    }

    /// Returns the register slice belonging to `frame_idx`.
    #[inline]
    pub(crate) fn frame_regs(&self, frame_idx: usize) -> &[JsValue] {
        let Some(frame) = self.frames.get(frame_idx) else {
            return &[];
        };
        let end = frame.reg_base.saturating_add(frame.reg_count);
        self.reg_stack.get(frame.reg_base..end).unwrap_or(&[])
    }

    /// Returns the mutable register slice belonging to `frame_idx`.
    #[inline]
    pub(crate) fn frame_regs_mut(&mut self, frame_idx: usize) -> &mut [JsValue] {
        let Some(frame) = self.frames.get(frame_idx) else {
            return &mut [];
        };
        let base = frame.reg_base;
        let end = base.saturating_add(frame.reg_count);
        self.reg_stack.get_mut(base..end).unwrap_or(&mut [])
    }

    /// Saves the current temporary GC root stack and rooted-vec stack depths.
    #[inline]
    pub(crate) fn save_roots(&self) -> RootMark {
        RootMark {
            temp_len: self.temp_roots.len(),
            vecs_len: self.rooted_vecs.len(),
        }
    }

    /// Restores both the temporary GC root stack and rooted-vec stack to `mark`.
    #[inline]
    pub(crate) fn restore_roots(&mut self, mark: RootMark) {
        self.temp_roots.truncate(mark.temp_len);
        self.rooted_vecs.truncate(mark.vecs_len);
    }

    /// Pushes a value onto the temporary GC root stack if it holds a heap handle.
    #[inline]
    pub(crate) fn push_root(&mut self, val: JsValue) {
        if val.as_handle().is_some() {
            self.temp_roots.push(val);
        }
    }

    /// Temporarily roots `roots` for the duration of `f`, restoring the root stack on return.
    #[inline]
    pub(crate) fn with_temp_roots<R>(
        &mut self,
        roots: &[JsValue],
        f: impl FnOnce(&mut Vm) -> R,
    ) -> R {
        let saved = self.save_roots();
        for &val in roots {
            self.push_root(val);
        }
        let res = f(self);
        self.restore_roots(saved);
        res
    }

    /// Temporarily roots `roots` on the GC root stack for the duration of `f`, restoring the
    /// root stack on return.
    ///
    /// [`JsValue`] handles are GC-managed and not automatically rooted when stored in Rust
    /// locals across JS calls or allocations. Use this for temporary locals; for long-lived
    /// references, use [`Vm::alloc_host_method_rooted`], host object properties, or a JS
    /// object/array reachable from globals.
    pub fn with_gc_roots<R>(&mut self, roots: &[JsValue], f: impl FnOnce(&mut Vm) -> R) -> R {
        self.with_temp_roots(roots, f)
    }

    /// Allocates an empty GC-rooted vector tied to the current root mark.
    #[inline]
    pub(crate) fn rooted_vec(&mut self) -> RootedVec {
        RootedVec::new(self)
    }

    /// Allocates a GC-rooted vector with preallocated capacity tied to the current root mark.
    #[inline]
    pub(crate) fn rooted_vec_with_capacity(&mut self, cap: usize) -> RootedVec {
        RootedVec::with_capacity(self, cap)
    }

    /// Calls `callee` with GC-rooted `args` and `undefined` as `new.target`.
    #[inline]
    pub(crate) fn call_value_rooted(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: RootedVec,
    ) -> EcmaResult<JsValue> {
        self.call_value_with_new_target_rooted(callee, this_val, args, JsValue::undefined())
    }

    /// Calls `callee` with GC-rooted `args` and explicit `new_target`.
    #[inline]
    pub(crate) fn call_value_with_new_target_rooted(
        &mut self,
        callee: JsValue,
        this_val: JsValue,
        args: RootedVec,
        new_target: JsValue,
    ) -> EcmaResult<JsValue> {
        let vals = args.take(self);
        let saved = self.save_roots();
        for &v in &vals {
            self.push_root(v);
        }
        let res = self.call_value_with_new_target(callee, this_val, &vals, new_target);
        self.restore_roots(saved);
        res
    }

    fn visit_async_continuation_roots(
        cont: &AsyncContinuation,
        f: &mut impl FnMut(&'static str, JsValue),
    ) {
        f(
            "async_continuations",
            JsValue::from_handle(cont.result_promise),
        );
        if let Some(gen_h) = cont.generator {
            f("async_continuations", JsValue::from_handle(gen_h));
        }
        for &v in &cont.regs {
            f("async_continuations", v);
        }
        cont.frame.visit_roots(f);
    }

    /// Visits every GC root value with its root group name. Shared by both GC root
    /// gathering and [`Vm::retaining_path`].
    pub(crate) fn visit_gc_roots(
        &self,
        include_proto_caches: bool,
        mut f: impl FnMut(&'static str, JsValue),
    ) {
        self.cur_realm.trace_roots(&mut f);
        for slot in &self.realms {
            if (include_proto_caches || !slot.is_collectable())
                && let Some(state) = &slot.state
            {
                state.trace_roots(&mut f);
            }
        }
        for (idx, table) in self.global_lex_tables.iter().enumerate() {
            let live = idx == self.current_realm.index as usize
                || self.realms.get(idx).is_some_and(|slot| {
                    (include_proto_caches || !slot.is_collectable()) && slot.state.is_some()
                });
            if !live {
                continue;
            }
            for cell in &table.cells {
                if cell.initialized != 0 {
                    f("global_lex_cells", JsValue::from_bits(cell.value_bits));
                }
            }
        }
        for &val in self.well_known_symbols.values() {
            f("well_known_symbol", val);
        }
        if let Some(nt) = self.active_new_target
            && nt.as_handle().is_some()
        {
            f("active_new_target", nt);
        }
        for &v in &self.temp_roots {
            f("temp_roots", v);
        }
        for vec in &self.rooted_vecs {
            for &v in vec {
                f("rooted_vecs", v);
            }
        }
        #[cfg(feature = "jit")]
        if include_proto_caches {
            for handles in self.bg_job_roots.values() {
                for &h in handles {
                    f("bg_job_roots", JsValue::from_handle(h));
                }
            }
        }
        let active_top = self.reg_top.min(self.reg_stack.len());
        for &v in &self.reg_stack[..active_top] {
            f("reg_stack", v);
        }
        self.frames.visit_roots(&mut f);
        for nf in &self.native_frames {
            f("native_frames", JsValue::from_handle(nf.callee_handle));
            if nf.this_val.as_handle().is_some() {
                f("native_frames_this", nf.this_val);
            }
        }
        if let PendingErrorFrames::Captured(Some(frames)) = &self.pending_error_frames {
            frames.trace(&mut |v| f("pending_error_frames", v));
        }
        #[cfg(feature = "jit")]
        for frame in self.frames.iter() {
            if let Some(proto) = self.protos.get(frame.proto_id as usize)
                && proto.has_ic_handles
            {
                for call_ic in &proto.call_ics {
                    match call_ic.target {
                        crate::ic::CallTarget::HostMethod { callee_bits, .. }
                        | crate::ic::CallTarget::FastHost { callee_bits, .. }
                        | crate::ic::CallTarget::BoundFn { callee_bits, .. } => {
                            let v = JsValue::from_bits(callee_bits);
                            if v.as_handle().is_some() {
                                f("active_jit_frame_ic", v);
                            }
                        }
                        _ => {}
                    }
                }
                for (_, bic) in &proto.bound_call_ics {
                    for bits in [bic.callee_bits, bic.target_bits, bic.bound_this_bits] {
                        let v = JsValue::from_bits(bits);
                        if v.as_handle().is_some() {
                            f("active_jit_frame_ic", v);
                        }
                    }
                    for &bits in &bic.bound_args[..bic.bound_argc.min(4) as usize] {
                        let v = JsValue::from_bits(bits);
                        if v.as_handle().is_some() {
                            f("active_jit_frame_ic", v);
                        }
                    }
                }
                for (_, ic) in &proto.construct_ics {
                    for bits in [ic.callee_bits, ic.prototype_bits] {
                        let v = JsValue::from_bits(bits);
                        if v.as_handle().is_some() {
                            f("active_jit_frame_ic", v);
                        }
                    }
                }
            }
        }
        let microtasks_iter = if include_proto_caches {
            let start = self.microtasks_scanned_prefix.min(self.microtasks.len());
            self.microtasks.range(start..)
        } else {
            self.microtasks.range(..)
        };
        for task in microtasks_iter {
            match task {
                Microtask::RunReaction {
                    result_promise,
                    handler,
                    value,
                    ..
                } => {
                    f("microtasks", JsValue::from_handle(*result_promise));
                    if let Some(h) = handler {
                        f("microtasks", *h);
                    }
                    f("microtasks", *value);
                }
                Microtask::RunCallback(cb) => {
                    f("microtasks", *cb);
                }
                Microtask::ResumeAsync {
                    continuation_id,
                    value,
                    ..
                } => {
                    f("microtasks", *value);
                    if !include_proto_caches
                        && let Some(cont) = self.async_continuations.get(continuation_id)
                    {
                        Self::visit_async_continuation_roots(cont, &mut f);
                    }
                }
                Microtask::RunFinalizer {
                    callback,
                    held_value,
                } => {
                    f("microtasks", *callback);
                    f("microtasks", *held_value);
                }
                Microtask::ResolveThenable {
                    promise,
                    thenable,
                    then_fn,
                } => {
                    f("microtasks", JsValue::from_handle(*promise));
                    f("microtasks", *thenable);
                    f("microtasks", *then_fn);
                }
                Microtask::AsyncGen {
                    result,
                    generator,
                    job,
                    value,
                    ..
                } => {
                    if let Some(result) = result {
                        f("microtasks", JsValue::from_handle(*result));
                    }
                    f("microtasks", JsValue::from_handle(*generator));
                    if let Some(target) = job.target() {
                        f("microtasks", JsValue::from_handle(target));
                    }
                    f("microtasks", *value);
                }
                Microtask::ForwardPromise { promise, value, .. } => {
                    f("microtasks", JsValue::from_handle(*promise));
                    f("microtasks", *value);
                }
                Microtask::AllElement {
                    cap_promise,
                    results,
                    value,
                    ..
                } => {
                    f("microtasks", JsValue::from_handle(*cap_promise));
                    f("microtasks", JsValue::from_handle(*results));
                    f("microtasks", *value);
                }
            }
        }
        if include_proto_caches {
            // Minor GC: suspended async continuations are immutable after insertion
            // with monotonic `next_async_id` keys. Entries with id < watermark were
            // already promoted to Old by a prior GC.
            let start = self.async_scanned_before_id;
            let end = self.next_async_id;
            if end < start {
                // Counter wrapped: scan all entries.
                for cont in self.async_continuations.values() {
                    Self::visit_async_continuation_roots(cont, &mut f);
                }
            } else if end != start {
                if end - start < self.async_continuations.len() as u64 {
                    for id in start..end {
                        if let Some(cont) = self.async_continuations.get(&id) {
                            Self::visit_async_continuation_roots(cont, &mut f);
                        }
                    }
                } else {
                    for (&id, cont) in &self.async_continuations {
                        if id >= start {
                            Self::visit_async_continuation_roots(cont, &mut f);
                        }
                    }
                }
            }
        }
        if include_proto_caches {
            // Minor GC: `NativeCallable::Bound` is immutable and traced from young
            // `HeapObject::NativeFn` slots, while mutable `HostCtor.prototype`,
            // `native_props`, and `native_protos` only need scanning when written
            // since the last GC.
            for &id in &self.dirty_natives {
                if let Some(
                    NativeCallable::HostCtor { prototype, .. }
                    | NativeCallable::BuiltinCtor { prototype, .. },
                ) = self.natives.get(id as usize)
                {
                    f("natives", JsValue::from_handle(*prototype));
                }
            }
        }
        for sym in self.symbol_registry.values() {
            f("symbol_registry", JsValue::from_handle(*sym));
        }
        if include_proto_caches {
            for &h in &self.dirty_instance_protos {
                if let Some(&Some(proto)) = self.instance_protos.get(&h) {
                    f("instance_protos", JsValue::from_handle(proto));
                }
            }
            for &h in &self.dirty_private_bags {
                if let Some(&bag) = self.private_bags.get(&h) {
                    f("private_bags", JsValue::from_handle(bag));
                }
            }
            for &id in &self.dirty_native_props {
                if let Some(&bag) = self.native_props.get(&id) {
                    f("native_props", JsValue::from_handle(bag));
                }
            }
            for &id in &self.dirty_native_protos {
                if let Some(&proto) = self.native_protos.get(&id) {
                    f("native_protos", JsValue::from_handle(proto));
                }
            }
        }
        for s in self.typeof_strings.iter().copied().flatten() {
            f("typeof_strings", JsValue::from_handle(s));
        }
        for s in self.ascii_chars.iter().copied().flatten() {
            f("ascii_chars", JsValue::from_handle(s));
        }
        for &bits in self.small_int_strs.iter() {
            let v = JsValue::from_bits(bits);
            if v.as_handle().is_some() {
                f("small_int_strs", v);
            }
        }
        if include_proto_caches {
            for tpl in &self.young_template_handles {
                f("template_cache", JsValue::from_handle(*tpl));
            }
            for &pid in &self.dirty_str_cache_protos {
                if let Some(row) = self.proto_str_cache.get(pid as usize) {
                    for s in row.iter().copied().flatten() {
                        f("proto_str_cache", JsValue::from_handle(s));
                    }
                }
            }
            for &v in &self.atom_str_cache {
                if !v.is_empty() {
                    f("atom_str_cache", v);
                }
            }
            for &idx in &self.shape_enum_array_indices {
                if let Some(&bits) = self.shape_enum_arrays.get(idx as usize)
                    && bits != 0
                {
                    f("shape_enum_arrays", JsValue::from_bits(bits));
                }
            }
            #[cfg(feature = "jit")]
            for &pid in &self.dirty_const_str_protos {
                if let Some(proto) = self.protos.get(pid as usize) {
                    for &bits in &proto.const_str_bits {
                        if bits != 0 {
                            f("const_str_bits", JsValue::from_bits(bits));
                        }
                    }
                }
            }
        }
        #[cfg(feature = "jit")]
        if !include_proto_caches {
            let mut visit_proto_const_strs = |pid: usize| {
                if let Some(proto) = self.protos.get(pid) {
                    for &bits in &proto.const_str_bits {
                        if bits != 0 {
                            f("const_str_bits", JsValue::from_bits(bits));
                        }
                    }
                }
            };
            for (pid, slot) in self.jit_table.iter().enumerate() {
                if let Some(entry) = slot.as_ref() {
                    if entry.compiled.is_some() || entry.bg_pending {
                        visit_proto_const_strs(pid);
                    }
                    if let Some(c) = &entry.compiled {
                        for &emb_pid in c.embedded_proto_ids() {
                            visit_proto_const_strs(emb_pid as usize);
                        }
                    }
                }
            }
            for (&(pid, _), entry) in &self.osr_unboxed_cache {
                visit_proto_const_strs(pid as usize);
                if let Some(c) = &entry.compiled {
                    for &emb_pid in c.embedded_proto_ids() {
                        visit_proto_const_strs(emb_pid as usize);
                    }
                }
            }
            for (&(pid, _, _), entry) in &self.osr_boxed_cache {
                visit_proto_const_strs(pid as usize);
                if let Some(c) = &entry.compiled {
                    for &emb_pid in c.embedded_proto_ids() {
                        visit_proto_const_strs(emb_pid as usize);
                    }
                }
            }
            for c in &self.jit_retired_code {
                for &emb_pid in c.embedded_proto_ids() {
                    visit_proto_const_strs(emb_pid as usize);
                }
            }
        }
        if let Some(exc) = self.pending_exception {
            f("pending_exception", exc);
        }
        if let PendingErrorFrames::Captured(Some(frames)) = &self.pending_error_frames {
            frames.trace(&mut |v| f("pending_error_frames", v));
        }
        crate::builtins::visit_wait_async_roots(self, |v| f("atomics_wait_async", v));
        for idx in 0..self.frames.len() {
            if let Some(e) = self.frames.extras(idx) {
                for (_, _, exc) in &e.pending_throws {
                    if let Some(v) = exc {
                        f("pending_throws", *v);
                    }
                }
            }
        }
        #[cfg(feature = "jit")]
        if !self.jit_stack_segments.is_empty() {
            crate::jit::runtime::scan_jit_native_stack_segments(
                &self.jit_stack_segments,
                &self.heap,
                &mut f,
            );
        } else if self.jit_stack_top != 0 {
            crate::jit::runtime::scan_jit_native_stack(self.jit_stack_top, &self.heap, &mut f);
        }
    }

    fn gather_gc_roots(&self, roots: &mut Vec<JsValue>, include_proto_caches: bool) {
        roots.clear();
        self.visit_gc_roots(include_proto_caches, |_, v| roots.push(v));
    }

    /// Returns the existing backing property bag for `obj` without allocating.
    ///
    /// For ordinary objects, returns `Some(obj)`. For `NativeFn`, `Function`, and
    /// built-in object kinds, returns the attached bag handle if one has already
    /// been created, or `None` if the bag is still empty/unallocated.
    pub(crate) fn existing_prop_bag(&self, obj: Handle) -> Option<Handle> {
        match obj.kind() {
            HeapKind::Object => Some(obj),
            HeapKind::NativeFn => self
                .heap
                .native_fn(obj)
                .and_then(|id| self.native_props.get(&id.0).copied()),
            HeapKind::Function => self.heap.func(obj).and_then(|f| f.props()),
            HeapKind::Array
            | HeapKind::RegExp
            | HeapKind::TypedArray
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::WeakMap
            | HeapKind::WeakSet
            | HeapKind::ArrayBuffer
            | HeapKind::SharedArrayBuffer
            | HeapKind::DataView
            | HeapKind::WeakRef
            | HeapKind::FinalizationRegistry
            | HeapKind::Promise
            | HeapKind::Generator
            | HeapKind::Iterator => match self.array_props.get(&obj).copied() {
                Some(ArrayPropBag::Obj(bag)) => Some(bag),
                _ => None,
            },
            _ => None,
        }
    }

    /// Captures a snapshot of `obj`'s own properties (string, index, symbol, and
    /// private keys), their full descriptors, `[[Prototype]]`, and extensible/frozen
    /// flags.
    ///
    /// Works for ordinary objects, native functions (`NativeFn`), JS functions
    /// (`Function`), and built-in object instances without allocating a property bag
    /// when one does not yet exist.
    pub fn own_property_snapshot(&mut self, obj: Handle) -> EcmaResult<OwnPropertySnapshot> {
        let supported = matches!(
            obj.kind(),
            HeapKind::Object
                | HeapKind::NativeFn
                | HeapKind::Function
                | HeapKind::Array
                | HeapKind::RegExp
                | HeapKind::TypedArray
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::WeakMap
                | HeapKind::WeakSet
                | HeapKind::ArrayBuffer
                | HeapKind::SharedArrayBuffer
                | HeapKind::DataView
                | HeapKind::WeakRef
                | HeapKind::FinalizationRegistry
                | HeapKind::Promise
                | HeapKind::Generator
                | HeapKind::Iterator
        );
        if !supported {
            return Err(EcmaError::TypeError(
                "Cannot snapshot own properties of non-object".into(),
            ));
        }
        let proto = self.direct_proto_of_handle(obj);
        let (extensible, frozen, entries) = match self.existing_prop_bag(obj) {
            Some(bag) => {
                let (ext, frz) = self
                    .heap
                    .obj(bag)
                    .map_or((true, false), |o| (o.extensible(), o.frozen()));
                let props = self.heap.collect_own_properties(bag, &self.shapes);
                (ext, frz, props)
            }
            None => (true, false, Vec::new()),
        };
        Ok(OwnPropertySnapshot {
            target: obj,
            proto,
            extensible,
            frozen,
            entries,
        })
    }

    /// Restores `snap.target()` to the exact own properties, descriptors,
    /// `[[Prototype]]`, and extensible/frozen flags captured in `snap`.
    ///
    /// Writes nothing and bumps no VM epochs when the target already matches `snap`.
    /// When anything changed, removes added keys, restores deleted/modified keys
    /// (including keys that were made non-configurable or objects that were frozen
    /// after the snapshot), restores the prototype and flags, and updates all
    /// dependent VM/JIT caches (validity cells, `iteration_intact`,
    /// `fn_call_bits`/`fn_apply_bits`, and `global_epoch` if targeting the global object).
    pub fn restore_own_properties(&mut self, snap: &OwnPropertySnapshot) -> EcmaResult<()> {
        fn same_value_bits(a: JsValue, b: JsValue) -> bool {
            a.to_bits() == b.to_bits()
                || (a.as_f64().is_some_and(f64::is_nan) && b.as_f64().is_some_and(f64::is_nan))
        }
        fn same_desc_and_val(
            v1: JsValue,
            d1: crate::property::PropertyDescriptor,
            v2: JsValue,
            d2: crate::property::PropertyDescriptor,
        ) -> bool {
            if d1.attrs != d2.attrs {
                return false;
            }
            match (d1.kind, d2.kind) {
                (crate::property::PropertyKind::Data, crate::property::PropertyKind::Data) => {
                    same_value_bits(v1, v2)
                }
                (
                    crate::property::PropertyKind::Accessor {
                        getter: g1,
                        setter: s1,
                    },
                    crate::property::PropertyKind::Accessor {
                        getter: g2,
                        setter: s2,
                    },
                ) => {
                    let eq_opt = |a: Option<JsValue>, b: Option<JsValue>| match (a, b) {
                        (None, None) => true,
                        (Some(x), Some(y)) => same_value_bits(x, y),
                        (None, Some(y)) => y.is_undefined(),
                        (Some(x), None) => x.is_undefined(),
                    };
                    eq_opt(g1, g2) && eq_opt(s1, s2)
                }
                _ => false,
            }
        }

        let cur_proto = self.direct_proto_of_handle(snap.target);
        let bag_opt = self.existing_prop_bag(snap.target);
        let unchanged = match bag_opt {
            None => {
                cur_proto == snap.proto
                    && snap.entries.is_empty()
                    && snap.extensible
                    && !snap.frozen
            }
            Some(bag) => {
                let (cur_ext, cur_frozen) = self
                    .heap
                    .obj(bag)
                    .map_or((true, false), |o| (o.extensible(), o.frozen()));
                if cur_proto != snap.proto
                    || cur_ext != snap.extensible
                    || cur_frozen != snap.frozen
                {
                    false
                } else {
                    let cur_entries = self.heap.collect_own_properties(bag, &self.shapes);
                    if cur_entries.len() != snap.entries.len() {
                        false
                    } else {
                        snap.entries.iter().all(|(sk, sv, sd)| {
                            cur_entries.iter().any(|(ck, cv, cd)| {
                                ck == sk && same_desc_and_val(*cv, *cd, *sv, *sd)
                            })
                        })
                    }
                }
            }
        };
        if unchanged {
            return Ok(());
        }

        let bag = self.resolve_prop_target(snap.target)?;
        if let Some(mut o) = self.heap.obj_mut(bag) {
            o.set_frozen(false);
            o.set_extensible(true);
        }

        let cur_entries = self.heap.collect_own_properties(bag, &self.shapes);
        for (ck, _, _) in &cur_entries {
            if !snap.entries.iter().any(|(sk, _, _)| sk == ck) {
                self.heap
                    .force_remove_property_key(bag, *ck, &mut self.shapes)?;
            }
        }
        for (sk, sv, sd) in &snap.entries {
            let matches_current = cur_entries
                .iter()
                .any(|(ck, cv, cd)| ck == sk && same_desc_and_val(*cv, *cd, *sv, *sd));
            if !matches_current {
                self.heap
                    .force_define_property_key(bag, *sk, *sv, *sd, &mut self.shapes)?;
            }
        }

        if let Some(mut o) = self.heap.obj_mut(bag) {
            o.set_extensible(snap.extensible);
            o.set_frozen(snap.frozen);
        }

        if cur_proto != snap.proto {
            if let Some(p) = snap.proto {
                self.mark_proto_chain_as_prototype(p);
            }
            match snap.target.kind() {
                HeapKind::Object => {
                    if let Some(mut o) = self.heap.obj_mut(snap.target) {
                        o.set_proto(snap.proto);
                    }
                }
                HeapKind::Function => {
                    if let Some(mut f) = self.heap.func_mut(snap.target) {
                        if snap.proto.is_some() {
                            f.set_proto(snap.proto);
                        } else {
                            f.set_null_proto();
                        }
                    }
                    if snap.proto.is_some() {
                        self.instance_protos.remove(&snap.target);
                    } else {
                        self.instance_protos.insert(snap.target, None);
                    }
                }
                HeapKind::NativeFn => {
                    if let Some(id) = self.heap.native_fn(snap.target) {
                        let nid = id.0;
                        let default_proto = self
                            .cur_realm
                            .function_proto
                            .filter(|&fp| fp != snap.target)
                            .or(self.cur_realm.object_proto);
                        if snap.proto == default_proto {
                            self.native_protos.remove(&nid);
                            self.native_null_protos.remove(&nid);
                        } else if let Some(p) = snap.proto {
                            self.native_protos.insert(nid, p);
                            self.mark_native_proto_dirty(nid);
                            self.native_null_protos.remove(&nid);
                        } else {
                            self.native_protos.remove(&nid);
                            self.native_null_protos.insert(nid);
                        }
                    }
                }
                _ => {
                    self.set_instance_proto(snap.target, snap.proto);
                }
            }
        }

        self.invalidate_proto(snap.target);
        self.recompute_iteration_intact();
        #[cfg(feature = "jit")]
        {
            self.sync_fn_call_apply_bits();
            self.sync_obj_has_own_prop_bits();
        }
        if Some(snap.target) == self.cur_realm.global_this.as_handle() {
            self.bump_global_epoch();
        }
        Ok(())
    }

    /// Returns the shortest retaining path from a GC root to `target` using the
    /// exact same root set and cell-edge traversal as a full GC, or `None` if
    /// `target` is unreachable or not a live heap handle.
    pub fn retaining_path(&self, target: JsValue) -> Option<Vec<crate::RetainEdge>> {
        use std::collections::VecDeque;

        use crate::gc::header::{word0_kind, word0_shape};
        use crate::heap::{
            CellEdgeVisitor, EdgeDesc, INLINE_PROP_SLOTS, PAYLOAD_INDEX_OFFSET, RangeKind,
            RetainEdge, RetainEdgeKind, cell_kind_name, visit_cell_edges,
        };

        let target_h = target.as_handle()?;
        let target_cell = target_h.index();
        if target_cell == 0 || !self.heap.is_cell_allocated(target_cell) {
            return None;
        }

        struct ParentEntry {
            parent: Option<u32>,
            edge: RetainEdge,
        }

        struct BfsVisitor<'a> {
            heap: &'a Heap,
            arena: &'a crate::gc::Arena,
            shapes: &'a ShapeTable,
            current_cell: u32,
            slots_owner: &'a mut FxHashMap<u32, u32>,
            pending_edges: Vec<(u32, RetainEdge)>,
            discovered_protos: Vec<u32>,
            discovered_eval_ids: Vec<u64>,
            discovered_weak_maps: Vec<u32>,
            live_continuations: &'a mut crate::fxhash::FxHashSet<u64>,
        }

        impl BfsVisitor<'_> {
            fn resolve_slot_name(&self, obj_cell: u32, slot: u32) -> Option<String> {
                let shape_id = crate::ShapeId(word0_shape(self.arena.read(obj_cell, 0)));
                let key = self.shapes.key_at(shape_id, slot)?;
                Some(self.shapes.atoms.name(key).into_owned())
            }

            fn make_edge(&self, desc: EdgeDesc, child: u32) -> RetainEdge {
                let target_kind = cell_kind_name(word0_kind(self.arena.read(child, 0)));
                match desc {
                    EdgeDesc::Internal(name) => RetainEdge {
                        kind: RetainEdgeKind::InternalSlot,
                        detail: name.to_owned(),
                        target_kind,
                    },
                    EdgeDesc::IndexedInternal(name, idx) => RetainEdge {
                        kind: RetainEdgeKind::InternalSlot,
                        detail: format!("{name}[{idx}]"),
                        target_kind,
                    },
                    EdgeDesc::ArrayIndex(idx) => RetainEdge {
                        kind: RetainEdgeKind::ArrayIndex,
                        detail: idx.to_string(),
                        target_kind,
                    },
                    EdgeDesc::DictKey(key) => RetainEdge {
                        kind: RetainEdgeKind::PropertyKey,
                        detail: self.shapes.atoms.name(key).into_owned(),
                        target_kind,
                    },
                    EdgeDesc::AccessorKey { key, is_setter } => {
                        let name = self.shapes.atoms.name(key);
                        let suffix = if is_setter { "set" } else { "get" };
                        RetainEdge {
                            kind: RetainEdgeKind::PropertyKey,
                            detail: format!("{suffix} {name}"),
                            target_kind,
                        }
                    }
                    EdgeDesc::NativeTable(name) => RetainEdge {
                        kind: RetainEdgeKind::NativeTable,
                        detail: name.to_owned(),
                        target_kind,
                    },
                    EdgeDesc::HostData(name) => RetainEdge {
                        kind: RetainEdgeKind::HostData,
                        detail: name.to_owned(),
                        target_kind,
                    },
                }
            }
        }

        impl CellEdgeVisitor for BfsVisitor<'_> {
            fn edge(&mut self, desc: EdgeDesc, cell: u32) {
                if cell == 0 || !self.heap.is_cell_allocated(cell) {
                    return;
                }
                if matches!(desc, EdgeDesc::Internal("storage")) {
                    self.slots_owner.entry(cell).or_insert(self.current_cell);
                }
                let edge = self.make_edge(desc, cell);
                self.pending_edges.push((cell, edge));
            }

            fn value_bits(&mut self, desc: EdgeDesc, bits: u64) {
                if let Some(h) = JsValue::from_bits(bits).as_handle() {
                    self.edge(desc, h.index());
                }
            }

            fn values_range(
                &mut self,
                arena: &crate::gc::Arena,
                cell: u32,
                start_off: u32,
                count: u32,
                kind: RangeKind,
            ) {
                for i in 0..count {
                    let bits = arena.read(cell, start_off + i);
                    let Some(h) = JsValue::from_bits(bits).as_handle() else {
                        continue;
                    };
                    let child = h.index();
                    if child == 0 || !self.heap.is_cell_allocated(child) {
                        continue;
                    }
                    let target_kind = cell_kind_name(word0_kind(arena.read(child, 0)));
                    let edge = match kind {
                        RangeKind::ObjInline => {
                            let detail = self
                                .resolve_slot_name(cell, i)
                                .unwrap_or_else(|| format!("slot[{i}]"));
                            RetainEdge {
                                kind: RetainEdgeKind::PropertyKey,
                                detail,
                                target_kind,
                            }
                        }
                        RangeKind::Slots => {
                            let slot = INLINE_PROP_SLOTS as u32 + i;
                            let detail = self
                                .slots_owner
                                .get(&cell)
                                .and_then(|&owner| self.resolve_slot_name(owner, slot))
                                .unwrap_or_else(|| format!("slot[{slot}]"));
                            RetainEdge {
                                kind: RetainEdgeKind::PropertyKey,
                                detail,
                                target_kind,
                            }
                        }
                        RangeKind::Context => RetainEdge {
                            kind: RetainEdgeKind::ContextSlot,
                            detail: i.to_string(),
                            target_kind,
                        },
                        RangeKind::FnBound => RetainEdge {
                            kind: RetainEdgeKind::InternalSlot,
                            detail: if i == 0 {
                                "bound_this".to_owned()
                            } else {
                                "bound_new_target".to_owned()
                            },
                            target_kind,
                        },
                        RangeKind::ArrayInline => RetainEdge {
                            kind: RetainEdgeKind::ArrayIndex,
                            detail: i.to_string(),
                            target_kind,
                        },
                    };
                    self.pending_edges.push((child, edge));
                }
            }

            fn is_full(&self) -> bool {
                true
            }

            fn record_weak_map(&mut self, cell: u32) {
                self.discovered_weak_maps.push(cell);
            }

            fn record_fn_proto(&mut self, proto_id: u32) {
                self.discovered_protos.push(proto_id);
            }

            fn record_fn_eval_id(&mut self, eval_id: u64) {
                self.discovered_eval_ids.push(eval_id);
            }

            fn insert_live_continuation(&mut self, id: u64) -> bool {
                self.live_continuations.insert(id)
            }
        }

        let merged_regexp_match_slots;
        let regexp_match_slots_ref = if let Some((h, meta)) = self.last_regexp_match_meta {
            let mut m = self.regexp_match_slots.clone();
            m.insert(h.index(), meta);
            merged_regexp_match_slots = m;
            &merged_regexp_match_slots
        } else {
            &self.regexp_match_slots
        };
        let arena = self.heap.arena();
        let tables = self.heap.side_tables();
        let native_tables = crate::heap::NativeGcTables {
            natives: &self.natives,
            native_props: &self.native_props,
            native_protos: &self.native_protos,
            instance_protos: &self.instance_protos,
            async_continuations: &self.async_continuations,
            regexp_match_slots: regexp_match_slots_ref,
        };

        let mut parents: FxHashMap<u32, ParentEntry> = FxHashMap::default();
        let mut queue: VecDeque<u32> = VecDeque::new();
        let mut slots_owner: FxHashMap<u32, u32> = FxHashMap::default();
        let mut live_protos = vec![false; self.protos.len()];
        let mut live_eval_ids = crate::fxhash::FxHashSet::default();
        let mut live_continuations = crate::fxhash::FxHashSet::default();
        let mut pending_ephemerons: FxHashMap<u32, Vec<(u32, u32)>> = FxHashMap::default();

        // Map global handles to their binding names for clearer `RootGroup(globals:<name>)` logs.
        let mut global_names: FxHashMap<u32, &str> = FxHashMap::default();
        for (name, &val) in &self.cur_realm.globals {
            if let Some(h) = val.as_handle() {
                global_names.entry(h.index()).or_insert(name.as_str());
            }
        }
        if let Some(table) = self
            .global_lex_tables
            .get(self.current_realm.index as usize)
        {
            for (name, &slot) in &table.slots {
                if let Some(cell) = table.cells.get(slot as usize)
                    && cell.initialized != 0
                    && let Some(h) = JsValue::from_bits(cell.value_bits).as_handle()
                {
                    global_names.entry(h.index()).or_insert(name.as_str());
                }
            }
        }

        // Seed queue from the exact same root visitor as full GC.
        self.visit_gc_roots(false, |group, val| {
            let Some(h) = val.as_handle() else {
                return;
            };
            let cell = h.index();
            if cell == 0 || !self.heap.is_cell_allocated(cell) || parents.contains_key(&cell) {
                return;
            }
            let detail = if (group == "globals" || group == "global_lex_cells")
                && let Some(&name) = global_names.get(&cell)
            {
                format!("globals:{name}")
            } else if group == "global_lex_cells" {
                "globals".to_owned()
            } else {
                group.to_owned()
            };
            parents.insert(
                cell,
                ParentEntry {
                    parent: None,
                    edge: RetainEdge {
                        kind: RetainEdgeKind::RootGroup,
                        detail,
                        target_kind: cell_kind_name(word0_kind(arena.read(cell, 0))),
                    },
                },
            );
            queue.push_back(cell);
        });

        for task in &self.microtasks {
            if let Microtask::ResumeAsync {
                continuation_id, ..
            } = task
            {
                live_continuations.insert(*continuation_id);
            }
        }

        let enqueue_proto_closure =
            |start_pid: u32,
             owner: Option<u32>,
             live_protos: &mut [bool],
             parents: &mut FxHashMap<u32, ParentEntry>,
             queue: &mut VecDeque<u32>| {
                let mut stack = Vec::new();
                if let Some(flag) = live_protos.get_mut(start_pid as usize)
                    && !*flag
                {
                    *flag = true;
                    stack.push(start_pid);
                }
                while let Some(pid) = stack.pop() {
                    if let Some(row) = self.proto_str_cache.get(pid as usize) {
                        for (slot, h) in row.iter().enumerate() {
                            let Some(h) = h else { continue };
                            let child = h.index();
                            if child == 0
                                || !self.heap.is_cell_allocated(child)
                                || parents.contains_key(&child)
                            {
                                continue;
                            }
                            parents.insert(
                                child,
                                ParentEntry {
                                    parent: owner,
                                    edge: RetainEdge {
                                        kind: RetainEdgeKind::ProtoCache,
                                        detail: format!("proto_str_cache[{pid}][{slot}]"),
                                        target_kind: cell_kind_name(word0_kind(
                                            arena.read(child, 0),
                                        )),
                                    },
                                },
                            );
                            queue.push_back(child);
                        }
                    }
                    if let Some(proto) = self.protos.get(pid as usize) {
                        for op in proto.code.iter() {
                            if let OpCode::MakeClosure {
                                proto_id: child_pid,
                                ..
                            } = *op
                                && let Some(flag) = live_protos.get_mut(child_pid as usize)
                                && !*flag
                            {
                                *flag = true;
                                stack.push(child_pid);
                            }
                        }
                    }
                }
            };

        let enqueue_eval_templates =
            |eval_id: u64,
             owner: Option<u32>,
             live_eval_ids: &mut crate::fxhash::FxHashSet<u64>,
             parents: &mut FxHashMap<u32, ParentEntry>,
             queue: &mut VecDeque<u32>| {
                if eval_id == 0 || !live_eval_ids.insert(eval_id) {
                    return;
                }
                if let Some(sites) = self.eval_templates.get(&eval_id) {
                    for (&sid, &tpl_h) in sites {
                        let child = tpl_h.index();
                        if child == 0
                            || !self.heap.is_cell_allocated(child)
                            || parents.contains_key(&child)
                        {
                            continue;
                        }
                        parents.insert(
                            child,
                            ParentEntry {
                                parent: owner,
                                edge: RetainEdge {
                                    kind: RetainEdgeKind::ProtoCache,
                                    detail: format!("template_cache[eval={eval_id},site={sid}]"),
                                    target_kind: cell_kind_name(word0_kind(arena.read(child, 0))),
                                },
                            },
                        );
                        queue.push_back(child);
                    }
                }
            };

        // Seed live protos and eval template stores from active frames and microtask-rooted async continuations.
        for idx in 0..self.frames.len() {
            if let Some(frame) = self.frames.get(idx) {
                enqueue_proto_closure(
                    frame.proto_id,
                    None,
                    &mut live_protos,
                    &mut parents,
                    &mut queue,
                );
            }
            if let Some(eid) = self.frames.extras(idx).map(|e| e.eval_id) {
                enqueue_eval_templates(eid, None, &mut live_eval_ids, &mut parents, &mut queue);
            }
        }
        let initial_conts: Vec<u64> = live_continuations.iter().copied().collect();
        for cid in initial_conts {
            if let Some(cont) = self.async_continuations.get(&cid) {
                enqueue_proto_closure(
                    cont.frame.frame.proto_id,
                    None,
                    &mut live_protos,
                    &mut parents,
                    &mut queue,
                );
                if let Some(eid) = cont.frame.extras.as_ref().map(|e| e.eval_id) {
                    enqueue_eval_templates(eid, None, &mut live_eval_ids, &mut parents, &mut queue);
                }
            }
        }

        let mut found = parents.contains_key(&target_cell);
        while !found && let Some(cell) = queue.pop_front() {
            // Release any WeakMap values waiting on `cell` as their key.
            if let Some(waiting) = pending_ephemerons.remove(&cell) {
                for (wm_cell, val_cell) in waiting {
                    if !parents.contains_key(&val_cell) && self.heap.is_cell_allocated(val_cell) {
                        parents.insert(
                            val_cell,
                            ParentEntry {
                                parent: Some(wm_cell),
                                edge: RetainEdge {
                                    kind: RetainEdgeKind::WeakMapValue,
                                    detail: format!("key={cell}"),
                                    target_kind: cell_kind_name(word0_kind(
                                        arena.read(val_cell, 0),
                                    )),
                                },
                            },
                        );
                        if val_cell == target_cell {
                            found = true;
                            break;
                        }
                        queue.push_back(val_cell);
                    }
                }
                if found {
                    break;
                }
            }

            let kind = word0_kind(arena.read(cell, 0));
            let mut visitor = BfsVisitor {
                heap: &self.heap,
                arena,
                shapes: &self.shapes,
                current_cell: cell,
                slots_owner: &mut slots_owner,
                pending_edges: Vec::new(),
                discovered_protos: Vec::new(),
                discovered_eval_ids: Vec::new(),
                discovered_weak_maps: Vec::new(),
                live_continuations: &mut live_continuations,
            };
            visit_cell_edges(
                arena,
                tables,
                &self.array_props,
                &native_tables,
                cell,
                kind,
                &mut visitor,
            );
            let BfsVisitor {
                pending_edges,
                discovered_protos,
                discovered_eval_ids,
                discovered_weak_maps,
                ..
            } = visitor;

            for (child, edge) in pending_edges {
                if parents.contains_key(&child) {
                    continue;
                }
                parents.insert(
                    child,
                    ParentEntry {
                        parent: Some(cell),
                        edge,
                    },
                );
                if child == target_cell {
                    found = true;
                    break;
                }
                queue.push_back(child);
            }
            if found {
                break;
            }

            for pid in discovered_protos {
                enqueue_proto_closure(pid, Some(cell), &mut live_protos, &mut parents, &mut queue);
            }
            for eid in discovered_eval_ids {
                enqueue_eval_templates(
                    eid,
                    Some(cell),
                    &mut live_eval_ids,
                    &mut parents,
                    &mut queue,
                );
            }
            if parents.contains_key(&target_cell) {
                found = true;
                break;
            }

            for wm_cell in discovered_weak_maps {
                let payload_idx = arena.read(wm_cell, PAYLOAD_INDEX_OFFSET) as u32;
                let Some(wm) = tables.weak_maps.get(payload_idx) else {
                    continue;
                };
                for (key_h, val) in wm.entries.iter() {
                    let Some(val_h) = val.as_handle() else {
                        continue;
                    };
                    let key_cell = key_h.index();
                    let val_cell = val_h.index();
                    if val_cell == 0
                        || !self.heap.is_cell_allocated(val_cell)
                        || parents.contains_key(&val_cell)
                    {
                        continue;
                    }
                    if parents.contains_key(&key_cell) {
                        parents.insert(
                            val_cell,
                            ParentEntry {
                                parent: Some(wm_cell),
                                edge: RetainEdge {
                                    kind: RetainEdgeKind::WeakMapValue,
                                    detail: format!("key={key_cell}"),
                                    target_kind: cell_kind_name(word0_kind(
                                        arena.read(val_cell, 0),
                                    )),
                                },
                            },
                        );
                        if val_cell == target_cell {
                            found = true;
                            break;
                        }
                        queue.push_back(val_cell);
                    } else {
                        pending_ephemerons
                            .entry(key_cell)
                            .or_default()
                            .push((wm_cell, val_cell));
                    }
                }
                if found {
                    break;
                }
            }
        }

        if !found {
            return None;
        }

        let mut path = Vec::new();
        let mut cursor = Some(target_cell);
        while let Some(c) = cursor {
            let entry = parents.get(&c)?;
            // Skip synthetic `InternalSlot("storage")` hops into `KIND_SLOTS` overflow storage
            // so the caller sees `PropertyKey(foo)` directly.
            let is_storage_hop = entry.edge.kind == RetainEdgeKind::InternalSlot
                && entry.edge.detail == "storage"
                && entry.edge.target_kind == "Slots";
            if !is_storage_hop {
                path.push(entry.edge.clone());
            }
            cursor = entry.parent;
        }
        path.reverse();
        Some(path)
    }

    /// Returns the default intrinsic prototype for a built-in handle in `realm`.
    #[inline]
    pub(crate) fn default_proto_for_handle(
        &self,
        realm: &crate::vm::RealmState,
        h: Handle,
    ) -> Option<Handle> {
        match h.kind() {
            HeapKind::Array => realm.array_proto,
            HeapKind::Promise => realm.promise_proto,
            HeapKind::Map => realm.map_proto,
            HeapKind::Set => realm.set_proto,
            HeapKind::RegExp => realm.regexp_proto,
            HeapKind::TypedArray => match self.heap.typed_array(h) {
                Some(ta) => realm
                    .typed_array_protos
                    .get(ta.kind as usize)
                    .copied()
                    .flatten()
                    .or(realm.typed_array_proto),
                None => realm.typed_array_proto,
            },
            HeapKind::Generator => match self.heap.generator(h) {
                Some(g) if g.is_async => realm.async_generator_proto,
                _ => realm.generator_proto,
            },
            HeapKind::ArrayBuffer => realm.array_buffer_proto.or(realm.object_proto),
            HeapKind::SharedArrayBuffer => realm.shared_array_buffer_proto.or(realm.object_proto),
            HeapKind::DataView => realm.data_view_proto.or(realm.object_proto),
            HeapKind::WeakMap => realm.weak_map_proto,
            HeapKind::WeakSet => realm.weak_set_proto,
            HeapKind::WeakRef => realm.weak_ref_proto,
            HeapKind::FinalizationRegistry => realm.finalization_registry_proto,
            HeapKind::Object => self.heap.obj(h).and_then(|o| o.proto()),
            _ => None,
        }
    }

    /// Returns the effective `[[Prototype]]` for a non-`Object` built-in instance,
    /// consulting `instance_protos` (for explicit `null` or non-`Object` prototypes)
    /// and otherwise reading `Header::proto` directly.
    #[inline]
    pub(crate) fn effective_builtin_proto(
        &self,
        h: Handle,
        default: Option<Handle>,
    ) -> Option<Handle> {
        if !self.instance_protos.is_empty()
            && let Some(&p) = self.instance_protos.get(&h)
        {
            return p;
        }
        if matches!(
            h.kind(),
            HeapKind::Array
                | HeapKind::Map
                | HeapKind::Set
                | HeapKind::RegExp
                | HeapKind::DataView
                | HeapKind::Promise
                | HeapKind::ArrayBuffer
                | HeapKind::SharedArrayBuffer
                | HeapKind::WeakMap
                | HeapKind::WeakSet
                | HeapKind::WeakRef
                | HeapKind::FinalizationRegistry
                | HeapKind::TypedArray
                | HeapKind::Generator
        ) {
            let proto_idx = self.heap.cell_proto_index(h);
            if proto_idx != 0 {
                return Some(Handle::new(HeapKind::Object, proto_idx));
            }
        }
        default
    }

    #[inline]
    fn flush_last_regexp_match_meta(&mut self) {
        if let Some((prev_h, prev_meta)) = self.last_regexp_match_meta.take() {
            let prev = self.regexp_match_slots.insert(prev_h.index(), prev_meta);
            if prev.is_none() {
                self.regexp_match_handles.push(prev_h);
            }
        }
    }

    /// Stores lazy `RegExp.exec` match metadata for `handle` in a 1-entry fast cache,
    /// spilling any previous unconsumed handle to the O(1) side-table.
    #[inline]
    pub(crate) fn set_regexp_match(
        &mut self,
        handle: Handle,
        index: u32,
        input: JsValue,
        groups: JsValue,
    ) {
        let meta = RegExpMatchMeta {
            index,
            input,
            groups,
        };
        if let Some((prev_h, prev_meta)) = self.last_regexp_match_meta.replace((handle, meta))
            && prev_h != handle
        {
            let prev = self.regexp_match_slots.insert(prev_h.index(), prev_meta);
            if prev.is_none() {
                self.regexp_match_handles.push(prev_h);
            }
        }
    }

    /// Reads lazy `RegExp.exec` match metadata for `handle` in O(1).
    #[inline]
    pub(crate) fn get_regexp_match(&self, handle: Handle) -> Option<RegExpMatchMeta> {
        if let Some((h, meta)) = self.last_regexp_match_meta
            && h == handle
        {
            return Some(meta);
        }
        if self.regexp_match_slots.is_empty() {
            return None;
        }
        self.regexp_match_slots.get(&handle.index()).copied()
    }

    /// Removes and returns lazy `RegExp.exec` match metadata for `handle`.
    #[inline]
    pub(crate) fn take_regexp_match(&mut self, handle: Handle) -> Option<RegExpMatchMeta> {
        if let Some((h, meta)) = self.last_regexp_match_meta
            && h == handle
        {
            self.last_regexp_match_meta = None;
            return Some(meta);
        }
        if self.regexp_match_slots.is_empty() {
            return None;
        }
        self.regexp_match_slots.remove(&handle.index())
    }

    fn finish_gc_sweep(&mut self, pending_finalizers: Vec<(JsValue, JsValue)>, is_minor: bool) {
        self.last_regexp_hit = [None; LAST_REGEXP_HIT_CACHE_LEN];
        self.array_props.retain(|arr, _| self.heap.is_live(*arr));
        self.array_props_len = self.array_props.len() as u64;
        if !self.regexp_match_handles.is_empty() {
            let heap = &self.heap;
            let slots = &mut self.regexp_match_slots;
            self.regexp_match_handles.retain(|&h| {
                if heap.is_live(h) {
                    true
                } else {
                    slots.remove(&h.index());
                    false
                }
            });
        }
        self.instance_protos.retain(|h, _| self.heap.is_live(*h));
        self.private_bags.retain(|h, _| self.heap.is_live(*h));
        self.symbol_cells.retain(|_, h| self.heap.is_live(*h));
        self.fn_eval_origins.retain(|h, _| self.heap.is_live(*h));
        #[cfg(feature = "jit")]
        let jit_active = self.jit_code_active();
        let mut ic_young = std::mem::take(&mut self.ic_young_protos);
        for &pid in &ic_young {
            if let Some(flag) = self.ic_young_seen.get_mut(pid as usize) {
                *flag = false;
            }
        }
        #[cfg(feature = "jit")]
        {
            if let Some(ctx) = self.jit_ctx.as_deref_mut() {
                ctx.last_bound_call = crate::ic::BoundCallIc::EMPTY;
            }
            self.clear_mega_prop_cache();
        }
        let mut full_scan_ids: Vec<u32> = Vec::new();
        let epoch = if is_minor {
            self.full_gc_ic_epoch
        } else {
            #[cfg(feature = "jit")]
            {
                let heap = &self.heap;
                let dead = &mut self.bg_dead_job_ids;
                self.bg_job_roots.retain(|&job_id, handles| {
                    if handles.iter().all(|&h| heap.is_live(h)) {
                        true
                    } else {
                        dead.insert(job_id);
                        false
                    }
                });
            }
            self.full_gc_ic_epoch = self.full_gc_ic_epoch.wrapping_add(1).max(1);
            // Synchronously sweep only protos that can have baked handles in native code
            // or are currently active on the call stack / async continuations.
            // All other uncompiled protos clear stale weak IC handles lazily on next use.
            #[cfg(feature = "jit")]
            for (pid, slot) in self.jit_table.iter().enumerate() {
                if slot.is_some() {
                    full_scan_ids.push(pid as u32);
                }
            }
            for idx in 0..self.frames.len() {
                if let Some(frame) = self.frames.get(idx) {
                    full_scan_ids.push(frame.proto_id);
                }
            }
            for cont in self.async_continuations.values() {
                full_scan_ids.push(cont.frame.frame.proto_id);
            }
            self.full_gc_ic_epoch
        };
        let scan_ids: &[u32] = if is_minor { &ic_young } else { &full_scan_ids };
        for &pid_u32 in scan_ids {
            let pid = pid_u32 as usize;
            let Some(proto) = self.protos.get_mut(pid) else {
                continue;
            };
            if proto.is_dead() {
                continue;
            }
            if !is_minor {
                if proto.ic_gc_epoch == epoch {
                    continue;
                }
                proto.ic_gc_epoch = epoch;
                if !proto.has_ic_handles {
                    continue;
                }
            }
            let mut cleared_proto_ic = false;
            for ic_idx in 0..proto.ic_count() {
                let (clear_proto_or_setter, clear_tr) = {
                    let Some(crate::ic::IcSlot::Full(ic)) = proto.ic_slot_mut(ic_idx) else {
                        continue;
                    };
                    let proto_changed = ic.sweep_proto_handles(|h| self.heap.is_live(h));
                    let setter_dead = ic.setter_entries()[..ic.setter_count()].iter().any(|slot| {
                        slot.as_ref().is_some_and(|entry| {
                            let expected_proto_dead =
                                entry.expected_proto.is_some_and(|h| !self.heap.is_live(h));
                            let setter_dead = entry
                                .setter
                                .as_handle()
                                .is_some_and(|h| !self.heap.is_live(h));
                            expected_proto_dead || setter_dead
                        })
                    });
                    let tr_dead =
                        ic.transition_entries()[..ic.transition_count()]
                            .iter()
                            .any(|slot| {
                                slot.as_ref().is_some_and(|entry| {
                                    entry.proto.is_some_and(|h| !self.heap.is_live(h))
                                })
                            });
                    if setter_dead {
                        ic.clear_proto();
                    }
                    if tr_dead {
                        ic.clear_transitions();
                    }
                    (proto_changed || setter_dead, tr_dead)
                };
                if clear_proto_or_setter {
                    if let Some(live) = proto.live_proto_ics.get_mut(ic_idx) {
                        *live = crate::ic::LiveProtoIc::empty();
                    }
                    cleared_proto_ic = true;
                } else if let Some(live) = proto.live_proto_ics.get_mut(ic_idx)
                    && live.getter_bits != 0
                    && JsValue::from_bits(live.getter_bits)
                        .as_handle()
                        .is_some_and(|h| !self.heap.is_live(h))
                {
                    *live = crate::ic::LiveProtoIc::empty();
                    cleared_proto_ic = true;
                }
                if clear_tr {
                    cleared_proto_ic = true;
                }
            }
            let mut cleared_call_ic = false;
            for (call_ic_idx, call_ic) in proto.call_ics.iter_mut().enumerate() {
                let dead_callee = match call_ic.target {
                    crate::ic::CallTarget::HostMethod { callee_bits, .. }
                    | crate::ic::CallTarget::FastHost { callee_bits, .. } => {
                        JsValue::from_bits(callee_bits)
                            .as_handle()
                            .is_some_and(|h| !self.heap.is_live(h))
                    }
                    crate::ic::CallTarget::BoundFn { callee_bits, .. } => {
                        let wrapper_dead = JsValue::from_bits(callee_bits)
                            .as_handle()
                            .is_some_and(|h| !self.heap.is_live(h));
                        let extra_dead = proto
                            .bound_call_ics
                            .iter()
                            .find(|(idx, _)| usize::from(*idx) == call_ic_idx)
                            .is_some_and(|(_, info)| {
                                let target_dead = JsValue::from_bits(info.target_bits)
                                    .as_handle()
                                    .is_some_and(|h| !self.heap.is_live(h));
                                let this_dead = JsValue::from_bits(info.bound_this_bits)
                                    .as_handle()
                                    .is_some_and(|h| !self.heap.is_live(h));
                                let arg_dead = info.bound_args[..usize::from(info.bound_argc)]
                                    .iter()
                                    .any(|&bits| {
                                        JsValue::from_bits(bits)
                                            .as_handle()
                                            .is_some_and(|h| !self.heap.is_live(h))
                                    });
                                target_dead || this_dead || arg_dead
                            });
                        wrapper_dead || extra_dead
                    }
                    _ => false,
                };
                if dead_callee {
                    if matches!(call_ic.target, crate::ic::CallTarget::BoundFn { .. }) {
                        proto
                            .bound_call_ics
                            .retain(|(idx, _)| usize::from(*idx) != call_ic_idx);
                    }
                    call_ic.target = crate::ic::CallTarget::Uninitialized;
                    cleared_call_ic = true;
                }
            }
            let mut cleared_instanceof_ic = false;
            for (_, ic) in &mut proto.instanceof_ics {
                let n = ic.count as usize;
                let has_dead = ic.entries[..n].iter().any(|slot| {
                    slot.as_ref().is_some_and(|entry| {
                        let ctor_dead = JsValue::from_bits(entry.ctor_bits)
                            .as_handle()
                            .is_some_and(|h| !self.heap.is_live(h));
                        let proto_dead =
                            entry.receiver_proto.is_some_and(|h| !self.heap.is_live(h));
                        ctor_dead || proto_dead
                    })
                });
                if has_dead {
                    ic.clear();
                    cleared_instanceof_ic = true;
                }
            }
            let mut cleared_dict_ic = false;
            for (_, ic) in &mut proto.dict_read_ics {
                if ic.is_valid()
                    && JsValue::from_bits(ic.obj_bits)
                        .as_handle()
                        .is_some_and(|h| !self.heap.is_live(h))
                {
                    ic.clear();
                    cleared_dict_ic = true;
                }
            }
            let old_hc_len = proto.hc_named_ics.len();
            proto.hc_named_ics.retain(|(_, entry)| {
                entry.proto_idx == 0
                    || self
                        .heap
                        .kind_of(Handle::new(HeapKind::Object, entry.proto_idx))
                        .is_some_and(|k| self.heap.is_live(Handle::new(k, entry.proto_idx)))
            });
            if proto.hc_named_ics.len() != old_hc_len {
                cleared_proto_ic = true;
            }
            let old_pg_len = proto.proxy_get_ics.len();
            proto.proxy_get_ics.retain(|(_, entry)| {
                entry.key_str_bits != 0
                    && JsValue::from_bits(entry.key_str_bits)
                        .as_handle()
                        .is_some_and(|h| self.heap.is_live(h))
            });
            if proto.proxy_get_ics.len() != old_pg_len {
                cleared_proto_ic = true;
            }
            let mut cleared_construct_ic = false;
            for (_, ic) in &mut proto.construct_ics {
                if ic.callee_bits != 0 || ic.prototype_bits != 0 {
                    let callee_dead = JsValue::from_bits(ic.callee_bits)
                        .as_handle()
                        .is_some_and(|h| !self.heap.is_live(h));
                    let proto_dead = JsValue::from_bits(ic.prototype_bits)
                        .as_handle()
                        .is_some_and(|h| !self.heap.is_live(h));
                    if callee_dead || proto_dead {
                        ic.clear_weak_handles();
                        if !ic.has_proto_target() || ic.is_derived {
                            ic.clear();
                        }
                        cleared_construct_ic = true;
                    }
                }
            }
            if cleared_proto_ic
                || cleared_call_ic
                || cleared_instanceof_ic
                || cleared_dict_ic
                || cleared_construct_ic
            {
                proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                #[cfg(feature = "jit")]
                {
                    if let Some(slot) = self.jit_table.get_mut(pid)
                        && let Some(mut entry) = slot.take()
                    {
                        if self.jit_stats_enabled {
                            Self::mark_jit_fn_replaced(
                                self.jit_detail_stats.as_deref_mut(),
                                pid as u32,
                                ReplaceReason::Invalidation,
                            );
                        }
                        Self::replace_jit_compiled(
                            &mut entry.compiled,
                            None,
                            jit_active,
                            &mut self.jit_retired_code,
                        );
                    }
                    if let Some(target) = self.jit_direct_targets.get_mut(pid) {
                        *target = crate::jit::runtime::DirectCallTarget::default();
                    }
                    let pid_u32 = pid as u32;
                    let retired = &mut self.jit_retired_code;
                    self.osr_unboxed_cache.retain(|&(p, _), entry| {
                        if p == pid_u32 {
                            if jit_active && let Some(c) = &entry.compiled {
                                retired.push(std::sync::Arc::clone(c));
                            }
                            false
                        } else {
                            true
                        }
                    });
                    self.invalidate_jit_code_ranges();
                }
            }
            #[cfg(not(feature = "jit"))]
            let _ = pid;
        }
        ic_young.clear();
        self.ic_young_protos = ic_young;
        self.clear_minor_root_dirty();
        // Sweep weak `proto_cells`: bump and drop dead prototypes so reused handle slots
        // can never match stale caches or compiled guards.
        let mut bumped_dead_cell = false;
        self.proto_cells.retain(|&h, node| {
            if self.heap.is_live(h) {
                node.dependants.retain(|d| self.heap.is_live(*d));
                true
            } else {
                node.cell.bump();
                bumped_dead_cell = true;
                false
            }
        });
        if bumped_dead_cell {
            self.bump_for_in_proto_ver();
        }
        self.sync_validity_cell_bytes();
        for (callback, held_value) in pending_finalizers {
            self.microtasks.push_back(Microtask::RunFinalizer {
                callback,
                held_value,
            });
        }
        self.stats.gc_runs = self.heap.gc_runs();
        self.bump_all_realms_global_epoch();
    }

    /// Bumps `global_epoch` on the active realm and every inactive realm so
    /// cross-realm `proto_global_ic` entries cannot retain stale handles after GC.
    pub(crate) fn bump_all_realms_global_epoch(&mut self) {
        self.bump_global_epoch();
        for slot in &mut self.realms {
            if let Some(state) = slot.state.as_deref_mut() {
                self.next_global_epoch = self.next_global_epoch.wrapping_add(1).max(1);
                state.global_epoch = self.next_global_epoch;
            }
        }
    }

    /// Hollows out unreachable `FunctionProto`s and drops their cached constant strings,
    /// tagged template entries, global ICs, and JIT code entries.
    /// Adds `delta` (saturating) to the accumulated backedge/OSR work for `proto_id`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn add_proto_backedge_work(&mut self, proto_id: u32, delta: u32) {
        let idx = proto_id as usize;
        if idx >= self.proto_backedge_work.len() {
            self.proto_backedge_work.resize(idx + 1, 0);
        }
        self.proto_backedge_work[idx] = self.proto_backedge_work[idx].saturating_add(delta);
    }

    /// Returns the accumulated backedge/OSR work for `proto_id`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn proto_backedge_work(&self, proto_id: u32) -> u32 {
        self.proto_backedge_work
            .get(proto_id as usize)
            .copied()
            .unwrap_or(0)
    }
    fn reclaim_dead_protos(&mut self, live_mask: &[bool]) {
        let mut reclaimed_any = false;
        #[cfg(feature = "jit")]
        let mut newly_dead: Vec<u32> = Vec::new();
        #[cfg(feature = "jit")]
        let jit_active = self.jit_code_active();
        for idx in 0..self.live_protos.len() {
            let pid_u32 = self.live_protos[idx];
            let pid = pid_u32 as usize;
            let is_live = live_mask.get(pid).copied().unwrap_or(false);
            if is_live {
                let mut cleared_call_ic = false;
                if let Some(proto) = self.protos.get_mut(pid) {
                    for call_ic in &mut proto.call_ics {
                        if let crate::ic::CallTarget::JsProto {
                            proto_id: target_pid,
                        } = call_ic.target
                            && !live_mask.get(target_pid as usize).copied().unwrap_or(false)
                        {
                            call_ic.target = crate::ic::CallTarget::Uninitialized;
                            cleared_call_ic = true;
                        }
                    }
                    if cleared_call_ic {
                        proto.ic_epoch = proto.ic_epoch.wrapping_add(1);
                    }
                }
                #[cfg(feature = "jit")]
                if cleared_call_ic {
                    if let Some(slot) = self.jit_table.get_mut(pid)
                        && let Some(mut entry) = slot.take()
                    {
                        Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                        Self::replace_jit_compiled(
                            &mut entry.compiled,
                            None,
                            jit_active,
                            &mut self.jit_retired_code,
                        );
                        self.invalidate_jit_code_ranges();
                    }
                    if let Some(target) = self.jit_direct_targets.get_mut(pid) {
                        *target = crate::jit::runtime::DirectCallTarget::default();
                    }
                }
                continue;
            }
            let Some(proto) = self.protos.get_mut(pid) else {
                continue;
            };
            if !proto.is_dead() {
                proto.clear_dead();
                reclaimed_any = true;
            }
            self.clear_proto_external_bytes(pid);
            if let Some(row) = self.proto_str_cache.get_mut(pid)
                && (!row.is_empty() || row.capacity() > 0)
            {
                *row = Vec::new();
            }
            if let Some(row) = self.proto_global_ic.get_mut(pid)
                && (!row.is_empty() || row.capacity() > 0)
            {
                *row = Vec::new();
            }
            #[cfg(feature = "jit")]
            {
                if let Some(work) = self.proto_backedge_work.get_mut(pid) {
                    *work = 0;
                }
                self.opt_refusals.remove(&(pid as u32));
                if let Some(slot) = self.jit_table.get_mut(pid)
                    && let Some(mut entry) = slot.take()
                {
                    Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                    if self.jit_stats_enabled {
                        Self::mark_jit_fn_replaced(
                            self.jit_detail_stats.as_deref_mut(),
                            pid as u32,
                            ReplaceReason::RealmDrop,
                        );
                    }
                    Self::replace_jit_compiled(
                        &mut entry.compiled,
                        None,
                        jit_active,
                        &mut self.jit_retired_code,
                    );
                }
                if let Some(target) = self.jit_direct_targets.get_mut(pid) {
                    *target = crate::jit::runtime::DirectCallTarget::default();
                }
            }
            if let Some(flag) = self.ic_young_seen.get_mut(pid) {
                *flag = false;
            }
            if pid >= self.proto_generations.len() {
                self.proto_generations.resize(pid + 1, 0);
            }
            self.proto_generations[pid] = self.proto_generations[pid].wrapping_add(1);
            #[cfg(feature = "jit")]
            newly_dead.push(pid_u32);
            #[cfg(not(feature = "jit"))]
            self.free_protos.push(pid_u32);
        }
        self.live_protos
            .retain(|&pid| live_mask.get(pid as usize).copied().unwrap_or(false));
        #[cfg(feature = "jit")]
        {
            if reclaimed_any {
                let retired = &mut self.jit_retired_code;
                self.osr_unboxed_cache.retain(|&(pid, _), entry| {
                    let keep = live_mask.get(pid as usize).copied().unwrap_or(false);
                    if !keep {
                        Self::replace_jit_compiled(&mut entry.compiled, None, jit_active, retired);
                    }
                    keep
                });
                self.osr_boxed_cache.retain(|&(pid, _, _), entry| {
                    let keep = live_mask.get(pid as usize).copied().unwrap_or(false);
                    if !keep {
                        Self::replace_jit_compiled(&mut entry.compiled, None, jit_active, retired);
                    }
                    keep
                });
                if !self.pending_bg_jobs.is_empty() {
                    self.pending_bg_jobs.retain(|key| {
                        live_mask
                            .get(key.0.proto_id() as usize)
                            .copied()
                            .unwrap_or(false)
                    });
                    let est_total = &mut self.bg_pending_estimated_bytes;
                    self.bg_pending_estimates.retain(|key, est| {
                        let keep = live_mask
                            .get(key.0.proto_id() as usize)
                            .copied()
                            .unwrap_or(false);
                        if !keep {
                            *est_total = est_total.saturating_sub(*est);
                        }
                        keep
                    });
                }
            }
            if reclaimed_any || (!jit_active && !self.jit_retired_code.is_empty()) {
                self.invalidate_jit_code_ranges();
            }
            if !jit_active && !self.jit_retired_code.is_empty() {
                self.jit_retired_code.clear();
            }
            if !jit_active {
                self.code_arena.release_unused_slab();
            }
            self.proto_backedge_work.truncate(self.protos.len());
        }
        #[cfg(feature = "jit")]
        let embedded_set: crate::fxhash::FxHashSet<u32> = if !newly_dead.is_empty()
            || !self.pinned_dead_protos.is_empty()
            || self.protos.last().is_some_and(FunctionProto::is_dead)
        {
            let mut set = crate::fxhash::FxHashSet::default();
            for entry in self.jit_table.iter().flatten() {
                if let Some(c) = &entry.compiled {
                    set.extend(c.embedded_proto_ids().iter().copied());
                }
            }
            for entry in self.osr_unboxed_cache.values() {
                if let Some(c) = &entry.compiled {
                    set.extend(c.embedded_proto_ids().iter().copied());
                }
            }
            for entry in self.osr_boxed_cache.values() {
                if let Some(c) = &entry.compiled {
                    set.extend(c.embedded_proto_ids().iter().copied());
                }
            }
            for c in &self.jit_retired_code {
                set.extend(c.embedded_proto_ids().iter().copied());
            }
            set
        } else {
            crate::fxhash::FxHashSet::default()
        };
        #[cfg(feature = "jit")]
        {
            if !self.pinned_dead_protos.is_empty() {
                let mut still_pinned = Vec::new();
                for pid_u32 in self.pinned_dead_protos.drain(..) {
                    if (pid_u32 as usize) < self.protos.len()
                        && self.protos[pid_u32 as usize].is_dead()
                    {
                        if embedded_set.contains(&pid_u32) {
                            still_pinned.push(pid_u32);
                        } else {
                            self.free_protos.push(pid_u32);
                        }
                    }
                }
                self.pinned_dead_protos = still_pinned;
            }
            for pid_u32 in newly_dead {
                if embedded_set.contains(&pid_u32) {
                    self.pinned_dead_protos.push(pid_u32);
                } else {
                    self.free_protos.push(pid_u32);
                }
            }
            let mut needs_embedded_check = false;
            for &pid_u32 in &self.live_protos {
                let pid = pid_u32 as usize;
                if self
                    .protos
                    .get(pid)
                    .is_some_and(|p| !p.const_str_bits.is_empty())
                    && !self
                        .jit_table
                        .get(pid)
                        .and_then(Option::as_ref)
                        .is_some_and(|e| e.compiled.is_some() || e.bg_pending)
                {
                    needs_embedded_check = true;
                    break;
                }
            }
            if needs_embedded_check {
                let mut keep = embedded_set.clone();
                if keep.is_empty() {
                    for entry in self.jit_table.iter().flatten() {
                        if let Some(c) = &entry.compiled {
                            keep.extend(c.embedded_proto_ids().iter().copied());
                        }
                    }
                    for (&(p, _), entry) in &self.osr_unboxed_cache {
                        keep.insert(p);
                        if let Some(c) = &entry.compiled {
                            keep.extend(c.embedded_proto_ids().iter().copied());
                        }
                    }
                    for (&(p, _, _), entry) in &self.osr_boxed_cache {
                        keep.insert(p);
                        if let Some(c) = &entry.compiled {
                            keep.extend(c.embedded_proto_ids().iter().copied());
                        }
                    }
                    for c in &self.jit_retired_code {
                        keep.extend(c.embedded_proto_ids().iter().copied());
                    }
                } else {
                    for &(p, _) in self.osr_unboxed_cache.keys() {
                        keep.insert(p);
                    }
                    for &(p, _, _) in self.osr_boxed_cache.keys() {
                        keep.insert(p);
                    }
                }
                for &pid_u32 in &self.live_protos {
                    let pid = pid_u32 as usize;
                    if let Some(proto) = self.protos.get_mut(pid)
                        && !proto.const_str_bits.is_empty()
                        && !self
                            .jit_table
                            .get(pid)
                            .and_then(Option::as_ref)
                            .is_some_and(|e| e.compiled.is_some() || e.bg_pending)
                        && !keep.contains(&pid_u32)
                    {
                        proto.const_str_bits.clear();
                    }
                }
            }
        }
        let mut truncated = false;
        while self.protos.last().is_some_and(FunctionProto::is_dead) {
            let new_len = self.protos.len() - 1;
            #[cfg(feature = "jit")]
            if embedded_set.contains(&(new_len as u32)) {
                break;
            }
            self.protos.pop();
            if self.proto_str_cache.len() > new_len {
                self.proto_str_cache.truncate(new_len);
            }
            if self.proto_global_ic.len() > new_len {
                self.proto_global_ic.truncate(new_len);
            }
            if self.ic_young_seen.len() > new_len {
                self.ic_young_seen.truncate(new_len);
            }
            if self.dirty_str_cache_seen.len() > new_len {
                self.dirty_str_cache_seen.truncate(new_len);
            }
            #[cfg(feature = "jit")]
            {
                if self.jit_table.len() > new_len {
                    self.jit_table.truncate(new_len);
                }
                if self.jit_direct_targets.len() > new_len {
                    self.jit_direct_targets.truncate(new_len);
                }
            }
            truncated = true;
        }
        if truncated {
            let len = self.protos.len();
            self.free_protos.retain(|&p| (p as usize) < len);
            #[cfg(feature = "jit")]
            {
                self.pinned_dead_protos.retain(|&p| (p as usize) < len);
                self.opt_refusals.retain(|&p, _| (p as usize) < len);
            }
        }
        let _ = reclaimed_any;
    }

    /// Tombstones unreachable `NativeCallable` slots, returns them to [`Vm::free_natives`],
    /// and removes their `native_props` and `native_protos` entries so dead `.bind()` / host
    /// closures do not leak or grow `Vm::natives` monotonically.
    fn reclaim_dead_natives(&mut self, live_natives: &[bool]) {
        for (id, &is_live) in live_natives.iter().enumerate() {
            if is_live {
                continue;
            }
            let id_u32 = id as u32;
            if let Some(slot) = self.natives.get_mut(id)
                && !matches!(slot, NativeCallable::Dead)
            {
                *slot = NativeCallable::Dead;
                self.free_natives.push(id_u32);
            }
            self.native_props.remove(&id_u32);
            self.native_protos.remove(&id_u32);
            self.native_null_protos.remove(&id_u32);
        }
    }

    /// Runs a full GC and verifies `Heap::side_bytes` matches the exact live external payload sum.
    pub fn audit_side_bytes(&mut self) -> Result<(), String> {
        self.collect_garbage();
        self.heap.audit_side_bytes()
    }

    /// Returns a read-only snapshot of internal VM and GC memory usage.
    pub fn memory_breakdown(&self) -> MemoryBreakdown {
        #[cfg(feature = "jit")]
        let compiled_code_bytes = self.code_arena.allocated_bytes();
        #[cfg(not(feature = "jit"))]
        let compiled_code_bytes = 0;

        MemoryBreakdown {
            arena_blocks_count: self.heap.arena_blocks_count(),
            arena_total_blocks: self.heap.arena_total_blocks(),
            arena_capacity_bytes: self.heap.arena_capacity_bytes(),
            arena_committed_bytes: self.heap.arena_committed_bytes(),
            arena_meta_bytes: self.heap.arena_meta_bytes(),
            arena_live_bytes: self.heap.arena_live_bytes(),
            side_tables_bytes: self.heap.side_tables_bytes(),
            embedder_slots_cap_bytes: self.heap.embedder_slots_cap_bytes(),
            reg_stack_cap_bytes: self.reg_stack.capacity() * std::mem::size_of::<JsValue>(),
            compiled_code_bytes,
            shapes_count: self.shapes.len(),
            gc_count: self.heap.gc_runs(),
        }
    }

    /// Returns accumulated VM execution telemetry with live code-cache and function-ID counts.
    #[inline]
    pub fn stats(&self) -> VmStats {
        let mut stats = self.stats;
        #[cfg(feature = "jit")]
        {
            stats.jit_code_bytes_in_use = self.code_arena.allocated_bytes();
        }
        stats.fn_ids_total = self.protos.len();
        stats.fn_ids_live = self.live_protos.len();
        stats.script_cache_bytes = self.script_cache_total_bytes() as u64;
        stats
    }

    /// Returns up to `limit` largest Cranelift-compiled functions, sorted descending by code size.
    pub fn largest_optimized_fns(&self, limit: usize) -> Vec<OptFnCodeSize> {
        #[cfg(feature = "jit")]
        {
            let mut entries: Vec<OptFnCodeSize> = self
                .jit_table
                .iter()
                .enumerate()
                .filter_map(|(idx, slot)| {
                    let entry = slot.as_ref()?;
                    if entry.tier == JitCodeTier::Baseline {
                        return None;
                    }
                    let compiled = entry.compiled.as_ref()?;
                    let proto = self.protos.get(idx)?;
                    let proto_id = u32::try_from(idx).ok()?;
                    Some(OptFnCodeSize {
                        proto_id,
                        name: proto.name.as_deref().unwrap_or("<anon>").to_string(),
                        ops: proto.code.len(),
                        code_bytes: compiled.code_size(),
                    })
                })
                .collect();
            entries.sort_unstable_by(|a, b| {
                b.code_bytes
                    .cmp(&a.code_bytes)
                    .then_with(|| a.proto_id.cmp(&b.proto_id))
            });
            entries.truncate(limit);
            entries
        }
        #[cfg(not(feature = "jit"))]
        {
            let _ = limit;
            Vec::new()
        }
    }

    /// Returns the number of dead function IDs currently pinned because live or retired
    /// compiled code still embeds them as constants.
    #[inline]
    pub fn pinned_dead_proto_count(&self) -> usize {
        #[cfg(feature = "jit")]
        {
            self.pinned_dead_protos.len()
        }
        #[cfg(not(feature = "jit"))]
        {
            0
        }
    }

    /// Returns whether detailed `JITSTATS=1` telemetry collection is enabled.
    #[inline]
    pub fn jit_stats_enabled(&self) -> bool {
        self.jit_stats_enabled
    }

    /// Enables or disables detailed `JITSTATS` telemetry collection on this VM.
    #[inline]
    pub fn set_jit_stats_enabled(&mut self, enabled: bool) {
        self.jit_stats_enabled = enabled;
        #[cfg(feature = "jit")]
        if enabled && self.jit_detail_stats.is_none() {
            self.jit_detail_stats = Some(Box::new(JitDetailStats::default()));
        }
    }

    /// Returns a snapshot of detailed `JITSTATS=1` telemetry, if enabled and populated.
    pub fn jit_detail_stats_snapshot(&self) -> Option<JitDetailStatsSnapshot> {
        #[cfg(feature = "jit")]
        {
            if !self.jit_stats_enabled {
                return None;
            }
            let Some(detail) = self.jit_detail_stats.as_deref() else {
                return Some(JitDetailStatsSnapshot::default());
            };
            let mut snap = detail.snapshot();
            let mut changed = false;
            for (&pid, &idx) in &detail.active_proto_compile {
                let extra = self
                    .jit_direct_targets
                    .get(pid as usize)
                    .map_or(0, |t| u64::from(t.runs));
                if extra > 0
                    && let Some(entry) = snap.compiled_fns.get_mut(idx)
                {
                    entry.run_count = entry.run_count.saturating_add(extra);
                    changed = true;
                }
            }
            if changed {
                let mut total_ns: u64 = 0;
                let mut under_10_ns: u64 = 0;
                let mut under_10_count: usize = 0;
                for c in &snap.compiled_fns {
                    total_ns = total_ns.saturating_add(c.compile_ns);
                    if c.run_count < 10 {
                        under_10_ns = under_10_ns.saturating_add(c.compile_ns);
                        under_10_count += 1;
                    }
                }
                snap.total_compile_ns = total_ns;
                snap.compile_time_under_10_runs_ns = under_10_ns;
                snap.compiled_under_10_runs_count = under_10_count;
            }
            snap.opt_compiles = self.stats.opt_compiles;
            snap.legacy_tier2_compiles = self.stats.legacy_tier2_compiles;
            snap.opt_compile_us = self.stats.opt_compile_us;
            snap.legacy_tier2_compile_us = self.stats.legacy_tier2_compile_us;
            snap.opt_runs = self.stats.opt_runs;
            snap.legacy_tier2_runs = self.stats.legacy_tier2_runs;
            snap.opt_refused_code_len = self.stats.opt_refused_code_len;
            snap.opt_refused_reg_count = self.stats.opt_refused_reg_count;
            snap.opt_refused_other = self.stats.opt_refused_other;
            let mut runs_by_proto: FxHashMap<u32, u64> = FxHashMap::default();
            for c in &snap.compiled_fns {
                *runs_by_proto.entry(c.proto_id).or_insert(0) += c.run_count;
            }
            let mut refused_fns = Vec::new();
            for (&pid_u32, &refusal) in &self.opt_refusals {
                let pid = pid_u32 as usize;
                let (reason, pc, in_loop) = match refusal {
                    crate::jit::opt::OptRefusalReason::CodeTooLarge => ("code_len", 0, false),
                    crate::jit::opt::OptRefusalReason::TooManyRegs => ("reg_count", 0, false),
                    crate::jit::opt::OptRefusalReason::LowerFailed => ("lower", 0, false),
                    crate::jit::opt::OptRefusalReason::VerifyFailed => ("verify", 0, false),
                    crate::jit::opt::OptRefusalReason::GeneralForm {
                        op_name,
                        pc,
                        in_loop,
                    } => (op_name, pc, in_loop),
                };
                let compiled_runs = runs_by_proto.get(&pid_u32).copied().unwrap_or_else(|| {
                    self.jit_direct_targets
                        .get(pid)
                        .map_or(0, |t| u64::from(t.runs))
                });
                let fast_execs = self
                    .jit_table
                    .get(pid)
                    .and_then(Option::as_ref)
                    .map_or(0, |e| e.fast_execs);
                let runs = compiled_runs.saturating_add(u64::from(fast_execs));
                let name = self
                    .protos
                    .get(pid)
                    .and_then(|p| p.name.as_deref())
                    .unwrap_or("<anon>")
                    .to_owned();
                refused_fns.push(OptRefusedFnEntry {
                    proto_id: pid_u32,
                    name,
                    reason,
                    pc,
                    in_loop,
                    runs,
                });
            }
            refused_fns.sort_unstable_by_key(|a| std::cmp::Reverse(a.runs));
            snap.opt_refused_fns = refused_fns;
            snap.jit_hot_no_entry_no_queue = self.jit_hot_no_entry_no_queue_count();
            Some(snap)
        }
        #[cfg(not(feature = "jit"))]
        {
            None
        }
    }

    /// Counts hot functions that have an un-disabled JIT table slot with no compiled code
    /// and no background compilation in flight.
    #[cfg(feature = "jit")]
    pub(crate) fn jit_hot_no_entry_no_queue_count(&self) -> usize {
        if self.hot_threshold == u32::MAX {
            return 0;
        }
        self.jit_table
            .iter()
            .enumerate()
            .filter(|(pid, slot)| {
                let Some(entry) = slot.as_ref() else {
                    return false;
                };
                if entry.disabled || entry.compiled.is_some() || entry.bg_pending {
                    return false;
                }
                self.protos
                    .get(*pid)
                    .is_some_and(|p| !p.is_dead() && p.hotness >= self.hot_threshold)
            })
            .count()
    }

    /// Formats the detailed `JITSTATS=1` summary report, if enabled.
    pub fn format_jit_detail_stats(&self) -> Option<String> {
        self.jit_detail_stats_snapshot().map(|s| {
            use std::fmt::Write as _;
            let mut out = s.format_summary();
            let _ = writeln!(out, "jit_compile_panics={}", self.stats.jit_compile_panics);
            out
        })
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn jit_detail_mut(&mut self) -> &mut JitDetailStats {
        self.jit_detail_stats
            .get_or_insert_with(|| Box::new(JitDetailStats::default()))
    }

    #[cfg(feature = "jit")]
    pub(crate) fn proto_display_name(&self, proto_id: u32) -> String {
        self.protos
            .get(proto_id as usize)
            .and_then(|p| p.name.as_deref())
            .unwrap_or("<anon>")
            .to_owned()
    }

    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_fn_replaced(
        detail: Option<&mut JitDetailStats>,
        proto_id: u32,
        reason: ReplaceReason,
    ) {
        if let Some(d) = detail {
            d.mark_fn_replaced(proto_id, reason);
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn mark_jit_osr_replaced(
        detail: Option<&mut JitDetailStats>,
        proto_id: u32,
        entry_pc: u32,
        boxed_key: Option<&[u16]>,
        reason: ReplaceReason,
    ) {
        if let Some(d) = detail {
            d.mark_osr_replaced(proto_id, entry_pc, boxed_key, reason);
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_compile_install(
        &mut self,
        proto_id: u32,
        tier: CompiledCodeKind,
        compile_ns: u64,
        code_bytes: usize,
        replace_reason: ReplaceReason,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        self.jit_detail_mut().record_compile_install(
            proto_id,
            name,
            tier,
            compile_ns,
            code_bytes,
            replace_reason,
        );
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_osr_install(
        &mut self,
        proto_id: u32,
        entry_pc: u32,
        boxed_key: Option<Box<[u16]>>,
        compile_ns: u64,
        code_bytes: usize,
        replace_reason: ReplaceReason,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        self.jit_detail_mut().record_osr_install(
            proto_id,
            name,
            entry_pc,
            boxed_key,
            compile_ns,
            code_bytes,
            replace_reason,
        );
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_jit_fn_run(&mut self, proto_id: u32) {
        if !self.jit_stats_enabled {
            return;
        }
        if let Some(d) = self.jit_detail_stats.as_deref_mut() {
            d.record_fn_run(proto_id);
        }
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_jit_osr_run(
        &mut self,
        proto_id: u32,
        entry_pc: u32,
        boxed_key: Option<&[u16]>,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        if let Some(d) = self.jit_detail_stats.as_deref_mut() {
            d.record_osr_run(proto_id, entry_pc, boxed_key);
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_osr_event(&mut self, proto_id: u32, pc: u32, reason: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        self.jit_detail_mut()
            .record_osr_event(proto_id, &name, pc, reason);
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_uncompiled_call(&mut self, caller_proto: u32, callee_proto: u32) {
        if !self.jit_stats_enabled {
            return;
        }
        let caller_name = self.proto_display_name(caller_proto);
        let callee_name = self.proto_display_name(callee_proto);
        let last_hotness = self
            .protos
            .get(callee_proto as usize)
            .map_or(0, |p| u64::from(p.hotness));
        let last_tier = self
            .jit_table
            .get(callee_proto as usize)
            .and_then(Option::as_ref)
            .filter(|e| !e.disabled && e.compiled.is_some())
            .map_or(JitTierKind::Interpreter, |e| match e.tier {
                JitCodeTier::Baseline => JitTierKind::Baseline,
                JitCodeTier::CraneliftFast | JitCodeTier::CraneliftSpeed => JitTierKind::Optimized,
            });
        let detail = self.jit_detail_mut();
        detail.note_proto_name(caller_proto, &caller_name);
        detail.note_proto_name(callee_proto, &callee_name);
        let entry = detail
            .snapshot
            .uncompiled_calls
            .entry((caller_proto, callee_proto))
            .or_insert(UncompiledCallStat {
                count: 0,
                last_hotness,
                last_tier,
            });
        entry.count = entry.count.saturating_add(1);
        entry.last_hotness = last_hotness;
        entry.last_tier = last_tier;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_unsupported_op(&mut self, proto_id: u32, op: crate::bytecode::OpCode) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        let dbg = format!("{op:?}");
        let end = dbg.find([' ', '{', '(']).unwrap_or(dbg.len());
        let op_name = dbg[..end].to_owned();
        let detail = self.jit_detail_mut();
        detail.note_proto_name(proto_id, &name);
        *detail
            .snapshot
            .unsupported_ops
            .entry((proto_id, op_name))
            .or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_prop_miss(
        &mut self,
        proto_id: u32,
        ic_idx: u16,
        kind: PropAccessKind,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        let shapes = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.ic(ic_idx as usize))
            .map_or(0, crate::ic::PropertyIc::shape_count);
        let detail = self.jit_detail_mut();
        detail.note_proto_name(proto_id, &name);
        let entry = detail
            .snapshot
            .prop_misses
            .entry((proto_id, kind))
            .or_default();
        entry.count = entry.count.saturating_add(1);
        if shapes > entry.max_shapes {
            entry.max_shapes = shapes;
        }
        entry.total_shapes = entry.total_shapes.saturating_add(shapes as u64);
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_keyed_access(
        &mut self,
        proto_id: u32,
        op: KeyedAccessOp,
        key: JsValue,
    ) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        let key_kind = if key.as_int().is_some() {
            KeyKind::Int
        } else if let Some(h) = key.as_handle() {
            match h.kind() {
                HeapKind::String => KeyKind::String,
                HeapKind::Symbol => KeyKind::Symbol,
                _ => KeyKind::Other,
            }
        } else {
            KeyKind::Other
        };
        let detail = self.jit_detail_mut();
        detail.note_proto_name(proto_id, &name);
        *detail
            .snapshot
            .keyed_accesses
            .entry((proto_id, op, key_kind))
            .or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_builtin_exit(&mut self, proto_id: u32, builtin_name: String) {
        if !self.jit_stats_enabled {
            return;
        }
        let name = self.proto_display_name(proto_id);
        let detail = self.jit_detail_mut();
        detail.note_proto_name(proto_id, &name);
        *detail
            .snapshot
            .builtin_exits
            .entry((proto_id, builtin_name))
            .or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn set_jit_reentry_caller(&mut self, caller: &'static str) -> &'static str {
        let prev = self.jit_reentry_caller;
        if self.jit_stats_enabled {
            self.jit_reentry_caller = caller;
        }
        prev
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn restore_jit_reentry_caller(&mut self, prev: &'static str) {
        if self.jit_stats_enabled {
            self.jit_reentry_caller = prev;
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_no_direct_target_reason(&mut self, reason: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        let detail = self.jit_detail_mut();
        *detail.no_direct_target_by_reason.entry(reason).or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_reentry_caller(&mut self, caller: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        let detail = self.jit_detail_mut();
        *detail.reentry_by_caller.entry(caller).or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_single_op(&mut self, op_name: &'static str, typed: Option<String>) {
        if !self.jit_stats_enabled {
            return;
        }
        let detail = self.jit_detail_mut();
        *detail.single_op_counts.entry(op_name).or_insert(0) += 1;
        if let Some(sig) = typed {
            *detail.single_op_typed_counts.entry(sig).or_insert(0) += 1;
        }
    }

    #[cfg(feature = "jit")]
    pub(crate) fn record_ic_miss_reason(&mut self, reason: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        let detail = self.jit_detail_mut();
        *detail.ic_miss_by_reason.entry(reason).or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_jit_runtime_call(&mut self, helper: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        self.record_jit_runtime_call_slow(helper);
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn record_jit_runtime_call_slow(&mut self, helper: &'static str) {
        let detail = self.jit_detail_mut();
        *detail.runtime_helper_calls.entry(helper).or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_jit_add_slow_pair(&mut self, a: &'static str, b: &'static str) {
        if !self.jit_stats_enabled {
            return;
        }
        self.record_jit_add_slow_pair_slow(a, b);
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn record_jit_add_slow_pair_slow(&mut self, a: &'static str, b: &'static str) {
        let detail = self.jit_detail_mut();
        *detail.jit_add_slow_pairs.entry((a, b)).or_insert(0) += 1;
    }

    #[cfg(feature = "jit")]
    pub(crate) fn describe_native_callable(
        &self,
        callee: JsValue,
        id: crate::NativeFnId,
    ) -> String {
        let js_name = callee.as_handle().and_then(|h| {
            self.heap
                .get_own_property(h, "name", &self.shapes)
                .and_then(|v| v.as_handle())
                .and_then(|sh| self.heap.get_string(sh))
                .map(std::borrow::Cow::into_owned)
        });
        match self.natives.get(id.0 as usize) {
            Some(NativeCallable::Builtin(_, Some(bid))) => format!("{bid:?}"),
            Some(NativeCallable::Builtin(_, None)) => match js_name {
                Some(n) if !n.is_empty() => format!("Builtin({n})"),
                _ => "Builtin".to_owned(),
            },
            Some(NativeCallable::Host(_)) => "Host".to_owned(),
            Some(NativeCallable::HostMethod(_)) => "HostMethod".to_owned(),
            Some(NativeCallable::HostWithData(_)) => "HostWithData".to_owned(),
            Some(NativeCallable::HostMethodFast { .. }) => "HostMethodFast".to_owned(),
            Some(NativeCallable::HostGetterFast { .. }) => "HostGetterFast".to_owned(),
            Some(NativeCallable::HostCtor { .. }) => "HostCtor".to_owned(),
            Some(NativeCallable::BuiltinCtor { .. }) => match js_name {
                Some(n) if !n.is_empty() => format!("BuiltinCtor({n})"),
                _ => "BuiltinCtor".to_owned(),
            },
            Some(NativeCallable::Bound { .. }) => "Bound".to_owned(),
            Some(NativeCallable::Wrapped { .. }) => "Wrapped".to_owned(),
            Some(NativeCallable::PromiseResolve { .. }) => "PromiseResolve".to_owned(),
            Some(NativeCallable::PromiseReject { .. }) => "PromiseReject".to_owned(),
            Some(NativeCallable::PromiseAllFulfill { .. }) => "PromiseAllFulfill".to_owned(),
            Some(_) => "NativeCallable".to_owned(),
            None => format!("NativeFn({})", id.0),
        }
    }

    #[inline]
    fn record_gc_reason(&mut self, reason: GcReason) {
        match reason {
            GcReason::Threshold => {
                self.stats.gc_req_threshold = self.stats.gc_req_threshold.saturating_add(1);
            }
            GcReason::OverLimit => {
                self.stats.gc_req_over_limit = self.stats.gc_req_over_limit.saturating_add(1);
            }
            GcReason::Buffer => {
                self.stats.gc_req_buffer = self.stats.gc_req_buffer.saturating_add(1);
            }
            GcReason::Embedder => {
                self.stats.gc_req_embedder = self.stats.gc_req_embedder.saturating_add(1);
            }
            #[cfg(feature = "jit")]
            GcReason::CodeReclaim => {
                self.stats.gc_req_code_reclaim = self.stats.gc_req_code_reclaim.saturating_add(1);
            }
        }
    }

    /// Collects all GC roots and runs a full major mark-sweep collection, also reclaiming
    /// unreachable `FunctionProto`s, `proto_str_cache` rows, `template_cache` entries,
    /// and dead `NativeCallable` / `native_props` / `native_protos` entries.
    pub fn collect_garbage(&mut self) -> usize {
        self.collect_garbage_with_reason(GcReason::Embedder)
    }

    /// Collects all GC roots and runs a full major mark-sweep collection, attributing the
    /// cycle to `reason` in [`VmStats`].
    pub(crate) fn collect_garbage_with_reason(&mut self, reason: GcReason) -> usize {
        self.bump_global_struct_epoch();
        self.record_gc_reason(reason);
        #[cfg(feature = "jit")]
        self.flush_direct_call_runs();
        let start = std::time::Instant::now();
        self.sync_and_clear_fast_array_iters();
        self.atom_str_cache.clear();
        self.clear_shape_enum_arrays();
        let mut roots = std::mem::take(&mut self.gc_roots_scratch);
        self.gather_gc_roots(&mut roots, false);
        let mut live_protos = vec![false; self.protos.len()];
        let mut live_eval_ids = crate::fxhash::FxHashSet::default();
        let mut live_natives = vec![false; self.natives.len()];
        let mut live_dropped_realms = vec![false; self.realms.len()];
        let mut live_continuations = crate::fxhash::FxHashSet::default();
        for task in &self.microtasks {
            if let Microtask::ResumeAsync {
                continuation_id, ..
            } = task
            {
                live_continuations.insert(*continuation_id);
            }
        }
        self.flush_last_regexp_match_meta();
        let protos = &self.protos;
        let frames = &self.frames;
        let async_continuations = &self.async_continuations;
        let pending_error_frames = &self.pending_error_frames;
        let proto_str_cache = &self.proto_str_cache;
        let eval_templates = &self.eval_templates;
        let realms = &self.realms;
        let native_realms = &self.native_realms;
        let private_bags = &self.private_bags;
        let microtasks = &self.microtasks;
        let has_dropped_realms = realms
            .iter()
            .any(|s| s.is_collectable() && s.state.is_some());
        let native_tables = crate::heap::NativeGcTables {
            natives: &self.natives,
            native_props: &self.native_props,
            native_protos: &self.native_protos,
            instance_protos: &self.instance_protos,
            async_continuations: &self.async_continuations,
            regexp_match_slots: &self.regexp_match_slots,
        };
        let (reclaimed, pending_finalizers) = self.heap.collect_garbage_with_proto_roots(
            &roots,
            &self.array_props,
            &native_tables,
            &mut live_continuations,
            |live_fn_protos,
             live_fn_eval_ids,
             live_native_ids,
             live_fn_realms,
             weak,
             worklist,
             live_continuations| {
                let mut proto_stack: Vec<u32> = Vec::new();
                let mut mark_proto = |pid: u32| {
                    let idx = pid as usize;
                    if let Some(flag) = live_protos.get_mut(idx)
                        && !*flag
                    {
                        *flag = true;
                        proto_stack.push(pid);
                    }
                };
                let mut mark_eval_id = |eid: u64, out: &mut Vec<Handle>| {
                    if eid != 0
                        && live_eval_ids.insert(eid)
                        && let Some(sites) = eval_templates.get(&eid)
                    {
                        for &tpl_h in sites.values() {
                            out.push(tpl_h);
                        }
                    }
                };
                let mut mark_dropped_realm = |rid: RealmId, out: &mut Vec<Handle>| {
                    let idx = rid.index as usize;
                    if let Some(flag) = live_dropped_realms.get_mut(idx)
                        && !*flag
                        && let Some(slot) = realms.get(idx)
                        && slot.generation == rid.generation
                        && slot.is_collectable()
                        && let Some(state) = slot.state.as_deref()
                    {
                        *flag = true;
                        state.trace_roots(&mut |_, val: JsValue| {
                            if let Some(h) = val.as_handle() {
                                out.push(h);
                            }
                        });
                    }
                };
                for idx in 0..frames.len() {
                    if let Some(frame) = frames.get(idx) {
                        mark_proto(frame.proto_id);
                    }
                    if let Some(extras) = frames.extras(idx) {
                        mark_eval_id(extras.eval_id, worklist);
                        if has_dropped_realms && let Some(rid) = extras.caller_realm {
                            mark_dropped_realm(rid, worklist);
                        }
                    }
                }
                if has_dropped_realms {
                    for task in microtasks {
                        if let Microtask::RunReaction { realm, .. } = *task {
                            mark_dropped_realm(realm, worklist);
                        }
                    }
                }
                for cid in live_continuations {
                    if let Some(cont) = async_continuations.get(cid) {
                        mark_proto(cont.frame.frame.proto_id);
                        if let Some(eid) = cont.frame.extras.as_ref().map(|e| e.eval_id) {
                            mark_eval_id(eid, worklist);
                        }
                        if has_dropped_realms {
                            mark_dropped_realm(cont.realm, worklist);
                        }
                    }
                }
                if let PendingErrorFrames::Captured(Some(frames)) = pending_error_frames {
                    frames.trace_protos(&mut |pid| mark_proto(pid));
                }
                for &pid in live_fn_protos {
                    mark_proto(pid);
                }
                for &eid in live_fn_eval_ids {
                    mark_eval_id(eid, worklist);
                }
                for &nid in live_native_ids {
                    if let Some(flag) = live_natives.get_mut(nid as usize) {
                        *flag = true;
                    }
                    if has_dropped_realms && let Some(&rid) = native_realms.get(nid as usize) {
                        mark_dropped_realm(rid, worklist);
                    }
                }
                if has_dropped_realms {
                    for &rid in live_fn_realms {
                        mark_dropped_realm(rid, worklist);
                    }
                    for (idx, slot) in realms.iter().enumerate() {
                        if slot.is_collectable()
                            && let Some(state) = slot.state.as_deref()
                            && (state.pending_modules.has_waiters()
                                || state
                                    .global_this
                                    .as_handle()
                                    .is_some_and(|h| weak.is_live(h.index())))
                        {
                            mark_dropped_realm(
                                RealmId {
                                    index: idx as u32,
                                    generation: slot.generation,
                                },
                                worklist,
                            );
                        }
                    }
                }
                drop(mark_dropped_realm);
                drop(mark_proto);
                drop(mark_eval_id);
                // Keep private-member bags alive whenever their owning built-in subclass is live.
                if !private_bags.is_empty() {
                    for (&k, &bag) in private_bags {
                        if weak.is_live(k.index()) && !weak.is_live(bag.index()) {
                            worklist.push(bag);
                        }
                    }
                }
                // Transitive closure over nested `MakeClosure` references and eval callers in live protos.
                while let Some(pid) = proto_stack.pop() {
                    if let Some(proto) = protos.get(pid as usize) {
                        for &child in proto.child_protos.iter() {
                            if let Some(flag) = live_protos.get_mut(child as usize)
                                && !*flag
                            {
                                *flag = true;
                                proto_stack.push(child);
                            }
                        }
                        if let Some(caller) =
                            proto.script_origin.as_deref().and_then(|o| o.eval_caller)
                            && let Some(flag) = live_protos.get_mut(caller.proto_id as usize)
                            && !*flag
                        {
                            *flag = true;
                            proto_stack.push(caller.proto_id);
                        }
                    }
                }
                // Root `proto_str_cache` entries only for live protos.
                for &pid_u32 in &self.live_protos {
                    let pid = pid_u32 as usize;
                    if !live_protos.get(pid).copied().unwrap_or(false) {
                        continue;
                    }
                    if let Some(row) = proto_str_cache.get(pid) {
                        for h in row.iter().copied().flatten() {
                            worklist.push(h);
                        }
                    }
                }
            },
        );
        roots.clear();
        self.gc_roots_scratch = roots;
        self.eval_templates
            .retain(|eid, _| live_eval_ids.contains(eid));
        self.young_template_handles.clear();
        self.async_continuations
            .retain(|cid, _| live_continuations.contains(cid));
        // Reclaim dropped realms that were not reached during this full GC.
        if has_dropped_realms {
            let cur_idx = self.current_realm.index as usize;
            for (idx, slot) in self.realms.iter_mut().enumerate() {
                if idx != cur_idx
                    && slot.is_collectable()
                    && slot.state.is_some()
                    && !live_dropped_realms.get(idx).copied().unwrap_or(false)
                {
                    slot.state = None;
                    slot.data = None;
                    slot.generation = slot.generation.wrapping_add(1);
                }
            }
        }
        let heap_before = self.heap.live_bytes().saturating_add(reclaimed);
        let ext_before = self.heap.external_bytes();
        let max_heap = self.heap.max_heap_bytes();
        let high_heap = max_heap > 0 && self.heap.live_bytes() > max_heap.saturating_mul(7) / 8;
        let script_cap = self.script_cache_cap();
        let evicted_scripts = if !self.script_cache.is_empty()
            && (high_heap || self.script_cache_total_bytes() > script_cap)
        {
            self.evict_script_cache_with_liveness(Some(&live_protos), high_heap)
        } else {
            0
        };
        // Pin all prototypes belonging to remaining live ScriptCache entries (plus their
        // transitive `MakeClosure` children such as lazily materialized functions).
        if !self.script_cache.is_empty() {
            let mut pin_stack: Vec<u32> = Vec::new();
            for pid in self.script_cache.pinned_proto_ids() {
                let idx = pid as usize;
                if let Some(flag) = live_protos.get_mut(idx)
                    && !*flag
                {
                    *flag = true;
                    if let Some(row) = self.proto_str_cache.get_mut(idx) {
                        row.fill(None);
                    }
                    pin_stack.push(pid);
                }
            }
            while let Some(pid) = pin_stack.pop() {
                if let Some(proto) = self.protos.get(pid as usize) {
                    for op in proto.code.iter() {
                        if let OpCode::MakeClosure {
                            proto_id: child, ..
                        } = *op
                            && let Some(flag) = live_protos.get_mut(child as usize)
                            && !*flag
                        {
                            *flag = true;
                            if let Some(row) = self.proto_str_cache.get_mut(child as usize) {
                                row.fill(None);
                            }
                            pin_stack.push(child);
                        }
                    }
                }
            }
        }
        self.reclaim_dead_protos(&live_protos);
        self.sync_validity_cell_bytes();
        self.sync_script_cache_bytes();
        #[cfg(debug_assertions)]
        self.debug_audit_external_bytes();
        let ext_freed = ext_before.saturating_sub(self.heap.external_bytes());
        if ext_freed > 0 {
            self.heap.update_full_trigger_after_external_reclaim(
                reclaimed,
                ext_freed,
                heap_before.saturating_add(ext_before),
            );
        }
        self.reclaim_dead_natives(&live_natives);
        self.finish_gc_sweep(pending_finalizers, false);
        let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        #[cfg(feature = "jit")]
        if !self.reclaiming_code {
            self.record_jit_code_usage_epoch();
            self.code_age_epoch = self.code_age_epoch.saturating_add(1);
        }
        self.stats.gc_full_count = self.stats.gc_full_count.saturating_add(1);
        self.stats.gc_full_time_ns = self.stats.gc_full_time_ns.saturating_add(elapsed_ns);
        self.stats.gc_last_full_live_bytes = self.heap.live_bytes();
        if high_heap && evicted_scripts > 0 {
            return reclaimed.saturating_add(self.collect_garbage_with_reason(reason));
        }
        reclaimed
    }

    /// Runs a young-generation minor GC when eligible, otherwise falls back to major GC.
    #[cfg(test)]
    pub(crate) fn collect_garbage_auto(&mut self) -> usize {
        self.collect_garbage_auto_with_reason(GcReason::Threshold)
    }

    /// Runs a young-generation minor GC when eligible, otherwise falls back to major GC,
    /// attributing the cycle to `reason` in [`VmStats`].
    pub(crate) fn collect_garbage_auto_with_reason(&mut self, reason: GcReason) -> usize {
        if !(cfg!(feature = "gc-poison") && self.heap.gc_stress()) && self.heap.can_minor_collect()
        {
            self.bump_global_struct_epoch();
            self.remember_root_global_this();
            self.record_gc_reason(reason);
            let start = std::time::Instant::now();
            let mut roots = std::mem::take(&mut self.gc_roots_scratch);
            self.gather_gc_roots(&mut roots, true);
            self.flush_last_regexp_match_meta();
            self.sync_and_clear_fast_array_iters();
            let reclaimed = self.heap.collect_minor_garbage(
                &roots,
                &self.array_props,
                &self.instance_protos,
                &self.natives,
                &self.regexp_match_slots,
            );
            roots.clear();
            self.gc_roots_scratch = roots;
            self.finish_gc_sweep(Vec::new(), true);
            let elapsed_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            self.stats.gc_minor_count = self.stats.gc_minor_count.saturating_add(1);
            self.stats.gc_minor_time_ns = self.stats.gc_minor_time_ns.saturating_add(elapsed_ns);
            reclaimed
        } else {
            self.collect_garbage_with_reason(reason)
        }
    }

    /// Runs a single minor GC (when GC is enabled) and returns a timing and root-count breakdown.
    pub fn minor_gc_profile_once(&mut self) -> Option<MinorGcProfile> {
        if self.heap.max_heap_bytes() == 0 {
            return None;
        }
        self.record_gc_reason(GcReason::Embedder);
        let dirty_str_cache_protos = self.dirty_str_cache_protos.len();
        let dirty_native_props = self.dirty_native_props.len();
        let dirty_native_protos = self.dirty_native_protos.len();
        let dirty_natives = self.dirty_natives.len();

        let t0 = std::time::Instant::now();
        let mut roots = std::mem::take(&mut self.gc_roots_scratch);
        roots.clear();
        let mut roots_proto_str_cache = 0usize;
        let mut roots_native_props = 0usize;
        let mut roots_native_protos = 0usize;
        let mut roots_natives = 0usize;
        self.visit_gc_roots(true, |group, v| {
            match group {
                "proto_str_cache" => roots_proto_str_cache += 1,
                "native_props" => roots_native_props += 1,
                "native_protos" => roots_native_protos += 1,
                "natives" => roots_natives += 1,
                _ => {}
            }
            roots.push(v);
        });
        let total_roots = roots.len();
        let t1 = std::time::Instant::now();
        self.bump_global_struct_epoch();
        self.remember_root_global_this();
        self.flush_last_regexp_match_meta();
        self.sync_and_clear_fast_array_iters();
        let reclaimed = self.heap.collect_minor_garbage(
            &roots,
            &self.array_props,
            &self.instance_protos,
            &self.natives,
            &self.regexp_match_slots,
        );
        let t2 = std::time::Instant::now();
        roots.clear();
        self.gc_roots_scratch = roots;
        self.finish_gc_sweep(Vec::new(), true);
        let t3 = std::time::Instant::now();

        let to_ns = |d: std::time::Duration| d.as_nanos().min(u64::MAX as u128) as u64;
        let total_ns = to_ns(t3.duration_since(t0));
        self.stats.gc_minor_count = self.stats.gc_minor_count.saturating_add(1);
        self.stats.gc_minor_time_ns = self.stats.gc_minor_time_ns.saturating_add(total_ns);
        Some(MinorGcProfile {
            total_ns,
            roots_ns: to_ns(t1.duration_since(t0)),
            collect_ns: to_ns(t2.duration_since(t1)),
            finish_ns: to_ns(t3.duration_since(t2)),
            total_roots,
            dirty_str_cache_protos,
            dirty_native_props,
            dirty_native_protos,
            dirty_natives,
            roots_proto_str_cache,
            roots_native_props,
            roots_native_protos,
            roots_natives,
            reclaimed,
        })
    }

    /// Copies `used` into `last_used_epoch` for every currently compiled JIT/OSR entry.
    #[cfg(feature = "jit")]
    pub(crate) fn record_jit_code_usage_epoch(&mut self) {
        let epoch = self.code_age_epoch;
        for entry in self.jit_table.iter_mut().flatten() {
            if entry.compiled.is_some() && entry.used {
                entry.last_used_epoch = epoch;
            }
        }
        for entry in self.osr_unboxed_cache.values_mut() {
            if entry.compiled.is_some() && entry.used {
                entry.last_used_epoch = epoch;
            }
        }
        for entry in self.osr_boxed_cache.values_mut() {
            if entry.compiled.is_some() && entry.used {
                entry.last_used_epoch = epoch;
            }
        }
    }

    /// Reclaims dead and cold executable JIT code when the code cache is full or above 3/4.
    ///
    /// Never runs recursively during its own full GC. Triggered either on the first clean-up
    /// after `code_cache_full` / after an external full GC (which runs one full GC in step 2),
    /// or by the retry timer via `code_reclaim_due` (which only evicts cold code). When all
    /// live code is hot and nothing is released, keeps `code_cache_full` set and doubles the
    /// timer wait up to 8 seconds.
    #[cfg(feature = "jit")]
    pub(crate) fn reclaim_code(&mut self) {
        if self.reclaiming_code {
            return;
        }
        let max_bytes = self.code_arena.max_bytes();
        let alloc_before = self.code_arena.allocated_bytes();
        let over_three_quarters =
            max_bytes > 0 && alloc_before.saturating_mul(4) >= max_bytes.saturating_mul(3);
        if !self.code_reclaim_first_full_pending
            && !self.code_reclaim_due
            && !self.code_cache_full
            && !over_three_quarters
        {
            return;
        }
        let first_full_trigger = self.code_reclaim_first_full_pending;
        let full_gc_trigger = self.code_reclaim_ran_for_full_gc != Some(self.heap.full_gc_runs());
        let timer_trigger = self.code_reclaim_due;
        if !first_full_trigger && !full_gc_trigger && !timer_trigger {
            return;
        }
        self.code_reclaim_first_full_pending = false;
        self.code_reclaim_due = false;
        let run_full_gc = first_full_trigger;

        self.reclaiming_code = true;
        self.code_cleanup_epoch = self.code_cleanup_epoch.saturating_add(1);
        let cleanup_epoch = self.code_cleanup_epoch;
        self.stats.jit_code_cleanups = self.stats.jit_code_cleanups.saturating_add(1);
        let slabs_before = self.code_arena.slab_count();

        // Step 2: run one full GC only for the first-full trigger; post-GC and timer clean-ups skip GC.
        if run_full_gc {
            self.collect_garbage_with_reason(GcReason::CodeReclaim);
        }
        self.code_reclaim_ran_for_full_gc = Some(self.heap.full_gc_runs());
        self.clear_retired_jit_if_idle_raw();
        self.code_arena.release_unused_slab();

        // Record the current age epoch for every entry seen in use before clearing `used`.
        self.record_jit_code_usage_epoch();
        // Fold direct-call run counts into `fast_execs` and `JITSTATS` before scoring slabs.
        self.flush_direct_call_runs();

        let jit_active = self.jit_code_active();
        let on_stack_protos: crate::fxhash::FxHashSet<u32> = if jit_active {
            let mut set: crate::fxhash::FxHashSet<u32> =
                self.frames.iter().map(|f| f.proto_id).collect();
            if let Some(ctx) = self.jit_ctx.as_deref()
                && ctx.proto_id != u32::MAX
            {
                set.insert(ctx.proto_id);
            }
            set
        } else {
            crate::fxhash::FxHashSet::default()
        };

        // Step 3: if still above 1/2 of the limit, evict slabs ordered by
        // (max_runs, newest entry age, live bytes) ascending until projected use is at or below 1/2.
        // Slabs holding frequently-run functions are kept while slabs with few-run functions
        // are evicted first. Never evict script cache entries, source text, or bytecode on
        // native code pressure.
        if max_bytes > 0 && self.code_arena.allocated_bytes().saturating_mul(2) > max_bytes {
            enum EvictTarget {
                WholeFn(usize),
                OsrUnboxed((u32, u32)),
                OsrBoxed((u32, u32, Box<[u16]>)),
            }

            let mut slabs: FxHashMap<usize, (u64, u32, usize, Vec<EvictTarget>)> =
                FxHashMap::default();
            for (pid, slot) in self.jit_table.iter().enumerate() {
                if let Some(entry) = slot.as_ref()
                    && let Some(compiled) = entry.compiled.as_ref()
                {
                    let slot_entry = slabs
                        .entry(compiled.slab_id())
                        .or_insert_with(|| (0, 0, 0, Vec::new()));
                    slot_entry.0 = slot_entry.0.max(entry.last_used_epoch);
                    slot_entry.1 = slot_entry.1.max(entry.fast_execs);
                    slot_entry.2 = slot_entry.2.saturating_add(compiled.mapped_size());
                    slot_entry.3.push(EvictTarget::WholeFn(pid));
                }
            }
            for (key, entry) in &self.osr_unboxed_cache {
                if let Some(compiled) = entry.compiled.as_ref() {
                    let slot_entry = slabs
                        .entry(compiled.slab_id())
                        .or_insert_with(|| (0, 0, 0, Vec::new()));
                    slot_entry.0 = slot_entry.0.max(entry.last_used_epoch);
                    slot_entry.1 = slot_entry.1.max(entry.fast_execs);
                    slot_entry.2 = slot_entry.2.saturating_add(compiled.mapped_size());
                    slot_entry.3.push(EvictTarget::OsrUnboxed(*key));
                }
            }
            for (key, entry) in &self.osr_boxed_cache {
                if let Some(compiled) = entry.compiled.as_ref() {
                    let slot_entry = slabs
                        .entry(compiled.slab_id())
                        .or_insert_with(|| (0, 0, 0, Vec::new()));
                    slot_entry.0 = slot_entry.0.max(entry.last_used_epoch);
                    slot_entry.1 = slot_entry.1.max(entry.fast_execs);
                    slot_entry.2 = slot_entry.2.saturating_add(compiled.mapped_size());
                    slot_entry.3.push(EvictTarget::OsrBoxed(key.clone()));
                }
            }

            let current_age = self.code_age_epoch;
            let mut ordered: Vec<(u64, u32, usize, Vec<EvictTarget>)> = slabs
                .into_values()
                .filter(|(newest_age, _, _, entries)| {
                    !entries.is_empty() && *newest_age < current_age
                })
                .collect();
            ordered.sort_by_key(|(newest_age, max_runs, live_bytes, _)| {
                (*max_runs, *newest_age, *live_bytes)
            });

            let mut retired_evicted_bytes: usize = 0;
            for (_, _, _, slab_entries) in ordered {
                let projected_bytes = self
                    .code_arena
                    .allocated_bytes()
                    .saturating_sub(retired_evicted_bytes);
                if projected_bytes.saturating_mul(2) <= max_bytes {
                    break;
                }
                for item in slab_entries {
                    match item {
                        EvictTarget::WholeFn(pid) => {
                            let mut evicted = false;
                            if let Some(Some(entry)) = self.jit_table.get_mut(pid)
                                && let Some(compiled_ref) = entry.compiled.as_ref()
                            {
                                let retire = jit_active && on_stack_protos.contains(&(pid as u32));
                                if retire {
                                    retired_evicted_bytes = retired_evicted_bytes
                                        .saturating_add(compiled_ref.mapped_size());
                                }
                                Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    None,
                                    retire,
                                    &mut self.jit_retired_code,
                                );
                                entry.optimized = false;
                                entry.fast_execs = 0;
                                entry.eviction_count = entry.eviction_count.saturating_add(1);
                                entry.used = false;
                                entry.evicted_in_cleanup_epoch = Some(cleanup_epoch);
                                entry.no_room_cleanup_epoch = None;
                                evicted = true;
                            }
                            if let Some(target) = self.jit_direct_targets.get_mut(pid) {
                                *target = crate::jit::runtime::DirectCallTarget::default();
                            }
                            if evicted {
                                if let Some(proto) = self.protos.get_mut(pid) {
                                    proto.hotness = 0;
                                    proto.compile_countdown = 0;
                                }
                                if self.jit_stats_enabled {
                                    Self::mark_jit_fn_replaced(
                                        self.jit_detail_stats.as_deref_mut(),
                                        pid as u32,
                                        ReplaceReason::CodePressureEvict,
                                    );
                                }
                                self.stats.jit_code_evicted_fns =
                                    self.stats.jit_code_evicted_fns.saturating_add(1);
                            }
                        }
                        EvictTarget::OsrUnboxed(key) => {
                            let mut evicted = false;
                            if let Some(entry) = self.osr_unboxed_cache.get_mut(&key)
                                && let Some(compiled_ref) = entry.compiled.as_ref()
                            {
                                let retire = jit_active && on_stack_protos.contains(&key.0);
                                if retire {
                                    retired_evicted_bytes = retired_evicted_bytes
                                        .saturating_add(compiled_ref.mapped_size());
                                }
                                Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    None,
                                    retire,
                                    &mut self.jit_retired_code,
                                );
                                entry.optimized = false;
                                entry.fast_execs = 0;
                                entry.eviction_count = entry.eviction_count.saturating_add(1);
                                entry.used = false;
                                entry.evicted_in_cleanup_epoch = Some(cleanup_epoch);
                                entry.no_room_cleanup_epoch = None;
                                evicted = true;
                            }
                            if evicted {
                                if self.jit_stats_enabled {
                                    Self::mark_jit_osr_replaced(
                                        self.jit_detail_stats.as_deref_mut(),
                                        key.0,
                                        key.1,
                                        None,
                                        ReplaceReason::CodePressureEvict,
                                    );
                                }
                                self.stats.jit_code_evicted_fns =
                                    self.stats.jit_code_evicted_fns.saturating_add(1);
                            }
                        }
                        EvictTarget::OsrBoxed(key) => {
                            let mut evicted = false;
                            if let Some(entry) = self.osr_boxed_cache.get_mut(&key)
                                && let Some(compiled_ref) = entry.compiled.as_ref()
                            {
                                let retire = jit_active && on_stack_protos.contains(&key.0);
                                if retire {
                                    retired_evicted_bytes = retired_evicted_bytes
                                        .saturating_add(compiled_ref.mapped_size());
                                }
                                Self::cancel_entry_bg_job(&mut entry.bg_cancel);
                                Self::replace_jit_compiled(
                                    &mut entry.compiled,
                                    None,
                                    retire,
                                    &mut self.jit_retired_code,
                                );
                                entry.optimized = false;
                                entry.fast_execs = 0;
                                entry.eviction_count = entry.eviction_count.saturating_add(1);
                                entry.used = false;
                                entry.evicted_in_cleanup_epoch = Some(cleanup_epoch);
                                entry.no_room_cleanup_epoch = None;
                                evicted = true;
                            }
                            if evicted {
                                if self.jit_stats_enabled {
                                    Self::mark_jit_osr_replaced(
                                        self.jit_detail_stats.as_deref_mut(),
                                        key.0,
                                        key.1,
                                        Some(&key.2),
                                        ReplaceReason::CodePressureEvict,
                                    );
                                }
                                self.stats.jit_code_evicted_fns =
                                    self.stats.jit_code_evicted_fns.saturating_add(1);
                            }
                        }
                    }
                }
                self.invalidate_jit_code_ranges();
                self.code_arena.release_unused_slab();
            }
        }

        // Step 4: withdraw all remaining direct call targets and reset `used = false`
        // so the next call enters through Rust, sets `used = true`, and republishes.
        for slot in &mut self.jit_direct_targets {
            slot.fn_ptr = std::ptr::null();
            slot.construct_fn_ptr = std::ptr::null();
            slot.fast_fn_ptr = std::ptr::null();
        }
        for entry in self.jit_table.iter_mut().flatten() {
            entry.used = false;
        }
        for entry in self.osr_unboxed_cache.values_mut() {
            entry.used = false;
        }
        for entry in self.osr_boxed_cache.values_mut() {
            entry.used = false;
        }
        self.code_age_epoch = self.code_age_epoch.saturating_add(1);

        // Step 5: reset hotness for uncompiled functions that crossed a threshold while full.
        if self.code_cache_full {
            for (pid, proto) in self.protos.iter_mut().enumerate() {
                if !proto.is_dead() && proto.hotness > 0 {
                    let entry = self.jit_table.get(pid).and_then(Option::as_ref);
                    let has_code = entry.is_some_and(|e| e.compiled.is_some());
                    let evicted_this_cleanup =
                        entry.is_some_and(|e| e.evicted_in_cleanup_epoch == Some(cleanup_epoch));
                    if !has_code && !evicted_this_cleanup {
                        proto.hotness = 0;
                    }
                }
            }
        }

        self.clear_retired_jit_if_idle_raw();
        self.code_arena.release_unused_slab();
        let alloc_after = self.code_arena.allocated_bytes();
        let slabs_after = self.code_arena.slab_count();
        self.stats.jit_code_slabs_released = self
            .stats
            .jit_code_slabs_released
            .saturating_add(slabs_before.saturating_sub(slabs_after) as u64);
        self.stats.jit_code_bytes_in_use = alloc_after;

        self.last_code_reclaim_ms = self.jit_clock_now_ms();
        if alloc_after < alloc_before || slabs_after < slabs_before {
            self.code_cache_full = false;
            self.code_reclaim_first_full_pending = false;
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        } else if first_full_trigger {
            self.code_reclaim_wait_ms = CODE_RECLAIM_INITIAL_WAIT_MS;
        } else {
            self.code_reclaim_wait_ms = self
                .code_reclaim_wait_ms
                .saturating_mul(2)
                .min(CODE_RECLAIM_MAX_WAIT_MS);
        }
        self.reclaiming_code = false;
    }

    /// Fast inline guard for JIT trampolines: `true` when `gc_safepoint()`
    /// needs to run code reclamation or a heap collection.
    #[cfg(feature = "jit")]
    #[inline(always)]
    pub(crate) fn needs_gc_safepoint(&self) -> bool {
        self.heap.should_collect()
            || (!self.reclaiming_code
                && (self.code_reclaim_first_full_pending
                    || self.code_reclaim_due
                    || self.code_cache_full
                    || (self.code_arena.max_bytes() > 0
                        && self.code_arena.allocated_bytes().saturating_mul(4)
                            >= self.code_arena.max_bytes().saturating_mul(3))))
    }

    /// Fast inline guard: `true` when `gc_safepoint()` has work to do.
    #[inline(always)]
    pub(crate) fn needs_safepoint(&self) -> bool {
        #[cfg(feature = "jit")]
        {
            self.needs_gc_safepoint() || !self.jit_direct_promote_queue.is_empty()
        }
        #[cfg(not(feature = "jit"))]
        {
            self.heap.should_collect()
        }
    }

    /// Runs a GC safepoint, collecting if needed and enforcing `max_heap_bytes`.
    pub(crate) fn gc_safepoint(&mut self) -> EcmaResult<()> {
        #[cfg(feature = "jit")]
        if !self.jit_direct_promote_queue.is_empty() {
            self.flush_hot_direct_call_runs();
        }
        #[cfg(feature = "jit")]
        if !self.reclaiming_code
            && (self.code_reclaim_first_full_pending
                || self.code_reclaim_due
                || self.code_cache_full
                || self.code_arena.max_bytes() > 0
                    && self.code_arena.allocated_bytes().saturating_mul(4)
                        >= self.code_arena.max_bytes().saturating_mul(3))
        {
            self.reclaim_code();
        }
        if !self.heap.should_collect() {
            return Ok(());
        }
        self.collect_garbage_auto_with_reason(GcReason::Threshold);
        if self.heap.over_limit() {
            self.collect_garbage_with_reason(GcReason::OverLimit);
            if self.heap.over_limit() {
                if self.evict_script_cache_with_liveness(None, true) > 0 {
                    self.collect_garbage_with_reason(GcReason::OverLimit);
                }
                if self.heap.over_limit() {
                    return Err(EcmaError::OutOfMemory);
                }
            }
        }
        Ok(())
    }

    /// Reserves `extra` bytes for an `ArrayBuffer` / `SharedArrayBuffer` / `TypedArray` backing
    /// store against `max_heap_bytes`, running a full GC with `roots` pinned if needed.
    ///
    /// Returns catchable `RangeError("Array buffer allocation failed")` if the allocation still
    /// does not fit after collection.
    pub(crate) fn reserve_buffer_bytes(
        &mut self,
        extra: usize,
        roots: &[JsValue],
    ) -> EcmaResult<()> {
        let cap = self.heap.max_heap_bytes();
        if self
            .heap
            .live_bytes()
            .checked_add(extra)
            .is_some_and(|total| total <= cap)
        {
            return Ok(());
        }
        let _ = self.with_temp_roots(roots, |vm| {
            vm.collect_garbage_with_reason(GcReason::Buffer);
            Ok::<(), EcmaError>(())
        });
        if self
            .heap
            .live_bytes()
            .checked_add(extra)
            .is_some_and(|total| total <= cap)
        {
            Ok(())
        } else {
            Err(EcmaError::RangeError(
                "Array buffer allocation failed".into(),
            ))
        }
    }

    /// Returns the GC-rooted handle for the string or BigInt constant `(proto_id, idx)`, caching it.
    #[inline]
    pub(crate) fn get_or_alloc_const_string(
        &mut self,
        proto_id: u32,
        idx: u32,
    ) -> EcmaResult<Handle> {
        let p_idx = proto_id as usize;
        let c_idx = idx as usize;
        if let Some(h) = self
            .proto_str_cache
            .get(p_idx)
            .and_then(|v| v.get(c_idx))
            .copied()
            .flatten()
        {
            return Ok(h);
        }
        let val = match self.protos.get(p_idx).and_then(|p| p.constants.get(c_idx)) {
            Some(Constant::BigInt(n)) => self.heap.alloc_js_bigint(n.clone())?,
            Some(Constant::String(s)) => {
                if s.len() == 1 && s.is_ascii() {
                    self.get_or_alloc_ascii_char(s.as_bytes()[0])?
                } else {
                    let s = s.to_string();
                    self.heap.alloc_string(s)?
                }
            }
            Some(Constant::Utf16String(units)) => {
                let units = units.clone();
                JsValue::from_handle(self.heap.alloc_utf16_string(&units)?)
            }
            _ => self.heap.alloc_string(String::new())?,
        };
        let handle = val
            .as_handle()
            .ok_or_else(|| EcmaError::TypeError("Expected heap constant handle".into()))?;
        if self.proto_str_cache.len() <= p_idx {
            self.proto_str_cache.resize_with(p_idx + 1, Vec::new);
        }
        let const_len = self
            .protos
            .get(p_idx)
            .map_or(c_idx + 1, |p| p.constants.len().max(c_idx + 1));
        let row = &mut self.proto_str_cache[p_idx];
        if row.len() < const_len {
            row.resize(const_len, None);
        }
        row[c_idx] = Some(handle);
        self.mark_str_cache_dirty(proto_id);
        Ok(handle)
    }

    /// Pre-allocates and records NaN-boxed `JsValue` bits for all `Constant::String` entries
    /// of `proto_id` in `proto.const_str_bits` so Tier-2 Cranelift code can embed them as
    /// immediate constants with no runtime lookup.
    #[cfg(feature = "jit")]
    pub(crate) fn ensure_proto_const_strs(&mut self, proto_id: u32) {
        let p_idx = proto_id as usize;
        let Some(proto) = self.protos.get(p_idx) else {
            return;
        };
        if proto.is_dead() {
            return;
        }
        let const_len = proto.constants.len();
        if proto.const_str_bits.len() == const_len && !proto.const_str_bits.is_empty() {
            return;
        }
        let constants = std::sync::Arc::clone(&proto.constants);
        if !constants.iter().any(|c| matches!(c, Constant::String(_))) {
            return;
        }
        let mut bits = vec![0u64; const_len];
        let mut any = false;
        for (idx, c) in constants.iter().enumerate() {
            let Constant::String(s) = c else {
                continue;
            };
            let handle = if let Some(h) = self
                .proto_str_cache
                .get(p_idx)
                .and_then(|row| row.get(idx))
                .copied()
                .flatten()
            {
                Some(h)
            } else if s.len() == 1 && s.is_ascii() {
                self.get_or_alloc_ascii_char(s.as_bytes()[0])
                    .ok()
                    .and_then(JsValue::as_handle)
            } else {
                self.heap.alloc_str(s).ok()
            };
            if let Some(h) = handle {
                bits[idx] = JsValue::from_handle(h).to_bits();
                any = true;
            }
        }
        if let Some(proto) = self.protos.get_mut(p_idx) {
            proto.const_str_bits = bits;
        }
        if any {
            self.dirty_const_str_protos.insert(proto_id);
        }
    }

    /// Reads a register from the active frame.
    #[inline]
    pub(crate) fn read_reg(&self, frame_idx: usize, reg: u16) -> JsValue {
        if frame_idx >= self.frames.len() {
            return JsValue::undefined();
        }
        self.frame_regs(frame_idx)
            .get(reg as usize)
            .copied()
            .unwrap_or_else(JsValue::undefined)
    }

    /// Writes a register in the active frame.
    #[inline]
    pub(crate) fn write_reg(&mut self, frame_idx: usize, reg: u16, val: JsValue) {
        if let Some(slot) = self.frame_regs_mut(frame_idx).get_mut(reg as usize) {
            *slot = val;
        }
    }

    /// Coerces `val` to a string using ES2024 `ToString` (delegating objects to
    /// `ToPrimitive(val, "string")` and rejecting `Symbol` with a `TypeError`).
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_js_string(&mut self, val: JsValue) -> EcmaResult<String> {
        let prim = if let Some(h) = val.as_handle()
            && !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.to_primitive_hint(val, "string")?
        } else {
            val
        };
        if let Some(h) = prim.as_handle()
            && h.kind() == HeapKind::Symbol
        {
            return Err(EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        Ok(self.format_value(prim))
    }

    /// Coerces `val` to a JS string [`JsValue`] using ES2024 `ToString`, preserving lone surrogates.
    #[allow(clippy::wrong_self_convention)]
    pub(crate) fn to_js_string_value(&mut self, val: JsValue) -> EcmaResult<JsValue> {
        let prim = if let Some(h) = val.as_handle()
            && !matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            ) {
            self.to_primitive_hint(val, "string")?
        } else {
            val
        };
        if let Some(h) = prim.as_handle() {
            match h.kind() {
                HeapKind::String => return Ok(prim),
                HeapKind::Symbol => {
                    return Err(EcmaError::TypeError(
                        "Cannot convert a Symbol value to a string".into(),
                    ));
                }
                _ => {}
            }
        }
        let s = self.format_value(prim);
        self.heap.alloc_string(s)
    }

    /// Returns a cached GC-rooted 1-character string for ASCII byte `byte` (`< 128`),
    /// allocating and caching it on first miss.
    pub(crate) fn get_or_alloc_ascii_char(&mut self, byte: u8) -> EcmaResult<JsValue> {
        if let Some(Some(handle)) = self.ascii_chars.get(byte as usize) {
            return Ok(JsValue::from_handle(*handle));
        }
        let val = self.heap.alloc_string(String::from(char::from(byte)))?;
        if let Some(slot) = self.ascii_chars.get_mut(byte as usize) {
            *slot = val.as_handle();
        }
        Ok(val)
    }

    /// Preallocates all 128 GC-rooted single-character ASCII strings and returns a stable
    /// pointer to their raw NaN-boxed `JsValue` bits for inline JIT `str[i]` reads.
    #[cfg(feature = "jit")]
    pub(crate) fn ensure_ascii_char_bits(&mut self) -> Option<*const u64> {
        if let Some(bits) = &self.ascii_char_bits {
            return Some(bits.as_ptr());
        }
        let mut bits = Box::new([JsValue::undefined().to_bits(); 128]);
        for b in 0u8..128 {
            let val = self.get_or_alloc_ascii_char(b).ok()?;
            bits[b as usize] = val.to_bits();
        }
        let ptr = bits.as_ptr();
        self.ascii_char_bits = Some(bits);
        Some(ptr)
    }

    /// Converts a property key value to its internal string storage key.
    ///
    /// Symbols are encoded with [`SYMBOL_KEY_PREFIX`] and their unique numeric id so
    /// distinct symbols with identical descriptions never collide with each other or strings.
    pub(crate) fn to_property_key(&self, key: JsValue) -> Cow<'_, str> {
        if let Some(s) = self.heap.as_str_key(key) {
            return s;
        }
        if let Some(h) = key.as_handle()
            && let Some(sym) = self.heap.symbol(h)
        {
            return Cow::Owned(format!("{SYMBOL_KEY_PREFIX}{}", sym.id));
        }
        Cow::Owned(self.format_value(key))
    }

    /// Resolves a primitive property key into a borrowed `&str` or stack buffer `buf`
    /// with zero heap allocations for flat strings, integers, booleans, nullish values,
    /// and symbols.
    #[inline]
    pub(crate) fn primitive_property_key_cow<'a>(
        &'a self,
        key: JsValue,
        buf: &'a mut [u8; 64],
    ) -> Cow<'a, str> {
        if let Some(s) = self.heap.as_str_key(key) {
            return s;
        }
        if let Some(i) = key.as_int() {
            return Cow::Borrowed(format_i64_stack(i64::from(i), buf));
        }
        if let Some(b) = key.as_bool() {
            return Cow::Borrowed(if b { "true" } else { "false" });
        }
        if key.is_undefined() {
            return Cow::Borrowed("undefined");
        }
        if key.is_null() {
            return Cow::Borrowed("null");
        }
        if let Some(f) = key.as_f64() {
            if let Some(s) = format_js_f64_stack(f, buf) {
                return Cow::Borrowed(s);
            }
            return Cow::Owned(format_js_f64_owned(f));
        }
        if let Some(h) = key.as_handle()
            && let Some(sym) = self.heap.symbol(h)
        {
            return Cow::Borrowed(format_symbol_key_stack(sym.id, buf));
        }
        Cow::Owned(self.format_value(key))
    }

    /// Selects the slot in the 2-way set for `(shape_id, atom_plus_one)`: reuses a matching
    /// way or an empty way (`atom_plus_one == 0`), otherwise shifts way 0 to way 1 and
    /// returns way 0 (2-way LRU).
    #[cfg(feature = "jit")]
    #[inline]
    fn mega_prop_insert_slot(
        &mut self,
        shape_id: u32,
        atom_plus_one: u32,
    ) -> Option<&mut MegaPropEntry> {
        let base = mega_prop_set_base(shape_id, atom_plus_one);
        let (w0, w1) = self
            .mega_prop_cache
            .get_mut(base..base + 2)?
            .split_at_mut(1);
        let e0 = &mut w0[0];
        let e1 = &mut w1[0];
        if (e0.shape_id == shape_id && e0.atom_plus_one == atom_plus_one) || e0.atom_plus_one == 0 {
            Some(e0)
        } else if (e1.shape_id == shape_id && e1.atom_plus_one == atom_plus_one)
            || e1.atom_plus_one == 0
        {
            Some(e1)
        } else {
            *e1 = *e0;
            Some(e0)
        }
    }

    /// Records an own data property on a non-dict `HeapKind::Object` in `mega_prop_cache`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_mega_prop_own(
        &mut self,
        shape: ShapeId,
        atom: crate::atom::Atom,
        slot_idx: u32,
        allow_writable: bool,
    ) {
        if shape.0 == 0 || atom.0 == u32::MAX || slot_idx > MegaPropEntry::SLOT_MASK {
            return;
        }
        let attrs = self.shapes.slot_attrs(shape, slot_idx);
        if attrs.is_accessor() {
            return;
        }
        let atom_plus_one = atom.0 + 1;
        let flags = MEGA_FLAG_OWN_DATA
            | if allow_writable && attrs.writable() {
                MEGA_FLAG_WRITABLE
            } else {
                0
            };
        if let Some(entry) = self.mega_prop_insert_slot(shape.0, atom_plus_one) {
            *entry = MegaPropEntry {
                shape_id: shape.0,
                atom_plus_one,
                slot_and_flags: slot_idx | (flags << MegaPropEntry::FLAGS_SHIFT),
                new_shape_id: 0,
                holder_cell: 0,
                proto_epoch: 0,
                _pad: [0; 2],
            };
        }
    }

    /// Records a prototype-chain data property lookup `(recv_shape, atom) -> (holder_cell, holder_slot)`
    /// guarded by `proto_epoch` (`RealmState::for_in_proto_ver`).
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_mega_prop_proto(
        &mut self,
        recv_shape: ShapeId,
        atom: crate::atom::Atom,
        holder_cell: u32,
        holder_slot: u32,
        proto_epoch: u32,
    ) {
        if recv_shape.0 == 0
            || atom.0 == u32::MAX
            || holder_cell == 0
            || holder_slot > MegaPropEntry::SLOT_MASK
        {
            return;
        }
        let atom_plus_one = atom.0 + 1;
        if let Some(entry) = self.mega_prop_insert_slot(recv_shape.0, atom_plus_one) {
            *entry = MegaPropEntry {
                shape_id: recv_shape.0,
                atom_plus_one,
                slot_and_flags: holder_slot
                    | (MegaPropEntry::FLAG_PROTO_DATA << MegaPropEntry::FLAGS_SHIFT),
                new_shape_id: 0,
                holder_cell,
                proto_epoch,
                _pad: [0; 2],
            };
        }
    }

    /// Records a shape transition `old_shape + atom -> (new_shape, slot_idx)` for writable
    /// own data creation on extensible ordinary objects with clean `Object.prototype`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_mega_prop_transition(
        &mut self,
        old_shape: ShapeId,
        atom: crate::atom::Atom,
        new_shape: ShapeId,
        slot_idx: u32,
    ) {
        if atom.0 == u32::MAX || new_shape.0 == 0 || slot_idx > MegaPropEntry::SLOT_MASK {
            return;
        }
        let attrs = self.shapes.slot_attrs(new_shape, slot_idx);
        if attrs.is_accessor() || !attrs.writable() || !self.is_virtual_alloc_proto_clean() {
            return;
        }
        let atom_plus_one = atom.0 + 1;
        if let Some(entry) = self.mega_prop_insert_slot(old_shape.0, atom_plus_one) {
            *entry = MegaPropEntry {
                shape_id: old_shape.0,
                atom_plus_one,
                slot_and_flags: slot_idx
                    | (MegaPropEntry::FLAG_TRANSITION << MegaPropEntry::FLAGS_SHIFT),
                new_shape_id: new_shape.0,
                holder_cell: 0,
                proto_epoch: 0,
                _pad: [0; 2],
            };
        }
    }

    /// Records a confirmed absent own property on a non-dict ordinary `HeapKind::Object` shape.
    /// Preserves an existing transition or own-data entry for the same `(shape, atom)`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_mega_prop_absent(&mut self, shape: ShapeId, atom: crate::atom::Atom) {
        if atom.0 == u32::MAX {
            return;
        }
        let atom_plus_one = atom.0 + 1;
        if let Some(entry) = self.mega_prop_insert_slot(shape.0, atom_plus_one) {
            if entry.shape_id == shape.0 && entry.atom_plus_one == atom_plus_one {
                let existing_flags = entry.slot_and_flags >> MegaPropEntry::FLAGS_SHIFT;
                if existing_flags & (MegaPropEntry::FLAG_TRANSITION | MegaPropEntry::FLAG_OWN_DATA)
                    != 0
                {
                    return;
                }
            }
            *entry = MegaPropEntry {
                shape_id: shape.0,
                atom_plus_one,
                slot_and_flags: MegaPropEntry::FLAG_OWN_ABSENT << MegaPropEntry::FLAGS_SHIFT,
                new_shape_id: 0,
                holder_cell: 0,
                proto_epoch: 0,
                _pad: [0; 2],
            };
        }
    }

    /// Records that `(shape, atom)` is absent on both the receiver (with `proto_cell`)
    /// and its entire prototype chain at the current `for_in_version`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn record_mega_prop_chain_absent(
        &mut self,
        shape: ShapeId,
        atom: crate::atom::Atom,
        proto_cell: u32,
    ) {
        if atom.0 == u32::MAX {
            return;
        }
        let atom_plus_one = atom.0 + 1;
        let proto_epoch = self.cur_realm.for_in_proto_ver;
        if let Some(entry) = self.mega_prop_insert_slot(shape.0, atom_plus_one) {
            if entry.shape_id == shape.0 && entry.atom_plus_one == atom_plus_one {
                let existing_flags = entry.slot_and_flags >> MegaPropEntry::FLAGS_SHIFT;
                if existing_flags & (MegaPropEntry::FLAG_TRANSITION | MegaPropEntry::FLAG_OWN_DATA)
                    != 0
                {
                    return;
                }
            }
            let flags = MegaPropEntry::FLAG_OWN_ABSENT | MegaPropEntry::FLAG_CHAIN_ABSENT;
            *entry = MegaPropEntry {
                shape_id: shape.0,
                atom_plus_one,
                slot_and_flags: flags << MegaPropEntry::FLAGS_SHIFT,
                new_shape_id: 0,
                holder_cell: proto_cell,
                proto_epoch,
                _pad: [0; 2],
            };
        }
    }

    /// Clears all entries in `mega_prop_cache`.
    #[cfg(feature = "jit")]
    #[inline]
    pub(crate) fn clear_mega_prop_cache(&mut self) {
        self.mega_prop_cache.fill(MegaPropEntry::default());
    }

    /// Looks up the [`PropertyKey`] of a `HeapKind::String` handle without interning,
    /// consulting the string cell's cached `Atom` first.
    #[inline]
    pub(crate) fn lookup_string_handle_key(
        &mut self,
        handle: Handle,
    ) -> Option<crate::atom::PropertyKey> {
        if let Some(atom) = self.heap.string_cached_atom(handle) {
            return Some(crate::atom::PropertyKey::String(atom));
        }
        let key = {
            let s = self.heap.as_str_key(JsValue::from_handle(handle))?;
            self.shapes.atoms.lookup_key(&s)
        };
        if let Some(crate::atom::PropertyKey::String(atom)) = key {
            self.heap.set_string_cached_atom(handle, atom);
        }
        key
    }

    /// Interns and returns the [`PropertyKey`] of a `HeapKind::String` handle,
    /// consulting the string cell's cached `Atom` first.
    #[inline]
    pub(crate) fn intern_string_handle_key(&mut self, handle: Handle) -> crate::atom::PropertyKey {
        if let Some(atom) = self.heap.string_cached_atom(handle) {
            return crate::atom::PropertyKey::String(atom);
        }
        let key = match self.heap.as_str_key(JsValue::from_handle(handle)) {
            Some(s) => self.shapes.atoms.key(&s),
            None => self.shapes.atoms.key(""),
        };
        if let crate::atom::PropertyKey::String(atom) = key {
            self.heap.set_string_cached_atom(handle, atom);
        }
        key
    }

    /// Returns `true` if `key` is an internal encoded `Symbol` property key.
    #[inline]
    pub(crate) fn is_symbol_key(key: &str) -> bool {
        key.starts_with(SYMBOL_KEY_PREFIX)
    }

    /// Records the description of a `Symbol` value by its unique id.
    pub(crate) fn record_symbol_description(&mut self, val: JsValue) {
        if let Some(h) = val.as_handle()
            && let Some(sym) = self.heap.symbol(h)
        {
            self.symbol_descriptions
                .entry(sym.id)
                .or_insert_with(|| sym.description.clone());
        }
    }

    /// Looks up the recorded description for a `Symbol` id.
    pub(crate) fn symbol_description(&self, id: u64) -> Option<String> {
        if let Some(desc) = self.symbol_descriptions.get(&id) {
            return desc.clone();
        }
        self.symbol_reverse_registry.get(&id).cloned()
    }

    /// Formats a property key for error messages, decoding internal symbol keys
    /// into `Symbol(<desc>)` or `Symbol()` so `__sym_<id>` never leaks.
    pub(crate) fn format_property_key(&self, key: impl AsRef<str>) -> String {
        let key = key.as_ref();
        if let Some(id_str) = key.strip_prefix(SYMBOL_KEY_PREFIX)
            && let Ok(id) = id_str.parse::<u64>()
        {
            return match self.symbol_description(id) {
                Some(desc) => {
                    if let Some(units) = crate::heap::decode_utf16_key(&desc) {
                        format!("Symbol({})", String::from_utf16_lossy(&units))
                    } else {
                        format!("Symbol({desc})")
                    }
                }
                None => "Symbol()".to_owned(),
            };
        }
        key.to_owned()
    }

    /// Returns the live heap cell for symbol `id`, or allocates and records a new one.
    pub(crate) fn symbol_for_id(
        &mut self,
        id: u64,
        description: Option<String>,
    ) -> EcmaResult<Handle> {
        if let Some(&h) = self.symbol_cells.get(&id)
            && self.heap.is_live(h)
        {
            return Ok(h);
        }
        let h = self.heap.alloc(HeapObject::Symbol(crate::heap::JsSymbol {
            id,
            description,
        }))?;
        self.symbol_cells.insert(id, h);
        Ok(h)
    }

    /// Formats a [`JsValue`] into its human-readable ECMAScript string representation.
    pub fn format_value(&self, val: JsValue) -> String {
        if let Some(i) = val.as_int() {
            return i.to_string();
        }
        if let Some(b) = val.as_bool() {
            return if b { "true".into() } else { "false".into() };
        }
        if val.is_null() {
            return "null".into();
        }
        if val.is_undefined() || val.is_empty() {
            return "undefined".into();
        }
        if let Some(f) = val.as_f64() {
            if f.is_nan() {
                return "NaN".into();
            }
            if f.is_infinite() {
                return if f.is_sign_positive() {
                    "Infinity".into()
                } else {
                    "-Infinity".into()
                };
            }
            if f == 0.0 {
                return "0".into();
            }
            let abs = f.abs();
            if !(1e-6..1e21).contains(&abs) {
                let s = format!("{f:e}");
                if let Some((mant, exp_str)) = s.split_once('e')
                    && let Ok(exp) = exp_str.parse::<i32>()
                {
                    return if exp >= 0 {
                        format!("{mant}e+{exp}")
                    } else {
                        format!("{mant}e{exp}")
                    };
                }
                return s;
            }
            return format!("{f}");
        }
        if let Some(h) = val.as_handle() {
            if h.kind() == crate::value::HeapKind::String {
                return self
                    .heap
                    .get_string_lossy(h)
                    .map(Cow::into_owned)
                    .unwrap_or_default();
            }
            return match self.heap.cell(h) {
                Some(CellRef::Array(elems)) => elems
                    .iter()
                    .map(|e| self.format_value(*e))
                    .collect::<Vec<_>>()
                    .join(","),
                Some(CellRef::Object(_)) => "[object Object]".into(),
                Some(CellRef::Function(_)) => "function () {}".into(),
                Some(CellRef::NativeFn(_)) => "function () { [native code] }".into(),
                Some(CellRef::Promise(_)) => "[object Promise]".into(),
                Some(CellRef::Map(_)) => "[object Map]".into(),
                Some(CellRef::Set(_)) => "[object Set]".into(),
                Some(CellRef::Symbol(sym)) => match &sym.description {
                    Some(desc) => {
                        if let Some(units) = crate::heap::decode_utf16_key(desc) {
                            format!("Symbol({})", String::from_utf16_lossy(&units))
                        } else {
                            format!("Symbol({desc})")
                        }
                    }
                    None => "Symbol()".into(),
                },
                Some(CellRef::ArrayBuffer(_)) => "[object ArrayBuffer]".into(),
                Some(CellRef::TypedArray(ta)) => {
                    let mut parts = Vec::with_capacity(ta.length);
                    for i in 0..ta.length {
                        if let Some(v) = crate::builtins::typed_array_get(&self.heap, h, i) {
                            parts.push(self.format_value(v));
                        }
                    }
                    parts.join(",")
                }
                Some(CellRef::RegExp(re)) => format!("/{}/{}", re.source, re.flags),
                Some(CellRef::Generator(_)) => "[object Generator]".into(),
                Some(CellRef::Proxy(_)) => "[object Proxy]".into(),
                Some(CellRef::WeakMap(_)) => "[object WeakMap]".into(),
                Some(CellRef::WeakSet(_)) => "[object WeakSet]".into(),
                Some(CellRef::WeakRef(_)) => "[object WeakRef]".into(),
                Some(CellRef::FinalizationRegistry(_)) => "[object FinalizationRegistry]".into(),
                Some(CellRef::BigInt(n)) => n.to_string(),
                Some(CellRef::DataView(_)) => "[object DataView]".into(),
                Some(CellRef::SharedArrayBuffer(_)) => "[object SharedArrayBuffer]".into(),
                Some(CellRef::Iterator(_)) => "[object Iterator]".into(),
                Some(CellRef::Context(_)) => "[object Context]".into(),
                None => "undefined".into(),
            };
        }
        "undefined".into()
    }

    /// Converts a [`JsValue`] into a numeric `f64` following basic JS coercion.
    pub fn to_number(&self, val: JsValue) -> f64 {
        if let Some(n) = val.as_number() {
            return n;
        }
        if let Some(b) = val.as_bool() {
            return if b { 1.0 } else { 0.0 };
        }
        if val.is_null() {
            return 0.0;
        }
        if val.is_undefined() || val.is_empty() {
            return f64::NAN;
        }
        if let Some(s) = self.heap.as_str_lossy(val) {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return 0.0;
            }
            return trimmed.parse::<f64>().unwrap_or(f64::NAN);
        }
        if let Some(h) = val.as_handle() {
            if let Some(d) = self.host_data::<crate::builtins::DateData>(h) {
                return d.0;
            }
            if let Some(a) = self.heap.array(h) {
                if a.is_empty() {
                    return 0.0;
                }
                if a.len() == 1 {
                    let elem = a[0];
                    if elem.is_undefined() || elem.is_null() || elem.is_empty() {
                        return 0.0;
                    }
                    if elem.as_handle() != Some(h) {
                        return self.to_number(elem);
                    }
                }
            }
        }
        f64::NAN
    }

    /// Evaluates ECMAScript truthiness with heap string-length and BigInt checks.
    pub fn is_truthy(&self, val: JsValue) -> bool {
        if self.is_html_dda_value(val) {
            return false;
        }
        if let Some(h) = val.as_handle()
            && h.kind() == HeapKind::String
        {
            self.heap.str_utf16_len(h).unwrap_or(0) > 0
        } else if let Some(h) = val.as_handle()
            && h.kind() == HeapKind::BigInt
        {
            self.heap.bigint(h) != Some(0)
        } else {
            val.is_truthy_without_heap()
        }
    }

    /// Converts an `f64` result back into `Smi` when exact, or boxed `f64` otherwise.
    #[inline]
    pub fn number_to_value(n: f64) -> JsValue {
        if n.is_finite()
            && n.fract() == 0.0
            && n >= f64::from(i32::MIN)
            && n <= f64::from(i32::MAX)
            && (n != 0.0 || !n.is_sign_negative())
        {
            JsValue::from_int(n as i32)
        } else {
            JsValue::from_f64(n)
        }
    }
}

#[cfg(feature = "ic-check")]
impl Vm {
    const IC_CHECK_POISON_WORD: u64 = 0xDEAD_BEEF_DEAD_C0DE;

    #[inline]
    fn ic_check_is_dangling(&self, val: JsValue) -> bool {
        let Some(h) = val.as_handle() else {
            return false;
        };
        let cell = h.index();
        if !self.heap.is_cell_allocated(cell) {
            return true;
        }
        self.heap.arena().read(cell, 1) == Self::IC_CHECK_POISON_WORD
    }

    #[inline]
    fn ic_check_values_match(a: JsValue, b: JsValue) -> bool {
        if a.to_bits() == b.to_bits() {
            return true;
        }
        matches!((a.as_number(), b.as_number()), (Some(x), Some(y)) if x.is_nan() && y.is_nan())
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn ic_check_abort(
        &self,
        reason: &str,
        site: (u32, u16),
        op: &str,
        cache_kind: &str,
        name: &str,
        hit_val: JsValue,
        expected: JsValue,
    ) -> ! {
        let (proto_id, ic_idx) = site;
        let fn_name = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.name.as_deref())
            .unwrap_or("<anonymous>");
        let hit_fmt = if self.ic_check_is_dangling(hit_val) {
            "<DANGLING>".to_owned()
        } else {
            self.format_value(hit_val)
        };
        let exp_fmt = if self.ic_check_is_dangling(expected) {
            "<DANGLING>".to_owned()
        } else {
            self.format_value(expected)
        };
        eprintln!(
            "[ic-check] {reason} fn={fn_name} (proto={proto_id}, ic={ic_idx}) op={op} cache={cache_kind} prop={name:?} gc_minor={} gc_full={} hit={hit_fmt} (0x{:016x}) expected={exp_fmt} (0x{:016x})",
            self.stats.gc_minor_count,
            self.stats.gc_full_count,
            hit_val.to_bits(),
            expected.to_bits(),
        );
        std::process::abort();
    }

    /// Verifies a property inline-cache hit against a read-only walk of `obj` and its prototype chain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ic_check_verify_prop(
        &self,
        obj: JsValue,
        name: &str,
        hit_val: JsValue,
        proto_id: u32,
        ic_idx: u16,
        op: &str,
        cache_kind: &str,
    ) {
        let site = (proto_id, ic_idx);
        if self.ic_check_is_dangling(obj) {
            self.ic_check_abort("DANGLING_HANDLE", site, op, cache_kind, name, hit_val, obj);
        }
        if self.ic_check_is_dangling(hit_val) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                op,
                cache_kind,
                name,
                hit_val,
                JsValue::undefined(),
            );
        }
        let Some(start) = obj.as_handle() else {
            return;
        };
        if start.kind() == HeapKind::Proxy {
            self.ic_check_abort(
                "MISMATCH_PROXY",
                site,
                op,
                cache_kind,
                name,
                hit_val,
                JsValue::undefined(),
            );
        }
        let mut cur = Some(start);
        for _ in 0..64 {
            let Some(handle) = cur else {
                let expected = JsValue::undefined();
                if !Self::ic_check_values_match(hit_val, expected) {
                    self.ic_check_abort("MISMATCH", site, op, cache_kind, name, hit_val, expected);
                }
                return;
            };
            if !self.heap.is_cell_allocated(handle.index())
                || self.heap.arena().read(handle.index(), 1) == Self::IC_CHECK_POISON_WORD
            {
                self.ic_check_abort(
                    "DANGLING_HANDLE",
                    site,
                    op,
                    cache_kind,
                    name,
                    hit_val,
                    JsValue::from_handle(handle),
                );
            }
            match handle.kind() {
                HeapKind::Object => {
                    let Some(o) = self.heap.obj(handle) else {
                        return;
                    };
                    let key = self.shapes.atoms.lookup_key(name);
                    if o.is_dict() {
                        if let Some(d) = o.dict()
                            && let Some(k) = key
                            && let Some(idx) = d.get_index(k)
                            && let Some((_, val, desc)) = d.get_entry(idx)
                        {
                            if matches!(
                                desc,
                                Some(pd) if matches!(pd.kind, crate::property::PropertyKind::Accessor { .. })
                            ) {
                                self.ic_check_abort(
                                    "MISMATCH_ACCESSOR",
                                    site,
                                    op,
                                    cache_kind,
                                    name,
                                    hit_val,
                                    JsValue::undefined(),
                                );
                            }
                            if !Self::ic_check_values_match(hit_val, val) {
                                self.ic_check_abort(
                                    "MISMATCH", site, op, cache_kind, name, hit_val, val,
                                );
                            }
                            return;
                        }
                    } else if let Some(k) = key
                        && let Some(slot) = self.shapes.lookup_key(o.shape(), k)
                    {
                        if o.shape().has_accessor()
                            && self.shapes.slot_attrs(o.shape(), slot).is_accessor()
                        {
                            self.ic_check_abort(
                                "MISMATCH_ACCESSOR",
                                site,
                                op,
                                cache_kind,
                                name,
                                hit_val,
                                JsValue::undefined(),
                            );
                        }
                        let expected = self
                            .heap
                            .get_object_slot(handle, slot)
                            .unwrap_or_else(JsValue::undefined);
                        if !Self::ic_check_values_match(hit_val, expected) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, expected,
                            );
                        }
                        return;
                    }
                    if let Some(gt_realm) = self.realm_of_global_this(handle)
                        && let Some(&gval) =
                            self.realm_state(gt_realm).and_then(|s| s.globals.get(name))
                    {
                        if !Self::ic_check_values_match(hit_val, gval) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, gval,
                            );
                        }
                        return;
                    }
                    cur = o.proto();
                }
                HeapKind::Array => {
                    if name == "length" {
                        let expected = Self::number_to_value(self.array_logical_len(handle) as f64);
                        if !Self::ic_check_values_match(hit_val, expected) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, expected,
                            );
                        }
                        return;
                    }
                    if let Some(m) = self.get_regexp_match(handle)
                        && let Some(expected) =
                            ArrayPropBag::regexp_prop(m.index, m.input, m.groups, name)
                    {
                        if !Self::ic_check_values_match(hit_val, expected) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, expected,
                            );
                        }
                        return;
                    }
                    if self.array_props_len > 0
                        && let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&handle).copied()
                        && let Some((val, desc)) =
                            self.heap.get_property_descriptor(bag, name, &self.shapes)
                    {
                        if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                            self.ic_check_abort(
                                "MISMATCH_ACCESSOR",
                                site,
                                op,
                                cache_kind,
                                name,
                                hit_val,
                                JsValue::undefined(),
                            );
                        }
                        if !Self::ic_check_values_match(hit_val, val) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, val,
                            );
                        }
                        return;
                    }
                    if let Some(idx) = crate::atom::parse_array_index(name)
                        && let Some(a) = self.heap.array(handle)
                        && let Some(expected) =
                            a.get(idx as usize).copied().filter(|v| !v.is_empty())
                    {
                        if !Self::ic_check_values_match(hit_val, expected) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, expected,
                            );
                        }
                        return;
                    }
                    cur = self.effective_builtin_proto(handle, self.cur_realm.array_proto);
                }
                HeapKind::Function => {
                    let Some(fn_view) = self.heap.func(handle) else {
                        return;
                    };
                    if let Some(bag) = fn_view.props()
                        && let Some((val, desc)) =
                            self.heap.get_property_descriptor(bag, name, &self.shapes)
                    {
                        if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                            self.ic_check_abort(
                                "MISMATCH_ACCESSOR",
                                site,
                                op,
                                cache_kind,
                                name,
                                hit_val,
                                JsValue::undefined(),
                            );
                        }
                        if !Self::ic_check_values_match(hit_val, val) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, val,
                            );
                        }
                        return;
                    }
                    if matches!(
                        name,
                        "length" | "name" | "prototype" | "arguments" | "caller"
                    ) {
                        return;
                    }
                    cur = fn_view.proto().or(self.cur_realm.function_proto);
                }
                HeapKind::String => {
                    if name == "length" {
                        let len = self.heap.str_utf16_len(handle).unwrap_or(0);
                        let expected = JsValue::from_int(len as i32);
                        if !Self::ic_check_values_match(hit_val, expected) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, expected,
                            );
                        }
                        return;
                    }
                    if crate::atom::parse_array_index(name).is_some() {
                        return;
                    }
                    cur = self.cur_realm.string_proto;
                }
                HeapKind::Proxy => {
                    self.ic_check_abort(
                        "MISMATCH_PROXY",
                        site,
                        op,
                        cache_kind,
                        name,
                        hit_val,
                        JsValue::undefined(),
                    );
                }
                _ => {
                    if self.array_props_len > 0
                        && let Some(ArrayPropBag::Obj(bag)) = self.array_props.get(&handle).copied()
                        && let Some((val, desc)) =
                            self.heap.get_property_descriptor(bag, name, &self.shapes)
                    {
                        if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                            self.ic_check_abort(
                                "MISMATCH_ACCESSOR",
                                site,
                                op,
                                cache_kind,
                                name,
                                hit_val,
                                JsValue::undefined(),
                            );
                        }
                        if !Self::ic_check_values_match(hit_val, val) {
                            self.ic_check_abort(
                                "MISMATCH", site, op, cache_kind, name, hit_val, val,
                            );
                        }
                        return;
                    }
                    return;
                }
            }
        }
    }

    /// Verifies a property inline-cache hit where the property name comes from `proto_id`'s constant pool.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ic_check_verify_prop_const(
        &self,
        obj: JsValue,
        proto_id: u32,
        name_idx: u32,
        ic_idx: u16,
        hit_val: JsValue,
        op: &str,
        cache_kind: &str,
    ) {
        let Some(name) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.constants.get(name_idx as usize))
            .and_then(|c| match c {
                Constant::String(s) => Some(s.as_ref()),
                Constant::Utf16String(_) | Constant::Number(_) | Constant::BigInt(_) => None,
            })
        else {
            return;
        };
        self.ic_check_verify_prop(obj, name, hit_val, proto_id, ic_idx, op, cache_kind);
    }

    /// Verifies a `GetGlobal` inline-cache hit against the realm's global binding and `globalThis`.
    pub(crate) fn ic_check_verify_global_const(
        &self,
        proto_id: u32,
        name_idx: u32,
        hit_val: JsValue,
        op: &str,
        cache_kind: &str,
    ) {
        let site = (proto_id, u16::MAX);
        if self.ic_check_is_dangling(hit_val) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                op,
                cache_kind,
                "<global>",
                hit_val,
                JsValue::undefined(),
            );
        }
        let Some(name) = self
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.constants.get(name_idx as usize))
            .and_then(|c| match c {
                Constant::String(s) => Some(s.as_ref()),
                Constant::Utf16String(_) | Constant::Number(_) | Constant::BigInt(_) => None,
            })
        else {
            return;
        };
        if self
            .global_lex_tables
            .get(self.current_realm.index() as usize)
            .is_some_and(|t| t.slots.contains_key(name))
        {
            self.ic_check_abort(
                "MISMATCH_LEXICAL_SHADOW",
                site,
                op,
                cache_kind,
                name,
                hit_val,
                JsValue::undefined(),
            );
        }
        if let Some(gt) = self.cur_realm.global_this.as_handle()
            && let Some((gt_val, desc)) = self.heap.get_property_descriptor(gt, name, &self.shapes)
        {
            if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                self.ic_check_abort(
                    "MISMATCH_ACCESSOR",
                    site,
                    op,
                    cache_kind,
                    name,
                    hit_val,
                    JsValue::undefined(),
                );
            }
            if !Self::ic_check_values_match(hit_val, gt_val) {
                self.ic_check_abort("MISMATCH", site, op, cache_kind, name, hit_val, gt_val);
            }
            return;
        }
        if !self.is_cacheable_plain_global(name) {
            self.ic_check_abort(
                "MISMATCH_NON_CACHEABLE_GLOBAL",
                site,
                op,
                cache_kind,
                name,
                hit_val,
                JsValue::undefined(),
            );
        }
        let Some(expected) = self.cur_realm.globals.get(name).copied() else {
            self.ic_check_abort(
                "MISMATCH_MISSING_GLOBAL",
                site,
                op,
                cache_kind,
                name,
                hit_val,
                JsValue::undefined(),
            );
        };
        if !Self::ic_check_values_match(hit_val, expected) {
            self.ic_check_abort("MISMATCH", site, op, cache_kind, name, hit_val, expected);
        }
    }

    /// Verifies a host-call inline-cache hit against the callee's live `NativeFnId`.
    #[cfg(feature = "jit")]
    pub(crate) fn ic_check_verify_host_call(
        &self,
        callee_bits: u64,
        expected_native_id: u32,
        proto_id: u32,
        call_ic_idx: u16,
        cache_kind: &str,
    ) {
        let site = (proto_id, call_ic_idx);
        let callee = JsValue::from_bits(callee_bits);
        let expected_id_val = JsValue::from_int(expected_native_id as i32);
        if self.ic_check_is_dangling(callee) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "CallHost",
                cache_kind,
                "<host_callee>",
                callee,
                expected_id_val,
            );
        }
        let Some(h) = callee.as_handle() else {
            self.ic_check_abort(
                "MISMATCH_NOT_NATIVE_FN",
                site,
                "CallHost",
                cache_kind,
                "<host_callee>",
                callee,
                expected_id_val,
            );
        };
        match self.heap.cell(h) {
            Some(CellRef::NativeFn(id)) if id.0 == expected_native_id => {}
            Some(CellRef::NativeFn(id)) => {
                self.ic_check_abort(
                    "MISMATCH_NATIVE_ID",
                    site,
                    "CallHost",
                    cache_kind,
                    "<host_callee>",
                    JsValue::from_int(id.0 as i32),
                    expected_id_val,
                );
            }
            _ => {
                self.ic_check_abort(
                    "MISMATCH_NOT_NATIVE_FN",
                    site,
                    "CallHost",
                    cache_kind,
                    "<host_callee>",
                    callee,
                    expected_id_val,
                );
            }
        }
    }

    /// Verifies a bound-call inline-cache hit against the live `NativeCallable::Bound` entry.
    #[cfg(feature = "jit")]
    pub(crate) fn ic_check_verify_bound_call(
        &self,
        callee_bits: u64,
        expected_target_bits: u64,
        expected_this_bits: u64,
        proto_id: u32,
        call_ic_idx: u16,
        cache_kind: &str,
    ) {
        let site = (proto_id, call_ic_idx);
        let callee = JsValue::from_bits(callee_bits);
        let exp_target = JsValue::from_bits(expected_target_bits);
        let exp_this = JsValue::from_bits(expected_this_bits);
        if self.ic_check_is_dangling(callee) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "CallBound",
                cache_kind,
                "<bound_callee>",
                callee,
                exp_target,
            );
        }
        if self.ic_check_is_dangling(exp_target) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "CallBound",
                cache_kind,
                "<bound_target>",
                callee,
                exp_target,
            );
        }
        if self.ic_check_is_dangling(exp_this) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "CallBound",
                cache_kind,
                "<bound_this>",
                callee,
                exp_this,
            );
        }
        let Some(h) = callee.as_handle() else {
            self.ic_check_abort(
                "MISMATCH_NOT_BOUND_FN",
                site,
                "CallBound",
                cache_kind,
                "<bound_callee>",
                callee,
                exp_target,
            );
        };
        let Some(CellRef::NativeFn(id)) = self.heap.cell(h) else {
            self.ic_check_abort(
                "MISMATCH_NOT_BOUND_FN",
                site,
                "CallBound",
                cache_kind,
                "<bound_callee>",
                callee,
                exp_target,
            );
        };
        match self.natives.get(id.0 as usize) {
            Some(NativeCallable::Bound {
                target, this_arg, ..
            }) => {
                let mut cur_target = *target;
                let mut cur_this = *this_arg;
                let mut depth = 0usize;
                while depth < 16
                    && let Some(th) = cur_target.as_handle()
                    && let Some(CellRef::NativeFn(tid)) = self.heap.cell(th)
                    && let Some(NativeCallable::Bound {
                        target: inner_target,
                        this_arg: inner_this,
                        ..
                    }) = self.natives.get(tid.0 as usize)
                {
                    cur_target = *inner_target;
                    cur_this = *inner_this;
                    depth += 1;
                }
                if cur_target.to_bits() != expected_target_bits {
                    self.ic_check_abort(
                        "MISMATCH_BOUND_TARGET",
                        site,
                        "CallBound",
                        cache_kind,
                        "<bound_target>",
                        cur_target,
                        exp_target,
                    );
                }
                if cur_this.to_bits() != expected_this_bits {
                    self.ic_check_abort(
                        "MISMATCH_BOUND_THIS",
                        site,
                        "CallBound",
                        cache_kind,
                        "<bound_this>",
                        cur_this,
                        exp_this,
                    );
                }
            }
            _ => {
                self.ic_check_abort(
                    "MISMATCH_NOT_BOUND_FN",
                    site,
                    "CallBound",
                    cache_kind,
                    "<bound_callee>",
                    callee,
                    exp_target,
                );
            }
        }
    }

    /// Verifies an `instanceof` inline-cache hit against a read-only prototype walk.
    pub(crate) fn ic_check_verify_instanceof(
        &self,
        lhs: JsValue,
        rhs: JsValue,
        cached_result: bool,
        proto_id: u32,
        pc: u32,
        cache_kind: &str,
    ) {
        let site = (proto_id, pc.min(u32::from(u16::MAX)) as u16);
        let cached_val = JsValue::from_bool(cached_result);
        if self.ic_check_is_dangling(lhs) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "Instanceof",
                cache_kind,
                "<lhs>",
                cached_val,
                lhs,
            );
        }
        if self.ic_check_is_dangling(rhs) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "Instanceof",
                cache_kind,
                "<rhs>",
                cached_val,
                rhs,
            );
        }
        let Some(lhs_h) = lhs.as_handle().filter(|h| h.kind() == HeapKind::Object) else {
            return;
        };
        let Some(rhs_h) = rhs.as_handle().filter(|h| h.kind() == HeapKind::Function) else {
            return;
        };
        let Some(has_inst_key) = self.symbol_has_instance_key else {
            return;
        };
        if !self.inherits_default_has_instance(rhs_h, has_inst_key) {
            return;
        }
        let proto_obj = {
            let Some(f) = self.heap.func(rhs_h) else {
                return;
            };
            if let Some(bag) = f.props() {
                let proto_val = match self.heap.obj(bag) {
                    Some(obj) if !obj.is_dict() => {
                        let shape = obj.shape();
                        match self.shapes.lookup_key(shape, self.prototype_key) {
                            Some(slot) => {
                                if self.shapes.slot_attrs(shape, slot).is_accessor() {
                                    return;
                                }
                                Some(obj.slot(slot).unwrap_or_else(JsValue::undefined))
                            }
                            None => None,
                        }
                    }
                    _ => match self.heap.get_property_descriptor_key(
                        bag,
                        self.prototype_key,
                        &self.shapes,
                    ) {
                        Some((val, desc)) => {
                            if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                                return;
                            }
                            Some(val)
                        }
                        None => None,
                    },
                };
                match proto_val {
                    Some(val) => {
                        let Some(h) = val.as_handle().filter(|h| {
                            !matches!(
                                h.kind(),
                                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                            )
                        }) else {
                            return;
                        };
                        h
                    }
                    None => {
                        let Some(h) = f.prototype() else {
                            return;
                        };
                        h
                    }
                }
            } else {
                let Some(h) = f.prototype() else {
                    return;
                };
                h
            }
        };
        let mut cur = self.heap.obj(lhs_h).and_then(|o| o.proto());
        for _ in 0..64 {
            let Some(p) = cur else {
                if cached_result {
                    self.ic_check_abort(
                        "MISMATCH_INSTANCEOF",
                        site,
                        "Instanceof",
                        cache_kind,
                        "<instanceof>",
                        cached_val,
                        JsValue::from_bool(false),
                    );
                }
                return;
            };
            if !self.heap.is_cell_allocated(p.index())
                || self.heap.arena().read(p.index(), 1) == Self::IC_CHECK_POISON_WORD
            {
                self.ic_check_abort(
                    "DANGLING_HANDLE",
                    site,
                    "Instanceof",
                    cache_kind,
                    "<proto>",
                    cached_val,
                    JsValue::from_handle(p),
                );
            }
            if p == proto_obj {
                if !cached_result {
                    self.ic_check_abort(
                        "MISMATCH_INSTANCEOF",
                        site,
                        "Instanceof",
                        cache_kind,
                        "<instanceof>",
                        cached_val,
                        JsValue::from_bool(true),
                    );
                }
                return;
            }
            cur = self.heap.obj(p).and_then(|o| o.proto());
        }
    }

    /// Verifies a construct inline-cache hit against the callee's `proto_id` and `.prototype`.
    pub(crate) fn ic_check_verify_construct(
        &self,
        callee_bits: u64,
        expected_target_proto_id: u32,
        expected_prototype_bits: u64,
        proto_id: u32,
        pc: u32,
        cache_kind: &str,
    ) {
        let site = (proto_id, pc.min(u32::from(u16::MAX)) as u16);
        let callee = JsValue::from_bits(callee_bits);
        let exp_proto_id_val = JsValue::from_int(expected_target_proto_id as i32);
        let exp_proto = JsValue::from_bits(expected_prototype_bits);
        if self.ic_check_is_dangling(callee) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "Construct",
                cache_kind,
                "<ctor>",
                callee,
                exp_proto_id_val,
            );
        }
        if expected_prototype_bits != 0 && self.ic_check_is_dangling(exp_proto) {
            self.ic_check_abort(
                "DANGLING_HANDLE",
                site,
                "Construct",
                cache_kind,
                "<prototype>",
                callee,
                exp_proto,
            );
        }
        let Some(h) = callee.as_handle() else {
            self.ic_check_abort(
                "MISMATCH_NOT_FUNCTION",
                site,
                "Construct",
                cache_kind,
                "<ctor>",
                callee,
                exp_proto_id_val,
            );
        };
        let Some(CellRef::Function(f)) = self.heap.cell(h) else {
            self.ic_check_abort(
                "MISMATCH_NOT_FUNCTION",
                site,
                "Construct",
                cache_kind,
                "<ctor>",
                callee,
                exp_proto_id_val,
            );
        };
        if f.proto_id() != expected_target_proto_id {
            self.ic_check_abort(
                "MISMATCH_CTOR_PROTO_ID",
                site,
                "Construct",
                cache_kind,
                "<ctor_proto_id>",
                JsValue::from_int(f.proto_id() as i32),
                exp_proto_id_val,
            );
        }
        if expected_prototype_bits != 0 {
            let actual_proto = if let Some(bag) = f.props() {
                match self.heap.obj(bag) {
                    Some(obj) if !obj.is_dict() => {
                        let shape = obj.shape();
                        match self.shapes.lookup_key(shape, self.prototype_key) {
                            Some(slot) => {
                                if self.shapes.slot_attrs(shape, slot).is_accessor() {
                                    self.ic_check_abort(
                                        "MISMATCH_ACCESSOR",
                                        site,
                                        "Construct",
                                        cache_kind,
                                        "prototype",
                                        JsValue::undefined(),
                                        exp_proto,
                                    );
                                }
                                Some(obj.slot(slot).unwrap_or_else(JsValue::undefined))
                            }
                            None => f.prototype().map(JsValue::from_handle),
                        }
                    }
                    _ => match self.heap.get_property_descriptor_key(
                        bag,
                        self.prototype_key,
                        &self.shapes,
                    ) {
                        Some((val, desc)) => {
                            if matches!(desc.kind, crate::property::PropertyKind::Accessor { .. }) {
                                self.ic_check_abort(
                                    "MISMATCH_ACCESSOR",
                                    site,
                                    "Construct",
                                    cache_kind,
                                    "prototype",
                                    JsValue::undefined(),
                                    exp_proto,
                                );
                            }
                            Some(val)
                        }
                        None => f.prototype().map(JsValue::from_handle),
                    },
                }
            } else {
                f.prototype().map(JsValue::from_handle)
            };
            let actual_val = actual_proto.unwrap_or_else(JsValue::undefined);
            if actual_val.to_bits() != expected_prototype_bits {
                self.ic_check_abort(
                    "MISMATCH_CTOR_PROTOTYPE",
                    site,
                    "Construct",
                    cache_kind,
                    "prototype",
                    actual_val,
                    exp_proto,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_global_ic_hits_and_invalidates() -> EcmaResult<()> {
        let mut vm = Vm::new(VmConfig::default());
        vm.set_global("g_val", JsValue::from_int(10));

        // Define a reader function so we can invoke the same proto_id repeatedly.
        vm.eval_source("function readG() { return g_val; }")?;
        let epoch_before_first_call = vm.heap.global_value_epoch;
        let first = vm.eval_source("readG()")?;
        assert_eq!(first.as_int(), Some(10));

        // Confirm proto_global_ic recorded at least one entry matching the current epoch.
        let has_current_entry = vm
            .proto_global_ic
            .iter()
            .flat_map(|row| row.iter())
            .flat_map(|s| [s.e0, s.e1])
            .any(|e| e.epoch == vm.heap.global_value_epoch && e.value.as_int() == Some(10));
        assert!(has_current_entry);
        assert!(vm.heap.global_value_epoch >= epoch_before_first_call);

        // Second read keeps the same epoch and hits the cached value.
        let epoch_before_hit = vm.heap.global_value_epoch;
        let second = vm.eval_source("readG()")?;
        assert_eq!(second.as_int(), Some(10));
        assert_eq!(vm.heap.global_value_epoch, epoch_before_hit);

        // Host overwrite via set_global invalidates the epoch.
        vm.set_global("g_val", JsValue::from_int(42));
        assert_ne!(vm.heap.global_value_epoch, epoch_before_hit);
        let third = vm.eval_source("readG()")?;
        assert_eq!(third.as_int(), Some(42));

        // JS assignment via SetGlobal invalidates the epoch.
        let epoch_before_js_write = vm.heap.global_value_epoch;
        vm.eval_source("g_val = 99;")?;
        assert_ne!(vm.heap.global_value_epoch, epoch_before_js_write);
        let fourth = vm.eval_source("readG()")?;
        assert_eq!(fourth.as_int(), Some(99));

        // GC invalidates the epoch so stale handles cannot be reused.
        let epoch_before_gc = vm.heap.global_value_epoch;
        let _ = vm.collect_garbage();
        assert_ne!(vm.heap.global_value_epoch, epoch_before_gc);
        let stale_match = vm
            .proto_global_ic
            .iter()
            .flat_map(|row| row.iter())
            .flat_map(|s| [s.e0, s.e1])
            .any(|e| e.epoch == vm.heap.global_value_epoch);
        assert!(!stale_match);
        let fifth = vm.eval_source("readG()")?;
        assert_eq!(fifth.as_int(), Some(99));

        Ok(())
    }

    #[test]
    fn bigint_zero_is_falsy() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        assert_eq!(realm.eval("Boolean(0n) === false")?.as_bool(), Some(true));
        assert_eq!(realm.eval("Boolean(1n) === true")?.as_bool(), Some(true));
        assert_eq!(realm.eval("!0n === true")?.as_bool(), Some(true));
        assert_eq!(
            realm
                .eval("let taken = false; if (0n) { taken = true; } taken;")?
                .as_bool(),
            Some(false)
        );
        Ok(())
    }

    #[test]
    fn ascii_char_cache_survives_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let first_a = realm.eval("'abc'[0]")?;
        let first_b = realm.eval("'abc'.charAt(1)")?;

        let cached_a = realm.vm().ascii_chars[b'a' as usize];
        let cached_b = realm.vm().ascii_chars[b'b' as usize];
        assert_eq!(cached_a, first_a.as_handle());
        assert_eq!(cached_b, first_b.as_handle());
        assert!(cached_a.is_some());
        assert!(cached_b.is_some());

        let _ = realm.collect_garbage();
        assert_eq!(realm.vm().ascii_chars[b'a' as usize], cached_a);
        assert_eq!(realm.vm().ascii_chars[b'b' as usize], cached_b);

        let second_a = realm.eval("'abc'[0]")?;
        let second_b = realm.eval("'abc'.charAt(1)")?;
        assert_eq!(second_a.as_handle(), cached_a);
        assert_eq!(second_b.as_handle(), cached_b);
        Ok(())
    }

    #[test]
    fn reg_stack_reallocation_during_nested_jit_call() -> EcmaResult<()> {
        let config = VmConfig {
            hot_threshold: 2,
            max_call_depth: 300,
            ..VmConfig::default()
        };
        let mut realm = crate::Realm::with_config(config)?;
        let base_ptr = realm.vm().reg_stack.as_ptr();

        // Warm up a function whose nested calls grow reg_stack within its reserved capacity.
        let val = realm.eval(
            r#"
            function grow(n) {
                let a0 = n, a1 = n + 1, a2 = n + 2, a3 = n + 3, a4 = n + 4;
                let a5 = n + 5, a6 = n + 6, a7 = n + 7, a8 = n + 8, a9 = n + 9;
                let a10 = n + 10, a11 = n + 11, a12 = n + 12, a13 = n + 13, a14 = n + 14;
                let a15 = n + 15, a16 = n + 16, a17 = n + 17, a18 = n + 18, a19 = n + 19;
                if (n <= 0) return a0 + a19;
                let inner = grow(n - 1);
                return inner + a0 + (a1 - a0) + (a2 - a1) + (a3 - a2) + (a4 - a3)
                     + (a5 - a4) + (a6 - a5) + (a7 - a6) + (a8 - a7) + (a9 - a8)
                     + (a10 - a9) + (a11 - a10) + (a12 - a11) + (a13 - a12) + (a14 - a13)
                     + (a15 - a14) + (a16 - a15) + (a17 - a16) + (a18 - a17) + (a19 - a18);
            }
            let r = 0;
            for (let i = 0; i < 12; i++) {
                r = grow(30);
            }
            r;
            "#,
        )?;
        // grow(0) = 19; each step adds (n + 19). sum(1..=30) = 465; 30 * 19 = 570; + 19 = 1054.
        assert_eq!(val.as_number(), Some(1_054.0));
        assert_eq!(realm.vm().reg_top, 0, "reg_top must be zero after unwind");
        assert_eq!(
            realm.vm().reg_stack.as_ptr(),
            base_ptr,
            "reg_stack base pointer must never move during nested calls"
        );
        assert!(
            realm.vm().reg_stack.len() > 64,
            "expected reg_stack initialized length to grow during nested calls"
        );
        Ok(())
    }

    #[test]
    fn async_and_generator_preserve_regs_on_reg_stack() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        realm.eval(
            r#"
            function clobber(x) {
                let b0 = x + 100, b1 = x + 200, b2 = x + 300, b3 = x + 400;
                let b4 = x + 500, b5 = x + 600, b6 = x + 700, b7 = x + 800;
                return b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
            }
            function* gen(seed) {
                let a = seed + 1;
                let b = seed + 2;
                let c = seed + 3;
                let r1 = yield a + b + c;
                let d = seed + 4 + r1;
                let r2 = yield a + b + c + d;
                return a * 1000 + b * 100 + c * 10 + d + r2;
            }
            var g = gen(10);
            var s1 = g.next().value;
            var junk1 = clobber(77);
            var s2 = g.next(5).value;
            var junk2 = clobber(88);
            var s3 = g.next(9).value;
            var genResult = s1 + ":" + s2 + ":" + s3 + ":" + (junk1 > 0) + ":" + (junk2 > 0);

            var asyncResult = null;
            async function runAsync(seed) {
                let x = seed + 10;
                let y = seed + 20;
                let z = seed + 30;
                let p1 = await Promise.resolve(5);
                let w = x + y + z + p1;
                let p2 = await Promise.resolve(7);
                asyncResult = x * 1000 + y * 100 + z * 10 + w + p2;
            }
            runAsync(1);
            clobber(99);
            "#,
        )?;
        realm.drain_microtasks()?;
        let gen_val = realm.eval("genResult")?;
        assert_eq!(realm.vm().format_value(gen_val), "36:55:12358:true:true");
        assert_eq!(realm.eval("asyncResult")?.as_number(), Some(13_485.0));
        assert_eq!(realm.vm().reg_top, 0);
        Ok(())
    }

    #[test]
    fn call_ic_records_js_proto_closures_builtins_and_polymorphic() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        realm.eval(
            r#"
            function makeAdder(k) {
                return function(x) { return x + k; };
            }
            var add1 = makeAdder(1);
            var add2 = makeAdder(2);
            function callClosure(fn, x) { return fn(x); }
            callClosure(add1, 10);
            callClosure(add2, 20);

            function callBuiltins(arr, s, x) {
                arr.push(x);
                s.slice(0, 1);
                return Math.floor(x);
            }
            callBuiltins([1], "ab", 3.7);

            function other(x) { return x * 2; }
            function callPoly(fn, x) { return fn(x); }
            callPoly(add1, 5);
            callPoly(other, 5);
            "#,
        )?;

        let vm = realm.vm();
        let find_proto = |name: &str| vm.protos.iter().find(|p| p.name.as_deref() == Some(name));

        let call_closure = find_proto("callClosure").ok_or_else(|| {
            crate::error::EcmaError::TypeError("missing callClosure proto".into())
        })?;
        assert_eq!(call_closure.call_ics.len(), 1);
        assert!(matches!(
            call_closure.call_ics[0].target,
            crate::ic::CallTarget::JsProto { .. }
        ));
        assert_eq!(call_closure.call_ics[0].call_count, 1);
        assert!(call_closure.ic_epoch >= 1);

        let call_builtins = find_proto("callBuiltins").ok_or_else(|| {
            crate::error::EcmaError::TypeError("missing callBuiltins proto".into())
        })?;
        assert_eq!(call_builtins.call_ics.len(), 3);
        assert_eq!(
            call_builtins.call_ics[0].target,
            crate::ic::CallTarget::NativeBuiltin {
                id: crate::ic::BuiltinId::ArrayPush,
            }
        );
        assert_eq!(
            call_builtins.call_ics[1].target,
            crate::ic::CallTarget::NativeBuiltin {
                id: crate::ic::BuiltinId::StringSlice,
            }
        );
        assert_eq!(
            call_builtins.call_ics[2].target,
            crate::ic::CallTarget::NativeBuiltin {
                id: crate::ic::BuiltinId::MathFloor,
            }
        );
        assert!(call_builtins.ic_epoch >= 3);

        let call_poly = find_proto("callPoly")
            .ok_or_else(|| crate::error::EcmaError::TypeError("missing callPoly proto".into()))?;
        assert_eq!(call_poly.call_ics.len(), 1);
        assert!(matches!(
            call_poly.call_ics[0].target,
            crate::ic::CallTarget::PolyJs { len: 2, targets } if targets[0] != targets[1]
        ));
        assert_eq!(call_poly.call_ics[0].call_count, 2);
        assert!(call_poly.ic_epoch >= 2);
        Ok(())
    }

    #[test]
    fn evict_modules_with_prefix_and_major_gc_reclaim_module_graph() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let _ = realm.eval_module(
            "axp-frame://1/0|a.js",
            r#"
            const tag = (s) => s;
            const tpl = tag`frame-1-a`;
            const big = "x".repeat(4096);
            export function readA() { return tpl[0] + ":" + big.length; }
            "#,
        )?;
        let _ = realm.eval_module(
            "axp-frame://1/0|b.js",
            r#"
            export const valB = "frame-1-b-const";
            "#,
        )?;
        let keep_ns = realm.eval_module(
            "axp-frame://2/0|keep.js",
            r#"
            const tag = (s) => s;
            export function readKeep() { return tag`frame-2-keep`[0]; }
            "#,
        )?;
        realm
            .vm_mut()
            .cur_realm
            .globals
            .insert("keepNs".into(), keep_ns);
        assert_eq!(realm.vm().cur_realm.modules.len(), 3);
        let live_before = realm.live_bytes();

        let evicted = realm.evict_modules_with_prefix("axp-frame://1/0|");
        assert_eq!(evicted, 2);
        assert_eq!(realm.vm().cur_realm.modules.len(), 1);
        assert!(!realm.evict_module("axp-frame://1/0|a.js"));

        let reclaimed = realm.collect_garbage();
        assert!(
            reclaimed > 4096,
            "expected >4KiB reclaimed, got {reclaimed}"
        );
        assert!(realm.live_bytes() < live_before);
        // Evicted module's tagged template should be removed; kept module's template survives.
        let keep_val = realm.eval("keepNs.readKeep()")?;
        assert_eq!(realm.format_value(keep_val), "frame-2-keep");
        // Only the live kept module's template site remains cached after GC.
        let _ = realm.collect_garbage();
        assert_eq!(
            realm
                .vm()
                .eval_templates
                .values()
                .map(FxHashMap::len)
                .sum::<usize>(),
            1
        );
        Ok(())
    }

    #[test]
    fn major_gc_reclaims_unreachable_protos_str_cache_and_template_cache() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            max_script_cache_bytes: Some(0),
            ..VmConfig::default()
        })?;
        // Keep one live closure with a nested child closure and a tagged template literal.
        realm.eval(
            r#"
            function tag(s) { return s; }
            var liveFn = function() {
                const t = tag`keep-me`;
                const child = () => "child-const";
                return [t, child()];
            };
            var firstTpl = liveFn()[0];
            "#,
        )?;
        let initial_templates = realm
            .vm()
            .eval_templates
            .values()
            .map(FxHashMap::len)
            .sum::<usize>();
        assert_eq!(initial_templates, 1);

        // Repeatedly evaluate one-shot scripts with unique constants and tagged templates.
        for i in 0..40 {
            let src = format!(
                r#"
                (function() {{
                    const tag = (s) => s;
                    const t = tag`ephemeral-tpl-{i}`;
                    const s = "ephemeral-const-string-{i}";
                    return t[0].length + s.length;
                }})();
                "#
            );
            let _ = realm.eval(&src)?;
        }
        assert!(
            realm
                .vm()
                .eval_templates
                .values()
                .map(FxHashMap::len)
                .sum::<usize>()
                > 20
        );
        let proto_count = realm.vm().protos.len();

        let _ = realm.collect_garbage();

        // All 40 one-shot tagged template cache entries must be swept in the same Major GC.
        assert_eq!(
            realm
                .vm()
                .eval_templates
                .values()
                .map(FxHashMap::len)
                .sum::<usize>(),
            1
        );
        let dead_protos = realm.vm().protos.iter().filter(|p| p.is_dead()).count();
        let truncated_protos = proto_count.saturating_sub(realm.vm().protos.len());
        let reclaimed_protos = dead_protos + truncated_protos;
        assert!(
            reclaimed_protos >= 40,
            "expected >=40 dead protos reclaimed out of {proto_count}, got {reclaimed_protos} (dead={dead_protos}, truncated={truncated_protos})"
        );
        // Dead protos must also have empty proto_str_cache rows.
        for (pid, p) in realm.vm().protos.iter().enumerate() {
            if p.is_dead()
                && let Some(row) = realm.vm().proto_str_cache.get(pid)
            {
                assert!(row.is_empty(), "dead proto {pid} still had proto_str_cache");
            }
        }
        // Live closure, its nested child closure, and its tagged template identity must survive.
        let same_identity = realm.eval("liveFn()[0] === firstTpl")?;
        assert_eq!(same_identity, JsValue::from_bool(true));
        let child_val = realm.eval("liveFn()[1]")?;
        assert_eq!(realm.format_value(child_val), "child-const");
        Ok(())
    }

    #[test]
    fn dead_bound_functions_and_native_props_reclaimed_on_major_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let bound_val = realm.eval(
            r#"
            var __liveBound = (function() {
                const payload = { big: "x".repeat(4096) };
                const extra = { y: "y".repeat(4096) };
                function target(a, b) { return this.big.length + a.y.length + b; }
                const b = target.bind(payload, extra);
                b.customTag = "bound-tag";
                Object.setPrototypeOf(b, { customProtoVal: 99 });
                return b;
            })();
            __liveBound
            "#,
        )?;
        let bound_h = bound_val
            .as_handle()
            .ok_or_else(|| EcmaError::TypeError("expected bound fn handle".into()))?;
        let bound_id = match realm.vm().heap.native_fn(bound_h) {
            Some(id) => id.0,
            _ => return Err(EcmaError::TypeError("expected NativeFn".into())),
        };

        // Live bound function must retain its target, thisArg, boundArgs, props, and proto across Major GC.
        let _ = realm.collect_garbage();
        assert_eq!(realm.eval("__liveBound(7)")?, JsValue::from_int(8199));
        let tag_val = realm.eval("__liveBound.customTag")?;
        assert_eq!(realm.format_value(tag_val), "bound-tag");
        assert_eq!(
            realm.eval("__liveBound.customProtoVal")?,
            JsValue::from_int(99)
        );
        assert!(realm.vm().native_props.contains_key(&bound_id));
        assert!(realm.vm().native_protos.contains_key(&bound_id));

        // Drop the bound function and create 30 more unreachable bound functions.
        realm.eval(
            r#"
            __liveBound = null;
            for (let i = 0; i < 30; i++) {
                const ctx = { data: "z".repeat(1024) };
                const f = (function() { return this.data.length; }).bind(ctx, { n: i });
                f.ephemeral = i;
            }
            "#,
        )?;
        let before_bytes = realm.vm().heap.live_bytes();
        let reclaimed = realm.collect_garbage();
        let after_bytes = realm.vm().heap.live_bytes();
        assert!(
            reclaimed >= 30_000,
            "expected dead bound graphs reclaimed, got {reclaimed} (before={before_bytes}, after={after_bytes})"
        );
        assert!(
            matches!(
                realm.vm().natives.get(bound_id as usize),
                Some(NativeCallable::Dead)
            ),
            "expected dead bound native slot tombstoned"
        );
        assert!(
            !realm.vm().native_props.contains_key(&bound_id),
            "expected dead bound native_props removed"
        );
        assert!(
            !realm.vm().native_protos.contains_key(&bound_id),
            "expected dead bound native_protos removed"
        );
        Ok(())
    }

    #[test]
    fn dead_young_bound_function_reclaimed_in_minor_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        // Establish baseline after a major GC so young gen is clean.
        let _ = realm.collect_garbage();
        let before_minor = realm.vm().heap.minor_gc_runs();

        // Keep one live young bound fn and drop a dead young bound fn with a large thisArg.
        realm.eval(
            r#"
            var __keep = (function(x) { return this.n + x; }).bind({ n: 40 }, 2);
            (function() {
                const deadThis = { blob: "m".repeat(16384) };
                return (function() { return this.blob.length; }).bind(deadThis);
            })();
            "#,
        )?;
        // The script stays below the nursery budget: stress mode asks for the minor GC.
        // It is off during `eval`, so the dead objects are still young.
        realm.vm_mut().heap.set_gc_stress(true);
        let reclaimed = realm.vm_mut().collect_garbage_auto();
        realm.vm_mut().heap.set_gc_stress(false);
        assert!(
            realm.vm().heap.minor_gc_runs() > before_minor,
            "expected minor GC to run"
        );
        assert!(
            reclaimed >= 16_384,
            "expected dead young bound thisArg reclaimed in minor GC, got {reclaimed}"
        );
        assert_eq!(realm.eval("__keep()")?, JsValue::from_int(42));
        Ok(())
    }

    #[test]
    fn abandoned_async_continuation_reclaimed_on_major_gc() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        // Establish baseline after a major GC.
        let _ = realm.collect_garbage();

        // 1. Abandoned async continuation holding a 32 KiB payload.
        realm.eval(
            r#"
            (async function() {
                const payload = "a".repeat(32768);
                await new Promise(() => {});
                return payload.length;
            })();
            "#,
        )?;
        assert_eq!(realm.vm().async_continuations.len(), 1);
        let before_bytes = realm.vm().heap.live_bytes();
        let _ = realm.collect_garbage();
        let after_bytes = realm.vm().heap.live_bytes();
        assert!(
            realm.vm().async_continuations.is_empty(),
            "expected abandoned async continuation to be swept"
        );
        assert!(
            before_bytes.saturating_sub(after_bytes) >= 30_000,
            "expected >= 30 KiB reclaimed, before={before_bytes}, after={after_bytes}"
        );

        // 2. Reachable suspended async continuation survives major GC and resolves cleanly.
        realm.eval(
            r#"
            var __resolve;
            var __result = 0;
            (async function() {
                const payload = "b".repeat(1024);
                const val = await new Promise((res) => { __resolve = res; });
                __result = val + payload.length;
            })();
            "#,
        )?;
        assert_eq!(realm.vm().async_continuations.len(), 1);
        let _ = realm.collect_garbage();
        assert_eq!(
            realm.vm().async_continuations.len(),
            1,
            "expected reachable async continuation to survive major GC"
        );
        realm.eval("__resolve(7);")?;
        realm.drain_microtasks()?;
        assert_eq!(realm.eval("__result")?, JsValue::from_int(1031));
        assert!(realm.vm().async_continuations.is_empty());
        Ok(())
    }

    #[test]
    fn derived_ctor_early_return_preserves_this() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let ok = realm.eval(
            r#"
            class DataModelObject {
              static ensureSingleton(id, obj) { return new (this)(id, obj); }
              constructor(id) { this._id = id; }
            }
            class CommitSet extends DataModelObject {
              constructor(id) {
                super(id);
                this._repositoryToCommitMap = new Map();
                if (id > 0) return;
                this._extra = 1;
              }
            }
            class MeasurementCommitSet extends CommitSet {
              constructor(id, val) {
                super(id);
                this._repositoryToCommitMap.set("k", val);
              }
            }
            const m = MeasurementCommitSet.ensureSingleton(1, 42);
            m._id === 1 && m._repositoryToCommitMap.get("k") === 42 && (m instanceof MeasurementCommitSet)
            "#,
        )?;
        assert_eq!(ok, JsValue::from_bool(true));
        Ok(())
    }

    #[test]
    fn derived_ctor_return_edge_cases() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let ok = realm.eval(
            r#"
            class Base {
              constructor(id) { this._id = id; }
            }
            class ReturnBeforeSuper extends Base {
              constructor() {
                return;
                super(1);
              }
            }
            let threwRef = false;
            try {
              new ReturnBeforeSuper();
            } catch (e) {
              threwRef = e instanceof ReferenceError;
            }
            class ObjectBeforeSuper extends Base {
              constructor() {
                return { custom: 99 };
                super(2);
              }
            }
            const beforeObj = new ObjectBeforeSuper();
            class ObjectAfterSuper extends Base {
              constructor(id) {
                super(id);
                return { custom: 77 };
              }
            }
            const afterObj = new ObjectAfterSuper(3);
            class ReturnUndefinedAfterSuper extends Base {
              constructor(id) {
                super(id);
                this._extra = 123;
                return undefined;
              }
            }
            const undefRet = new ReturnUndefinedAfterSuper(4);
            threwRef
              && beforeObj.custom === 99
              && !(beforeObj instanceof ObjectBeforeSuper)
              && afterObj.custom === 77
              && !(afterObj instanceof ObjectAfterSuper)
              && undefRet instanceof ReturnUndefinedAfterSuper
              && undefRet._id === 4
              && undefRet._extra === 123
            "#,
        )?;
        assert_eq!(ok, JsValue::from_bool(true));
        Ok(())
    }

    #[test]
    fn array_destructuring_locals_not_clobbered_by_body_temps() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let ok = realm.eval(
            r#"
            // 1. Arrow / function array-destructured params + heavy body temp pressure.
            const sumPair = ([a, b]) => {
              const t = (((1 + 2) * (3 + 4)) + ((5 + 6) * (7 + 8))) + ((9 + 10) * (11 + 12));
              let acc = t - t;
              for (const x of a) acc += x;
              for (const y of b) acc += y;
              return acc;
            };
            const r1 = sumPair([[1, 2, 3], [4, 5, 6]]);

            // 2. for (const [k, v] of entries) + heavy body temp pressure before iterating v.
            const entries = [['x', [10, 20]], ['y', [30, 40]]];
            let r2 = 0;
            for (const [k, v] of entries) {
              const noise = (((1 + 2) * (3 + 4)) + ((5 + 6) * (7 + 8))) + k.length;
              r2 += noise - noise;
              for (const n of v) r2 += n;
            }

            // 3. catch ([a, b]) + heavy body temp pressure.
            let r3 = 0;
            try {
              throw [[7, 8], [9, 10]];
            } catch ([a, b]) {
              const noise = (((1 + 2) * (3 + 4)) + ((5 + 6) * (7 + 8)));
              r3 += noise - noise;
              for (const n of [...a, ...b]) r3 += n;
            }

            // 4. Promise.all(...).then(([a, b]) => ...)
            globalThis.__pRes = 0;
            Promise.all([[1, 2], [3, 4]]).then(([a, b]) => {
              const noise = (((1 + 2) * (3 + 4)) + ((5 + 6) * (7 + 8)));
              let s = noise - noise;
              for (const n of a) s += n;
              for (const n of b) s += n;
              globalThis.__pRes = s;
            });

            // 5. Custom [Symbol.iterator] on a Function object.
            function fnIter() {}
            fnIter[Symbol.iterator] = function* () { yield 11; yield 22; };
            let r5 = 0;
            for (const n of fnIter) r5 += n;
            const r5b = Array.from(fnIter);

            r1 === 21 && r2 === 100 && r3 === 34 && r5 === 33 && r5b.length === 2 && r5b[1] === 22
            "#,
        )?;
        realm.vm_mut().drain_microtasks()?;
        let p_res = realm.eval("globalThis.__pRes")?;
        assert_eq!(ok, JsValue::from_bool(true));
        assert_eq!(p_res, JsValue::from_int(10));
        Ok(())
    }

    #[test]
    fn reentrant_promise_and_builtin_ctors_succeed() -> EcmaResult<()> {
        let mut realm = crate::runtime::Realm::new()?;
        realm.eval(
            r#"
            globalThis.__p1 = 0;
            globalThis.__p2 = 0;
            new Promise((resolve) => {
                Promise.resolve(11).then(resolve);
            }).then((v) => { globalThis.__p1 = v; });
            new Promise((r1) => {
                new Promise((r2) => r2(22)).then(r1);
            }).then((v) => { globalThis.__p2 = v; });
            globalThis.__d = new Date({ valueOf() { return new Date(1000).getTime(); } }).getTime();
            globalThis.__s = new String({ toString() { return String(new String("ok")); } }).toString();
            "#,
        )?;
        realm.vm_mut().drain_microtasks()?;
        assert_eq!(realm.eval("globalThis.__p1")?, JsValue::from_int(11));
        assert_eq!(realm.eval("globalThis.__p2")?, JsValue::from_int(22));
        assert_eq!(realm.eval("globalThis.__d")?.as_number(), Some(1000.0));
        assert_eq!(
            realm.eval("globalThis.__s === 'ok'")?,
            JsValue::from_bool(true)
        );
        Ok(())
    }

    #[test]
    fn classic_script_hoists_global_vars_without_clobbering() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        // 1. Strict classic script self-referencing var initializer (BMark THREE / Backbone app).
        let r1 = realm.eval("\"use strict\"; var X = X || 42; X")?;
        assert_eq!(r1, JsValue::from_int(42));

        // 2. Subsequent script preserves existing global binding.
        let r2 = realm.eval("\"use strict\"; var X = X || 99; X")?;
        assert_eq!(r2, JsValue::from_int(42));

        // 3. Bare `var X;` without initializer must not clobber existing value.
        let r3 = realm.eval("\"use strict\"; var X; X")?;
        assert_eq!(r3, JsValue::from_int(42));

        // 4. Existing property on globalThis is preserved and not shadowed with undefined.
        realm.eval("globalThis.THREE = { rev: 7 };")?;
        let r4 = realm.eval("\"use strict\"; var THREE = THREE || {}; THREE.rev")?;
        assert_eq!(r4, JsValue::from_int(7));

        // 5. Hoisted var inside untaken branch is defined as undefined.
        let r5 = realm.eval("\"use strict\"; if (false) { var Y = 1; } Y === undefined")?;
        assert_eq!(r5, JsValue::from_bool(true));

        // 6. Destructured var bindings are hoisted before evaluating RHS.
        let r6 = realm.eval(
            "\"use strict\"; var { p, q } = (p === undefined && q === undefined) ? { p: 3, q: 4 } : { p: 0, q: 0 }; p + q",
        )?;
        assert_eq!(r6, JsValue::from_int(7));
        Ok(())
    }

    #[test]
    fn major_gc_reuses_native_slots_and_truncates_trailing_dead_protos() -> EcmaResult<()> {
        let mut realm = crate::Realm::with_config(VmConfig {
            max_script_cache_bytes: Some(0),
            ..VmConfig::default()
        })?;
        realm.vm_mut().collect_garbage();
        let base_protos = realm.vm().protos.len();
        let base_natives = realm.vm().natives.len();

        let mut iter1_protos = 0usize;
        let mut iter1_natives = 0usize;
        for iter in 0..10 {
            let sum = realm.eval(
                r#"
                (function() {
                    function f(x) { return x + this.v; }
                    let acc = 0;
                    for (let i = 0; i < 64; i++) {
                        const b = f.bind({ v: i });
                        acc += b(1);
                    }
                    return acc;
                })()
                "#,
            )?;
            assert_eq!(sum, JsValue::from_int(2080));
            realm.vm_mut().collect_garbage();
            if iter == 0 {
                iter1_protos = realm.vm().protos.len();
                iter1_natives = realm.vm().natives.len();
            } else {
                assert_eq!(
                    realm.vm().protos.len(),
                    base_protos,
                    "trailing dead protos must be truncated back to baseline on iter {iter}"
                );
                assert_eq!(
                    realm.vm().natives.len(),
                    iter1_natives,
                    "dead Bound native slots must be reused instead of growing Vm::natives on iter {iter}"
                );
            }
        }
        assert_eq!(iter1_protos, base_protos);
        assert!(iter1_natives <= base_natives + 64);
        Ok(())
    }

    #[test]
    fn set_global_and_remove_global_clear_global_consts() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let v1 = realm.eval("const additionalStyleSheet = 1; additionalStyleSheet")?;
        assert_eq!(v1, JsValue::from_int(1));

        // Resetting via set_global (browsr iframe teardown path) must clear the const lock.
        realm
            .vm_mut()
            .set_global("additionalStyleSheet", JsValue::undefined());
        let v2 = realm.eval("const additionalStyleSheet = 2; additionalStyleSheet")?;
        assert_eq!(v2, JsValue::from_int(2));

        // Removing via remove_global must also clear both the binding and const lock.
        realm.vm_mut().remove_global("additionalStyleSheet");
        assert_eq!(realm.vm().get_global("additionalStyleSheet"), None);
        let v3 = realm.eval("const additionalStyleSheet = 3; additionalStyleSheet")?;
        assert_eq!(v3, JsValue::from_int(3));
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn fn_call_apply_bits_populated_after_realm_new() -> EcmaResult<()> {
        let realm = crate::Realm::new()?;
        assert_ne!(realm.vm().cur_realm.fn_call_bits, 0);
        assert_ne!(realm.vm().cur_realm.fn_apply_bits, 0);
        Ok(())
    }

    #[test]
    fn gc_stats_track_counts_reasons_times_and_fn_ids() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let initial = realm.stats();
        assert_eq!(initial.gc_full_count, 0);
        assert_eq!(initial.gc_minor_count, 0);
        assert_eq!(initial.gc_req_embedder, 0);
        assert_eq!(initial.gc_req_threshold, 0);
        assert_eq!(initial.gc_req_buffer, 0);
        assert_eq!(initial.gc_req_over_limit, 0);
        assert_eq!(initial.gc_req_code_reclaim, 0);
        assert_eq!(initial.fn_ids_total, realm.vm().protos.len());
        assert_eq!(
            initial.fn_ids_live,
            realm.vm().protos.iter().filter(|p| !p.is_dead()).count()
        );

        let _ = realm.collect_garbage();
        let after_embedder = realm.stats();
        assert_eq!(after_embedder.gc_full_count, 1);
        assert_eq!(after_embedder.gc_req_embedder, 1);
        assert_eq!(after_embedder.gc_last_full_live_bytes, realm.live_bytes());
        assert_eq!(
            after_embedder.gc_full_time_ns,
            realm.vm().stats().gc_full_time_ns
        );
        let _ = realm.eval("function f_stat() { return 1; } f_stat()");
        let after_fn = realm.stats();
        assert!(after_fn.fn_ids_total >= initial.fn_ids_total);
        assert!(after_fn.fn_ids_live >= 1);

        let _ = realm.vm_mut().collect_garbage_auto();
        let after_auto = realm.stats();
        assert_eq!(after_auto.gc_req_threshold, 1);
        assert_eq!(after_auto.gc_full_count + after_auto.gc_minor_count, 2);

        let cap = realm.vm().heap.max_heap_bytes();
        let _ = realm
            .vm_mut()
            .reserve_buffer_bytes(cap.saturating_add(1), &[]);
        let after_buf = realm.stats();
        assert_eq!(after_buf.gc_req_buffer, 1);
        assert_eq!(
            after_buf.gc_full_count + after_buf.gc_minor_count,
            after_buf.gc_req_threshold
                + after_buf.gc_req_over_limit
                + after_buf.gc_req_buffer
                + after_buf.gc_req_embedder
                + after_buf.gc_req_code_reclaim
        );
        Ok(())
    }

    #[test]
    fn cache_type_sizes_within_limits() {
        let ic_slot = std::mem::size_of::<crate::ic::IcSlot>();
        let property_ic = std::mem::size_of::<crate::ic::PropertyIc>();
        let property_ic_entry = std::mem::size_of::<crate::ic::IcEntry>();
        let proto_ic_entry = std::mem::size_of::<crate::ic::ProtoIcEntry>();
        let transition_ic_entry = std::mem::size_of::<crate::ic::TransitionIcEntry>();
        let live_proto_ic = std::mem::size_of::<crate::ic::LiveProtoIc>();
        let call_ic = std::mem::size_of::<crate::ic::CallIc>();
        let global_ic_entry = std::mem::size_of::<GlobalIcEntry>();
        let global_ic_slot = std::mem::size_of::<crate::ic::GlobalIcSlot>();
        let function_proto = std::mem::size_of::<FunctionProto>();
        eprintln!(
            "IcSlot={ic_slot} PropertyIc={property_ic} IcEntry={property_ic_entry} \
             ProtoIcEntry={proto_ic_entry} TransitionIcEntry={transition_ic_entry} \
             LiveProtoIc={live_proto_ic} CallIc={call_ic} GlobalIcEntry={global_ic_entry} \
             GlobalIcSlot={global_ic_slot} FunctionProto={function_proto}"
        );
        assert!(ic_slot <= 16, "IcSlot must be <= 16 bytes, got {ic_slot}");
    }

    #[test]
    fn eval_module_shared_refreshes_proto_ic_gc_epoch() -> EcmaResult<()> {
        let mut vm = Vm::new(VmConfig::default());
        let src: Arc<str> = Arc::from("export const v = 42; export function getV() { return v; }");
        let _ = vm.eval_module_shared("file:///ic_epoch_a.mjs", Arc::clone(&src))?;
        let proto_count_before = vm.protos.len();
        assert!(proto_count_before > 0);
        let epoch_before = vm.full_gc_ic_epoch;

        let _ = vm.collect_garbage();
        assert!(vm.full_gc_ic_epoch > epoch_before);
        let epoch_after_gc = vm.full_gc_ic_epoch;

        let ns = vm.eval_module_shared("file:///ic_epoch_b.mjs", src)?;
        let get_v = vm.get_property(ns, "getV")?;
        let result = vm.call_value(get_v, JsValue::undefined(), &[])?;
        assert_eq!(result.as_int(), Some(42));

        let Some(handle) = get_v.as_handle() else {
            return Err(EcmaError::TypeError("expected function handle".to_owned()));
        };
        let fn_proto_id = match vm.heap.cell(handle) {
            Some(crate::heap::CellRef::Function(c)) => c.proto_id(),
            _ => return Err(EcmaError::TypeError("expected function".to_owned())),
        };
        assert_eq!(vm.protos[fn_proto_id as usize].ic_gc_epoch, epoch_after_gc);
        // Also verify the top-level `<module>` entry proto itself was refreshed by `push_frame`.
        let module_entry_pid = vm
            .protos
            .iter()
            .enumerate()
            .rev()
            .find(|(_, p)| p.name.as_deref() == Some("<module>"))
            .map(|(i, _)| i)
            .ok_or_else(|| EcmaError::TypeError("missing <module> proto".to_owned()))?;
        assert_eq!(
            vm.protos[module_entry_pid].ic_gc_epoch, epoch_after_gc,
            "top-level <module> entry proto ic_gc_epoch must be refreshed on push_frame"
        );
        Ok(())
    }

    #[test]
    fn record_bound_fn_same_target_marks_proto_ic_young() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let vm = realm.vm_mut();
        vm.eval_source(
            "function tgt(a) { return this.x + a; }
             function caller(f) { return f(1); }
             globalThis.b1 = tgt.bind({ x: 10 });
             globalThis.b2 = tgt.bind({ x: 20 });
             caller(globalThis.b1);",
        )?;
        let caller_val = vm.eval_source("caller")?;
        let caller_pid = match caller_val.as_handle().and_then(|h| vm.heap.cell(h)) {
            Some(crate::heap::CellRef::Function(c)) => c.proto_id(),
            _ => return Err(EcmaError::TypeError("expected caller fn".to_owned())),
        };
        // Simulate minor GC clearing `ic_young_seen` while `b1` stays live in `call_ic`.
        if let Some(seen) = vm.ic_young_seen.get_mut(caller_pid as usize) {
            *seen = false;
        }
        vm.ic_young_protos.clear();
        // Calling `caller(b2)` overwrites `call_ic` + `bound_call_ics` for the same target proto.
        let r2 = vm.eval_source("caller(globalThis.b2);")?;
        assert_eq!(r2.as_int(), Some(21));
        assert!(
            vm.ic_young_seen
                .get(caller_pid as usize)
                .copied()
                .unwrap_or(false),
            "overwriting BoundFn call IC with a new bound function must mark proto young"
        );
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn gc_with_stack_anchor(vm: &mut Vm, stack_top: usize, minor_first: bool) {
        let prev = vm.jit_stack_top;
        vm.jit_stack_top = stack_top;
        if minor_first {
            let _ = vm.collect_garbage_auto();
        }
        let _ = vm.collect_garbage();
        vm.jit_stack_top = prev;
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn test_keep_on_stack_and_collect(vm: &mut Vm, word: u64) {
        let anchor = 0u64;
        let top = (&raw const anchor) as usize;
        let slot = std::hint::black_box(word);
        gc_with_stack_anchor(vm, top, true);
        let _ = std::hint::black_box(slot);
    }

    #[cfg(feature = "jit")]
    #[test]
    fn conservative_gc_keeps_cell_in_native_stack_slot() -> EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let vm = realm.vm_mut();
        let obj = vm.heap.alloc_object(None)?;
        let cell = obj.index();
        let bits = JsValue::from_handle(obj).to_bits();
        test_keep_on_stack_and_collect(vm, bits);
        assert!(
            vm.heap.gc().is_live(cell),
            "cell alive only in native stack slot must survive minor and full GC"
        );
        // Once no longer referenced on the stack, full GC reclaims it.
        let _ = vm.collect_garbage();
        assert!(
            !vm.heap.gc().is_live(cell),
            "unreferenced cell should be reclaimed after leaving stack frame"
        );
        Ok(())
    }

    #[cfg(feature = "jit")]
    #[test]
    fn conservative_gc_keeps_small_and_large_cells_via_interior_ptr() -> EcmaResult<()> {
        struct NoopHost;
        impl crate::gc::GcHost for NoopHost {
            fn trace_roots(&mut self, _: &crate::gc::Arena, _: &mut crate::gc::Tracer<'_>) {}
            fn trace_cell(
                &mut self,
                _: &crate::gc::Arena,
                _: u32,
                _: u8,
                _: &mut crate::gc::Tracer<'_>,
            ) {
            }
        }

        let mut realm = crate::Realm::new()?;
        let vm = realm.vm_mut();
        let small = vm.heap.alloc_object(None)?;
        let small_cell = small.index();
        let (base, _) = vm.heap.gc().arena_byte_range();
        let small_interior = (base + (small_cell as usize) * 8 + 16) as u64;

        let large_cell = vm
            .heap
            .gc_mut()
            .alloc_without_gc(
                &mut NoopHost,
                3000,
                crate::gc::CellInit {
                    kind: HeapKind::Object as u8,
                    ..Default::default()
                },
            )
            .map_err(|e| EcmaError::RangeError(format!("large alloc failed: {e}")))?;
        let large_head_interior = (base + (large_cell as usize) * 8 + 16) as u64;
        let large_tail_interior = (base + (large_cell as usize + 2048) * 8 + 16) as u64;

        // Verify direct lookup works for small, large head, and large tail.
        let mut found_small = false;
        vm.heap
            .find_live_handle_for_stack_word(small_interior, &mut |h| {
                if h.index() == small_cell {
                    found_small = true;
                }
            });
        assert!(found_small, "interior pointer must resolve to small cell");

        let mut found_large_head = false;
        vm.heap
            .find_live_handle_for_stack_word(large_head_interior, &mut |h| {
                if h.index() == large_cell {
                    found_large_head = true;
                }
            });
        assert!(
            found_large_head,
            "interior pointer in LargeHead must resolve to large cell"
        );

        let mut found_large_tail = false;
        vm.heap
            .find_live_handle_for_stack_word(large_tail_interior, &mut |h| {
                if h.index() == large_cell {
                    found_large_tail = true;
                }
            });
        assert!(
            found_large_tail,
            "interior pointer in LargeTail must resolve to large cell"
        );

        test_keep_on_stack_and_collect(vm, small_interior);
        assert!(
            vm.heap.gc().is_live(small_cell),
            "small cell alive only via interior pointer must survive minor and full GC"
        );

        test_keep_on_stack_and_collect(vm, large_tail_interior);
        assert!(
            vm.heap.gc().is_live(large_cell),
            "large cell alive only via LargeTail interior pointer must survive minor and full GC"
        );

        let _ = vm.collect_garbage();
        assert!(
            !vm.heap.gc().is_live(small_cell),
            "small cell should be reclaimed once interior pointer leaves stack"
        );
        assert!(
            !vm.heap.gc().is_live(large_cell),
            "large cell should be reclaimed once interior pointer leaves stack"
        );
        Ok(())
    }
}
