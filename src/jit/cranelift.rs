//! Cranelift IR-to-native-machine-code compiler for hot ECMAScript bytecode functions.
//!
//! Every virtual register holds a raw 64-bit NaN-boxed [`JsValue`]
//! bit pattern (`types::I64`), allowing exact zero-conversion interop with the VM frame
//! and seamless deoptimization back to the interpreter at any bytecode PC.

use std::cell::Cell;
use std::collections::HashSet;
use std::mem::offset_of;
use std::sync::Arc;

use cranelift_codegen::Context;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, InstBuilder, MemFlagsData, SigRef, Signature, StackSlot,
    StackSlotData, StackSlotKind, Value, types,
};
use cranelift_codegen::isa::{self, CallConv, TargetIsa};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use target_lexicon::Triple;

use crate::bytecode::{Constant, FunctionProto, OpCode};
use crate::heap::{
    FAST_META_ARRAY, FAST_META_INLINE_ARRAY, FAST_META_NO_PROTO, FAST_META_TA_F32,
    FAST_META_TA_F64, FAST_META_TA_I8, FAST_META_TA_I16, FAST_META_TA_I32, FAST_META_TA_U8,
    FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32, FN_BOUND_NEW_TARGET_OFFSET,
    FN_BOUND_THIS_OFFSET, FN_PROTOTYPE_OFFSET, FN_STATE_ARROW_MASK, FN_STATE_BOUND_THIS,
    FN_STATE_OFFSET, FN_STATE_REALM_SHIFT, FN_SUPER_CTOR_OFFSET, INLINE_ARRAY_CAP,
    INLINE_PROP_SLOTS,
};
use crate::ic::GlobalIcSlot;
use crate::jit::exec_mem::ExecMem;
use crate::jit::ir::{
    self, ObjectLiteralInitAction, ObjectLiteralInitPlan, VirtualAccess, VirtualAllocKind,
    VirtualAllocPlan, WrappingFusion, WrappingOp,
};
use crate::jit::runtime::{
    CONTEXT_OP_COPY, CONTEXT_OP_POP, CONTEXT_OP_PUSH, JitContext, JitHelpers, SINGLE_OP_BAILOUT,
    SINGLE_OP_OK, SINGLE_OP_RETURN,
};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::GlobalIcEntry;

mod runtime_ops;

/// Return status: `ctx.out_bits` holds a raw NaN-boxed `JsValue` payload.
pub const JIT_STATUS_OK_INT: i32 = 0;

/// Return status: legacy boolean result tag.
pub const JIT_STATUS_OK_BOOL: i32 = 1;

/// Return status: legacy `undefined` result tag.
pub const JIT_STATUS_OK_UNDEF: i32 = 2;

/// Return status: cooperative fuel budget hit zero during a loop back-edge.
pub const JIT_STATUS_FUEL_EXHAUSTED: i32 = 3;

/// Return status: runtime assumption violated; caller resumes interpreter at `ctx.resume_pc`.
pub const JIT_STATUS_BAILOUT: i32 = 4;

/// Return status: a runtime helper trampoline recorded an error in `ctx.pending_error`.
pub const JIT_STATUS_ERROR: i32 = 5;

// NaN-boxing constants matching `crate::value`.
const CANONICAL_NAN: i64 = 0x7ff8_0000_0000_0000_u64 as i64;
const TAG_MASK: i64 = 0xfff8_0000_0000_0000_u64 as i64;
const TAG_PREFIX_MASK: i64 = 0xffff_0000_0000_0000_u64 as i64;
const TAG_INT: i64 = 0xfff9_0000_0000_0000_u64 as i64;
const TAG_BOOL: i64 = 0xfffa_0000_0000_0000_u64 as i64;
const TAG_NULL: i64 = 0xfffb_0000_0000_0000_u64 as i64;
const TAG_UNDEFINED: i64 = 0xfffc_0000_0000_0000_u64 as i64;
const TAG_HANDLE: i64 = 0xfffd_0000_0000_0000_u64 as i64;
const TAG_EMPTY: i64 = 0xfffe_0000_0000_0000_u64 as i64;
const STRING_HANDLE_PREFIX: i64 = 0xfffd_0000_u32 as i64;
const OBJECT_HANDLE_PREFIX: i64 = 0xfffd_0001_u32 as i64;
pub(super) const ARRAY_HANDLE_PREFIX: i64 = 0xfffd_0002_u32 as i64;
const FUNCTION_HANDLE_PREFIX: i64 = 0xfffd_0003_u32 as i64;
pub(super) const MAP_HANDLE_PREFIX: i64 = 0xfffd_0006_u32 as i64;
pub(super) const SET_HANDLE_PREFIX: i64 = 0xfffd_0007_u32 as i64;
const TYPED_ARRAY_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::TypedArray as u8 as i64);
const BIGINT_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::BigInt as u8 as i64);
const REGEXP_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::RegExp as u8 as i64);
const DATA_VIEW_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::DataView as u8 as i64);
const PROXY_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::Proxy as u8 as i64);

fn builtin_proto_handle_prefix(kind: crate::value::HeapKind) -> Option<i64> {
    use crate::value::HeapKind;
    match kind {
        HeapKind::Array
        | HeapKind::RegExp
        | HeapKind::DataView
        | HeapKind::Map
        | HeapKind::Set
        | HeapKind::Promise
        | HeapKind::WeakMap
        | HeapKind::WeakSet
        | HeapKind::WeakRef
        | HeapKind::FinalizationRegistry
        | HeapKind::ArrayBuffer
        | HeapKind::SharedArrayBuffer
        | HeapKind::Symbol => Some(0xfffd_0000_u32 as i64 | (kind as u8 as i64)),
        _ => None,
    }
}

/// Result of attempting to compile or install native JIT machine code.
#[derive(Debug)]
pub enum CompileOutcome<T> {
    /// Compilation and executable memory installation succeeded.
    Compiled(T),
    /// The prototype is ineligible, unsupported, or failed outside memory limits.
    Unsupported,
    /// Executable memory allocation failed due to arena or process-wide code limits.
    NoRoom,
}

impl<T> CompileOutcome<T> {
    /// Converts this outcome into an `Option`, discarding the distinction between
    /// unsupported prototypes and capacity exhaustion.
    #[inline]
    pub fn ok(self) -> Option<T> {
        match self {
            Self::Compiled(v) => Some(v),
            Self::Unsupported | Self::NoRoom => None,
        }
    }

    /// Maps the compiled value while preserving `Unsupported` and `NoRoom`.
    #[inline]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> CompileOutcome<U> {
        match self {
            Self::Compiled(v) => CompileOutcome::Compiled(f(v)),
            Self::Unsupported => CompileOutcome::Unsupported,
            Self::NoRoom => CompileOutcome::NoRoom,
        }
    }
}

/// Outcome of executing a [`CompiledNativeFn`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitOutcome {
    /// Function returned a raw NaN-boxed `JsValue` bit pattern.
    Value(u64),
    /// Cooperative fuel budget reached zero at `resume_pc`.
    FuelExhausted {
        /// Bytecode PC of the loop back-edge that exhausted fuel.
        resume_pc: u32,
    },
    /// Runtime bailout requiring seamless resume in the bytecode interpreter.
    Bailout {
        /// Bytecode PC where the interpreter must resume.
        resume_pc: u32,
    },
    /// Runtime trampoline threw an error stored in `JitContext::pending_error`.
    Error {
        /// Bytecode PC after or at the trapping instruction.
        resume_pc: u32,
    },
}

/// Read-only view of a [`FunctionProto`] paired with its target VM's `live_proto_ics` base address.
///
/// The background worker never dereferences `live_proto_ics_base`; it only emits
/// `live_proto_ics_base + ic_idx * size_of::<LiveProtoIc>()` as an `iconst`.
#[derive(Clone, Copy)]
pub struct ProtoView<'a> {
    /// Function prototype metadata and bytecode.
    pub proto: &'a FunctionProto,
    /// Target VM's `proto.live_proto_ics.as_ptr() as usize` (`0` when empty).
    pub live_proto_ics_base: usize,
    /// Target VM's `proto.live_proto_ics.len()` (bounds check without cloning the slice).
    pub live_proto_ics_len: usize,
}

impl<'a> ProtoView<'a> {
    /// Creates a view referencing `proto`'s own `live_proto_ics` backing slice.
    #[inline]
    pub fn from_live(proto: &'a FunctionProto) -> Self {
        let live_proto_ics_base = if proto.live_proto_ics.is_empty() {
            0
        } else {
            proto.live_proto_ics.as_ptr() as usize
        };
        Self {
            proto,
            live_proto_ics_base,
            live_proto_ics_len: proto.live_proto_ics.len(),
        }
    }

    /// Computes the target-VM address of `live_proto_ics[ic_idx]` without dereferencing it.
    #[inline]
    fn live_proto_ic_addr(&self, ic_idx: u16) -> Option<usize> {
        let idx = ic_idx as usize;
        if self.live_proto_ics_base == 0 || idx >= self.live_proto_ics_len {
            return None;
        }
        let off = idx.checked_mul(std::mem::size_of::<crate::ic::LiveProtoIc>())?;
        self.live_proto_ics_base.checked_add(off)
    }
}

/// Single virtual frame inside a multi-frame deoptimization site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeoptFrame {
    /// Prototype ID of this virtual frame.
    pub proto_id: u32,
    /// Bytecode PC at which to resume or report in stack traces.
    pub resume_pc: u32,
}

/// Multi-frame deoptimization metadata (outermost caller to innermost inlined callee).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeoptSite {
    /// Virtual call-stack frames active at this deoptimization site.
    pub frames: Vec<DeoptFrame>,
}

/// Raw compiled machine-code bytes, boxed registers, deopt table, embedded `proto_id`s,
/// and recorded validity cell guards.
pub type CompiledBytes = (
    Vec<u8>,
    Vec<u16>,
    Vec<DeoptSite>,
    Vec<u32>,
    Vec<crate::vm::ValidityCellGuard>,
);

/// Per-compilation inlining telemetry recorded while building Cranelift IR.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InlineCompileStats {
    /// Call sites inlined into compiled code.
    pub calls_inlined: u32,
    /// Call sites refused because the call IC had no feedback yet.
    pub refused_no_feedback: u32,
    /// Call sites refused because feedback was not a JS `FunctionProto`.
    pub refused_not_js_proto: u32,
    /// Call sites refused because the callee prototype snapshot was unavailable.
    pub refused_no_snapshot: u32,
    /// Call sites refused because the callee failed the pure-inlining predicate.
    pub refused_not_pure: u32,
    /// Call sites refused because the caller was large in a non-optimizing compile.
    pub refused_large_fn_no_opt: u32,
    /// Call sites refused because the per-caller inline op budget was exhausted.
    pub refused_budget: u32,
    /// Call sites refused because polymorphic target count exceeded the inline cap.
    pub refused_poly_cap: u32,
}

/// Native machine code compiled from an eligible [`FunctionProto`].
#[derive(Debug)]
pub struct CompiledNativeFn {
    mem: ExecMem,
    code_size: usize,
    boxed_regs: Vec<u16>,
    deopt_sites: Vec<DeoptSite>,
    embedded_proto_ids: Box<[u32]>,
    validity_cells: Box<[std::sync::Arc<crate::vm::ValidityCell>]>,
    inline_stats: InlineCompileStats,
}

impl CompiledNativeFn {
    /// Installs precompiled machine-code bytes into `arena` (or a standalone [`ExecMem`]).
    pub fn from_bytes(
        code_bytes: &[u8],
        slot_count: usize,
        boxed_regs: Vec<u16>,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> Option<Self> {
        Self::from_bytes_with_deopt(code_bytes, slot_count, boxed_regs, Vec::new(), arena)
    }

    /// Installs precompiled machine-code bytes, distinguishing capacity exhaustion.
    pub fn from_bytes_checked(
        code_bytes: &[u8],
        slot_count: usize,
        boxed_regs: Vec<u16>,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> CompileOutcome<Self> {
        Self::from_bytes_with_deopt_checked(code_bytes, slot_count, boxed_regs, Vec::new(), arena)
    }

    /// Installs precompiled machine-code bytes together with its multi-frame [`DeoptSite`] table.
    pub fn from_bytes_with_deopt(
        code_bytes: &[u8],
        slot_count: usize,
        boxed_regs: Vec<u16>,
        deopt_sites: Vec<DeoptSite>,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> Option<Self> {
        Self::from_bytes_with_deopt_checked(code_bytes, slot_count, boxed_regs, deopt_sites, arena)
            .ok()
    }

    /// Installs precompiled machine-code bytes with deopt metadata, distinguishing capacity exhaustion.
    pub fn from_bytes_with_deopt_checked(
        code_bytes: &[u8],
        slot_count: usize,
        boxed_regs: Vec<u16>,
        deopt_sites: Vec<DeoptSite>,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> CompileOutcome<Self> {
        let code_size = code_bytes.len();
        let res = match arena {
            Some(arena) => arena.alloc_checked(code_bytes, slot_count),
            None => ExecMem::from_code_checked(code_bytes, slot_count),
        };
        let mem = match res {
            Ok(mem) => mem,
            Err(crate::jit::exec_mem::AllocError::NoRoom(_)) => return CompileOutcome::NoRoom,
            Err(crate::jit::exec_mem::AllocError::Other(_)) => return CompileOutcome::Unsupported,
        };
        CompileOutcome::Compiled(Self {
            mem,
            code_size,
            boxed_regs,
            deopt_sites,
            embedded_proto_ids: Box::new([]),
            validity_cells: Box::new([]),
            inline_stats: InlineCompileStats::default(),
        })
    }

    /// Attaches the list of function `proto_id` constants embedded in this machine code.
    #[inline]
    pub fn with_embedded_proto_ids(mut self, embedded_proto_ids: Vec<u32>) -> Self {
        self.embedded_proto_ids = embedded_proto_ids.into_boxed_slice();
        self
    }

    /// Attaches the validity cells whose version pointers are baked into this machine code.
    #[inline]
    pub fn with_validity_cells(
        mut self,
        validity_cells: Vec<std::sync::Arc<crate::vm::ValidityCell>>,
    ) -> Self {
        self.validity_cells = validity_cells.into_boxed_slice();
        self
    }

    /// Attaches per-compilation inlining statistics recorded for this native function.
    #[inline]
    pub fn with_inline_stats(mut self, inline_stats: InlineCompileStats) -> Self {
        self.inline_stats = inline_stats;
        self
    }

    /// Returns the per-compilation inlining statistics recorded for this native function.
    #[inline]
    pub fn inline_stats(&self) -> InlineCompileStats {
        self.inline_stats
    }

    /// Returns the function `proto_id` constants embedded in this machine code.
    #[inline]
    pub fn embedded_proto_ids(&self) -> &[u32] {
        &self.embedded_proto_ids
    }

    /// Appends this code region to the perf map when `ECMAR_PERF_MAP=1`.
    ///
    /// `tier` is one of `baseline`, `cl-fast`, `cl-speed`, `osr-fast`, `osr-speed`.
    pub(crate) fn note_perf_map(&self, name: Option<&str>, proto_id: u32, tier: &str) {
        let start = self.mem.as_ptr() as usize;
        crate::jit::perf_map::record(start, self.code_size, name, proto_id, tier);
    }

    /// Returns the multi-frame deoptimization table recorded for this compiled function.
    #[inline]
    pub fn deopt_sites(&self) -> &[DeoptSite] {
        &self.deopt_sites
    }
    /// Executes the compiled native function against `ctx`.
    pub fn execute(&self, ctx: &mut JitContext) -> JitOutcome {
        let status = self.mem.call(ctx);
        match status {
            JIT_STATUS_OK_INT => JitOutcome::Value(ctx.out_bits),
            JIT_STATUS_OK_BOOL => {
                JitOutcome::Value(JsValue::from_bool(ctx.out_bits != 0).to_bits())
            }
            JIT_STATUS_OK_UNDEF => JitOutcome::Value(JsValue::undefined().to_bits()),
            JIT_STATUS_FUEL_EXHAUSTED => JitOutcome::FuelExhausted {
                resume_pc: ctx.resume_pc,
            },
            JIT_STATUS_ERROR => JitOutcome::Error {
                resume_pc: ctx.resume_pc,
            },
            _ => JitOutcome::Bailout {
                resume_pc: ctx.resume_pc,
            },
        }
    }

    /// Executes the compiled native function against a raw `JitContext` pointer.
    ///
    /// Re-entrant callers reusing a persistent `Box<JitContext>` must save/restore
    /// dynamic per-entry fields around this call and must not hold a live
    /// `&mut JitContext` reference across it.
    pub fn execute_raw(&self, ctx: *mut JitContext) -> JitOutcome {
        let (status, out_bits, resume_pc) = self.mem.call_raw_with_out(ctx);
        match status {
            JIT_STATUS_OK_INT => JitOutcome::Value(out_bits),
            JIT_STATUS_OK_BOOL => JitOutcome::Value(JsValue::from_bool(out_bits != 0).to_bits()),
            JIT_STATUS_OK_UNDEF => JitOutcome::Value(JsValue::undefined().to_bits()),
            JIT_STATUS_FUEL_EXHAUSTED => JitOutcome::FuelExhausted { resume_pc },
            JIT_STATUS_ERROR => JitOutcome::Error { resume_pc },
            _ => JitOutcome::Bailout { resume_pc },
        }
    }

    /// Returns the sorted list of registers accessed through boxed-local trampolines.
    #[inline]
    pub fn boxed_regs(&self) -> &[u16] {
        &self.boxed_regs
    }

    /// Returns the raw native entry pointer for direct native-to-native JIT calls.
    #[inline]
    pub fn entry_ptr(&self) -> *const u8 {
        self.mem.as_ptr()
    }

    /// Returns the raw compiled machine code byte size (before page rounding).
    #[inline]
    pub fn code_size(&self) -> usize {
        self.code_size
    }

    /// Returns the page-aligned executable mapping size in bytes.
    #[inline]
    pub fn mapped_size(&self) -> usize {
        self.mem.len()
    }

    /// Returns an identifier unique to this function's backing slab or dedicated mapping.
    #[inline]
    pub fn slab_id(&self) -> usize {
        self.mem.slab_id()
    }

    /// Returns the number of parameters expected by the compiled function.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.mem.param_count()
    }
}

/// Cranelift compiler targeting the host architecture.
pub struct JitCompiler {
    isa: Arc<dyn TargetIsa>,
    fast_isa: Arc<dyn TargetIsa>,
    ctx: Context,
    fb_ctx: FunctionBuilderContext,
    has_native_floor: bool,
    last_inline_stats: InlineCompileStats,
}

impl std::fmt::Debug for JitCompiler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JitCompiler")
            .field("triple", &self.isa.triple().to_string())
            .finish()
    }
}

fn build_host_isa(triple: &Triple, opt_level: &str) -> Result<Arc<dyn TargetIsa>, String> {
    let mut isa_builder = isa::lookup(triple.clone())
        .map_err(|err| format!("unsupported JIT host target {triple}: {err}"))?;
    #[cfg(target_arch = "x86_64")]
    {
        for (enabled, flag) in [
            (std::is_x86_feature_detected!("sse4.1"), "has_sse41"),
            (std::is_x86_feature_detected!("sse4.2"), "has_sse42"),
            (std::is_x86_feature_detected!("popcnt"), "has_popcnt"),
            (std::is_x86_feature_detected!("avx"), "has_avx"),
            (std::is_x86_feature_detected!("avx2"), "has_avx2"),
            (std::is_x86_feature_detected!("fma"), "has_fma"),
            (std::is_x86_feature_detected!("bmi1"), "has_bmi1"),
            (std::is_x86_feature_detected!("bmi2"), "has_bmi2"),
            (std::is_x86_feature_detected!("lzcnt"), "has_lzcnt"),
            (std::is_x86_feature_detected!("bmi1"), "has_tzcnt"),
        ] {
            if enabled {
                let _ = isa_builder.enable(flag);
            }
        }
    }
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", opt_level)
        .map_err(|err| format!("failed to configure Cranelift opt_level={opt_level}: {err}"))?;
    // The IR verifier costs measurable time per compile; keep it for debug builds only.
    flag_builder
        .set(
            "enable_verifier",
            if cfg!(debug_assertions) {
                "true"
            } else {
                "false"
            },
        )
        .map_err(|err| format!("failed to configure Cranelift enable_verifier: {err}"))?;
    let flags = settings::Flags::new(flag_builder);
    isa_builder.finish(flags).map_err(|err| {
        format!("failed to initialize Cranelift ISA ({opt_level}) for {triple}: {err}")
    })
}

impl JitCompiler {
    /// Creates a Cranelift compiler configured for the host target triple.
    pub fn new() -> Result<Self, String> {
        type CachedHostIsas = Result<
            (
                std::sync::Arc<dyn TargetIsa>,
                std::sync::Arc<dyn TargetIsa>,
                bool,
            ),
            String,
        >;
        static HOST_ISAS: std::sync::OnceLock<CachedHostIsas> = std::sync::OnceLock::new();
        let cached = HOST_ISAS.get_or_init(|| {
            let triple = Triple::host();
            #[cfg(target_arch = "aarch64")]
            let has_native_floor = true;
            #[cfg(target_arch = "x86_64")]
            let has_native_floor = std::is_x86_feature_detected!("sse4.1");
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let has_native_floor = false;
            let isa = build_host_isa(&triple, "speed")?;
            let fast_isa = build_host_isa(&triple, "none")?;
            Ok((isa, fast_isa, has_native_floor))
        });
        let (isa, fast_isa, has_native_floor) = cached.as_ref().map_err(Clone::clone)?;
        Ok(Self {
            isa: std::sync::Arc::clone(isa),
            fast_isa: std::sync::Arc::clone(fast_isa),
            ctx: Context::new(),
            fb_ctx: FunctionBuilderContext::new(),
            has_native_floor: *has_native_floor,
            last_inline_stats: InlineCompileStats::default(),
        })
    }

    /// Returns the inlining statistics recorded by the most recent compilation.
    #[inline]
    pub fn last_inline_stats(&self) -> InlineCompileStats {
        self.last_inline_stats
    }

    /// Releases retained Cranelift IR and regalloc2 buffers while keeping target ISAs intact.
    pub fn shrink_buffers(&mut self) {
        self.ctx = Context::new();
        self.fb_ctx = FunctionBuilderContext::new();
    }

    /// Compiles `proto` into native machine code if every opcode is eligible.
    pub fn compile(&mut self, proto: &FunctionProto) -> Option<CompiledNativeFn> {
        if !is_eligible(proto) {
            return None;
        }
        let dummy_cell = std::sync::Arc::new(crate::vm::ValidityCell::new(std::sync::Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        )));
        let dummy_guard = crate::vm::ValidityCellGuard::capture(dummy_cell);
        self.compile_with_boxed(proto, &[], &[], &dummy_guard, None, true, true, true, None)
    }

    /// Compiles `proto` with additional local registers `extra_boxed` forced to use heap cells
    /// (for locals lazily captured by `OpCode::MakeClosure`).
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_boxed(
        &mut self,
        proto: &FunctionProto,
        extra_boxed: &[u16],
        protos: &[FunctionProto],
        scalar_repl_guard: &crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> Option<CompiledNativeFn> {
        self.compile_with_boxed_checked(
            proto,
            extra_boxed,
            protos,
            scalar_repl_guard,
            string_proto_guard,
            object_proto_clean,
            has_fuel_limit,
            optimize,
            arena,
        )
        .ok()
    }

    /// Compiles `proto` with `extra_boxed`, distinguishing capacity exhaustion from unsupported code.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_with_boxed_checked(
        &mut self,
        proto: &FunctionProto,
        extra_boxed: &[u16],
        protos: &[FunctionProto],
        scalar_repl_guard: &crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> CompileOutcome<CompiledNativeFn> {
        if !is_eligible(proto) {
            return CompileOutcome::Unsupported;
        }
        let caller_proto_id = protos
            .iter()
            .position(|p| std::ptr::eq(p, proto))
            .and_then(|i| u32::try_from(i).ok())
            .unwrap_or(u32::MAX);
        let lookup = |pid: u32| protos.get(pid as usize).map(ProtoView::from_live);
        let Some((code_bytes, boxed_regs, deopt_sites, embedded_proto_ids, validity_cells)) = self
            .compile_bytes_with_view(
                ProtoView::from_live(proto),
                caller_proto_id,
                None,
                extra_boxed,
                &lookup,
                scalar_repl_guard,
                string_proto_guard,
                object_proto_clean,
                has_fuel_limit,
                optimize,
            )
        else {
            return CompileOutcome::Unsupported;
        };
        let compiled = match CompiledNativeFn::from_bytes_with_deopt_checked(
            &code_bytes,
            proto.param_count as usize,
            boxed_regs,
            deopt_sites,
            arena,
        ) {
            CompileOutcome::Compiled(c) => c
                .with_embedded_proto_ids(embedded_proto_ids)
                .with_validity_cells(validity_cells.into_iter().map(|g| g.cell).collect())
                .with_inline_stats(self.last_inline_stats),
            CompileOutcome::Unsupported => return CompileOutcome::Unsupported,
            CompileOutcome::NoRoom => return CompileOutcome::NoRoom,
        };
        compiled.note_perf_map(
            proto.name.as_deref(),
            caller_proto_id,
            if optimize { "cl-speed" } else { "cl-fast" },
        );
        CompileOutcome::Compiled(compiled)
    }

    /// Compiles an on-stack-replacement (OSR) native entry point starting at loop header `entry_pc`.
    ///
    /// `initial_boxed` is retained for signature compatibility and ignored under heap contexts.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_osr(
        &mut self,
        proto: &FunctionProto,
        entry_pc: u32,
        initial_boxed: &[u16],
        protos: &[FunctionProto],
        scalar_repl_guard: &crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> Option<CompiledNativeFn> {
        self.compile_osr_checked(
            proto,
            entry_pc,
            initial_boxed,
            protos,
            scalar_repl_guard,
            string_proto_guard,
            object_proto_clean,
            has_fuel_limit,
            optimize,
            arena,
        )
        .ok()
    }

    /// Compiles an OSR native entry point, distinguishing capacity exhaustion from unsupported code.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_osr_checked(
        &mut self,
        proto: &FunctionProto,
        entry_pc: u32,
        initial_boxed: &[u16],
        protos: &[FunctionProto],
        scalar_repl_guard: &crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
        arena: Option<&mut crate::jit::CodeArena>,
    ) -> CompileOutcome<CompiledNativeFn> {
        let caller_proto_id = protos
            .iter()
            .position(|p| std::ptr::eq(p, proto))
            .and_then(|i| u32::try_from(i).ok())
            .unwrap_or(u32::MAX);
        let lookup = |pid: u32| protos.get(pid as usize).map(ProtoView::from_live);
        let Some((code_bytes, boxed_regs, deopt_sites, embedded_proto_ids, validity_cells)) = self
            .compile_bytes_with_view(
                ProtoView::from_live(proto),
                caller_proto_id,
                Some(entry_pc),
                initial_boxed,
                &lookup,
                scalar_repl_guard,
                string_proto_guard,
                object_proto_clean,
                has_fuel_limit,
                optimize,
            )
        else {
            return CompileOutcome::Unsupported;
        };
        let compiled = match CompiledNativeFn::from_bytes_with_deopt_checked(
            &code_bytes,
            proto.reg_count as usize,
            boxed_regs,
            deopt_sites,
            arena,
        ) {
            CompileOutcome::Compiled(c) => c
                .with_embedded_proto_ids(embedded_proto_ids)
                .with_validity_cells(validity_cells.into_iter().map(|g| g.cell).collect())
                .with_inline_stats(self.last_inline_stats),
            CompileOutcome::Unsupported => return CompileOutcome::Unsupported,
            CompileOutcome::NoRoom => return CompileOutcome::NoRoom,
        };
        compiled.note_perf_map(
            proto.name.as_deref(),
            caller_proto_id,
            if optimize { "osr-speed" } else { "osr-fast" },
        );
        CompileOutcome::Compiled(compiled)
    }

    /// Compiles `main` to raw machine-code bytes, boxed-register metadata, and deopt table
    /// without touching any `CodeArena`.
    ///
    /// Safe to run on a background worker thread using cloned snapshots whose `live_proto_ics_base`
    /// fields carry the target VM's slice pointers (never dereferenced by the worker).
    #[allow(clippy::too_many_arguments)]
    pub fn compile_bytes_with_view<'a>(
        &mut self,
        main: ProtoView<'a>,
        caller_proto_id: u32,
        entry_pc: Option<u32>,
        extra_boxed: &[u16],
        lookup_callee: &'a (dyn Fn(u32) -> Option<ProtoView<'a>> + 'a),
        scalar_repl_guard: &'a crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&'a crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
    ) -> Option<CompiledBytes> {
        if !is_eligible(main.proto) {
            return None;
        }
        let osr_entry = match entry_pc {
            Some(pc) => {
                let pc_usize = pc as usize;
                if pc_usize >= main.proto.code.len() {
                    return None;
                }
                Some(pc_usize)
            }
            None => None,
        };
        let boxed_regs = collect_boxed_regs(main.proto, extra_boxed);
        let (code_bytes, deopt_sites, embedded_proto_ids, validity_cells) = self
            .emit_machine_code(
                main,
                caller_proto_id,
                osr_entry,
                &boxed_regs,
                lookup_callee,
                scalar_repl_guard,
                string_proto_guard,
                object_proto_clean,
                has_fuel_limit,
                optimize,
            )?;
        Some((
            code_bytes,
            boxed_regs,
            deopt_sites,
            embedded_proto_ids,
            validity_cells,
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn emit_machine_code<'a>(
        &mut self,
        main: ProtoView<'a>,
        caller_proto_id: u32,
        osr_entry: Option<usize>,
        boxed_regs: &[u16],
        lookup_callee: &'a (dyn Fn(u32) -> Option<ProtoView<'a>> + 'a),
        scalar_repl_guard: &'a crate::vm::ValidityCellGuard,
        string_proto_guard: Option<&'a crate::vm::ValidityCellGuard>,
        object_proto_clean: bool,
        has_fuel_limit: bool,
        optimize: bool,
    ) -> Option<(
        Vec<u8>,
        Vec<DeoptSite>,
        Vec<u32>,
        Vec<crate::vm::ValidityCellGuard>,
    )> {
        self.ctx.clear();
        self.last_inline_stats = InlineCompileStats::default();
        let isa = if optimize
            && crate::vm::Vm::proto_benefits_from_tier2(main.proto)
            && !is_fallback_heavy(main.proto)
        {
            self.isa.as_ref()
        } else {
            self.fast_isa.as_ref()
        };
        let ptr_ty = isa.pointer_type();
        let call_conv = isa.frontend_config().default_call_conv;
        let mut signature = Signature::new(call_conv);
        signature.params.push(AbiParam::new(ptr_ty)); // ctx: *mut JitContext
        signature.returns.push(AbiParam::new(types::I32));
        self.ctx.func.signature = signature;

        let collect_uninit_call_ic = osr_entry.is_none() && optimize;
        let ir_out = {
            let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut self.fb_ctx);
            let out = build_ir(
                &mut builder,
                main,
                caller_proto_id,
                osr_entry,
                boxed_regs,
                lookup_callee,
                ptr_ty,
                call_conv,
                self.has_native_floor,
                scalar_repl_guard,
                string_proto_guard,
                object_proto_clean,
                has_fuel_limit,
                optimize,
                collect_uninit_call_ic,
            );
            if out.is_some() {
                builder.seal_all_blocks();
                builder.finalize(isa.frontend_config());
            }
            out
        };
        let Some((deopt_sites, embedded_proto_ids, validity_cells, inline_stats)) = ir_out else {
            self.fb_ctx = FunctionBuilderContext::new();
            return None;
        };
        self.last_inline_stats = inline_stats;

        let ir_insts = self.ctx.func.dfg.num_insts();
        let mut trap_sink = cranelift_codegen::control::ControlPlane::default();
        let code_bytes = self
            .ctx
            .compile(isa, &mut trap_sink)
            .ok()
            .map(|compiled| compiled.code_buffer().to_vec());
        if ir_insts > CRANELIFT_SHRINK_IR_INST_THRESHOLD {
            self.shrink_buffers();
        }
        let code_bytes = code_bytes?;
        Some((code_bytes, deopt_sites, embedded_proto_ids, validity_cells))
    }
}

/// Cranelift IR instruction count above which [`JitCompiler::shrink_buffers`] is called right
/// after compilation so regalloc2/mach-buffer scratch allocations from large functions are not
/// retained across subsequent compiles on either worker or main threads.
pub(crate) const CRANELIFT_SHRINK_IR_INST_THRESHOLD: usize = 512;

/// Returns `true` when `proto` can be compiled profitably by the Cranelift backend.
pub fn is_eligible(proto: &FunctionProto) -> bool {
    if proto.is_async || proto.is_generator || proto.code.is_empty() {
        return false;
    }
    let reg_count = proto.reg_count as usize;
    let code_len = proto.code.len();
    if reg_count == 0
        || usize::from(proto.param_count) + usize::from(proto.has_rest) > reg_count
        || reg_count > 256
        || code_len > 2048
    {
        return false;
    }
    let mut has_loop_back = false;
    let mut single_op_count = 0usize;
    let mut call_ops = 0usize;
    for op in proto.code.iter() {
        if !is_op_supported(*op, proto, reg_count, code_len) {
            return false;
        }
        if matches!(*op, OpCode::LoopBack { .. }) {
            has_loop_back = true;
        }
        if is_single_op_fallback(*op) {
            single_op_count += 1;
        } else if matches!(
            *op,
            OpCode::Call { .. }
                | OpCode::CallMethod { .. }
                | OpCode::New { .. }
                | OpCode::CallSpread { .. }
                | OpCode::DirectCallSpread { .. }
                | OpCode::CallMethodSpread { .. }
                | OpCode::NewSpread { .. }
        ) {
            call_ops += 1;
        }
    }
    let trampoline_ops = call_ops + single_op_count;
    if reg_count > 64 || code_len > 512 {
        has_loop_back && trampoline_ops * 10 < code_len
    } else {
        has_loop_back || trampoline_ops * 2 < code_len
    }
}

fn is_fallback_heavy(proto: &FunctionProto) -> bool {
    let code_len = proto.code.len();
    if code_len == 0 {
        return false;
    }
    let fallback_ops = proto
        .code
        .iter()
        .filter(|op| is_single_op_fallback(**op))
        .count();
    fallback_ops * 4 >= code_len
}

fn is_single_op_fallback(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::DirectCall { .. }
            | OpCode::GetTemplateObject { .. }
            | OpCode::GetArgIndex { .. }
            | OpCode::CallApplyArgs { .. }
            | OpCode::AttachMethod { .. }
            | OpCode::AttachMethodKey { .. }
            | OpCode::AttachAccessor { .. }
            | OpCode::AttachAccessorKey { .. }
            | OpCode::InheritClass { .. }
            | OpCode::GetSuperBase { .. }
            | OpCode::GetSuperProp { .. }
            | OpCode::SetSuperProp { .. }
            | OpCode::SuperCall { .. }
            | OpCode::SuperCallSpread { .. }
            | OpCode::BindSuperThis { .. }
            | OpCode::EndFinally { .. }
    )
}

fn is_op_supported(op: OpCode, proto: &FunctionProto, reg_count: usize, code_len: usize) -> bool {
    let valid_reg = |r: u16| (r as usize) < reg_count;
    let valid_target = |t: u32| (t as usize) < code_len;

    match op {
        OpCode::Nop => true,
        OpCode::LoadConst { dst, idx } => {
            valid_reg(dst)
                && matches!(
                    proto.constants.get(idx as usize),
                    Some(
                        Constant::Number(_)
                            | Constant::String(_)
                            | Constant::Utf16String(_)
                            | Constant::BigInt(_)
                    )
                )
        }
        OpCode::LoadSmi { dst, .. }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadThis { dst }
        | OpCode::NewObject { dst }
        | OpCode::IncLocal { dst }
        | OpCode::DecLocal { dst }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::Return { src: dst } => valid_reg(dst),
        OpCode::NewArray { dst, start, count } => {
            valid_reg(dst) && (usize::from(start) + usize::from(count) <= reg_count)
        }
        OpCode::SetGlobal { src, .. }
        | OpCode::StoreCtx { src, .. }
        | OpCode::StoreCtxChecked { src, .. } => valid_reg(src),
        OpCode::Move { dst, src }
        | OpCode::ToNumeric { dst, src }
        | OpCode::Neg { dst, src }
        | OpCode::Pos { dst, src }
        | OpCode::Not { dst, src }
        | OpCode::BitNot { dst, src }
        | OpCode::Typeof { dst, src }
        | OpCode::ToString { dst, src } => valid_reg(dst) && valid_reg(src),
        OpCode::ConcatN { dst, base, count } => {
            valid_reg(dst) && (usize::from(base) + usize::from(count) <= reg_count)
        }
        OpCode::GetPropIc { dst, obj, .. } => valid_reg(dst) && valid_reg(obj),
        OpCode::SetPropIc { obj, val, .. } | OpCode::DefineOwnPropIc { obj, val, .. } => {
            valid_reg(obj) && valid_reg(val)
        }
        OpCode::GetIndex { dst, obj, key } => valid_reg(dst) && valid_reg(obj) && valid_reg(key),
        OpCode::SetIndex { obj, key, val } | OpCode::DefineOwnIndex { obj, key, val } => {
            valid_reg(obj) && valid_reg(key) && valid_reg(val)
        }
        OpCode::Call {
            dst,
            callee,
            base,
            argc,
            ..
        }
        | OpCode::DirectCall {
            dst,
            callee,
            base,
            argc,
            ..
        } => {
            valid_reg(dst)
                && valid_reg(callee)
                && (usize::from(base) + usize::from(argc) <= reg_count)
        }
        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
            ..
        } => {
            valid_reg(dst)
                && valid_reg(this_reg)
                && valid_reg(callee)
                && (usize::from(base) + usize::from(argc) <= reg_count)
        }
        OpCode::Add { dst, a, b }
        | OpCode::AddInt { dst, a, b }
        | OpCode::Sub { dst, a, b }
        | OpCode::Mul { dst, a, b }
        | OpCode::Div { dst, a, b }
        | OpCode::Mod { dst, a, b }
        | OpCode::BitAnd { dst, a, b }
        | OpCode::BitOr { dst, a, b }
        | OpCode::BitXor { dst, a, b }
        | OpCode::Shl { dst, a, b }
        | OpCode::Shr { dst, a, b }
        | OpCode::UShr { dst, a, b }
        | OpCode::Lt { dst, a, b }
        | OpCode::LessInt { dst, a, b }
        | OpCode::LtEq { dst, a, b }
        | OpCode::Gt { dst, a, b }
        | OpCode::GtEq { dst, a, b }
        | OpCode::StrictEq { dst, a, b }
        | OpCode::EqEq { dst, a, b }
        | OpCode::StrictNe { dst, a, b }
        | OpCode::BangEq { dst, a, b } => valid_reg(dst) && valid_reg(a) && valid_reg(b),
        OpCode::Jump { target } | OpCode::LoopBack { target } => valid_target(target),
        OpCode::JumpIfFalse { cond, target } | OpCode::JumpIfTrue { cond, target } => {
            valid_reg(cond) && valid_target(target)
        }
        OpCode::JumpIfNullish { val, target } | OpCode::JumpIfUndef { val, target } => {
            valid_reg(val) && valid_target(target)
        }
        // Single-opcode fallback trampolines (non-branching, non-try/catch, non-generator).
        OpCode::In { dst, a, b }
        | OpCode::Instanceof { dst, a, b }
        | OpCode::Pow { dst, a, b }
        | OpCode::DeleteProp {
            dst,
            obj: a,
            key: b,
        }
        | OpCode::ObjectRest {
            dst,
            src: a,
            exclude_arr: b,
        }
        | OpCode::CallSpread {
            dst,
            callee: a,
            args_arr: b,
        }
        | OpCode::DirectCallSpread {
            dst,
            callee: a,
            args_arr: b,
        }
        | OpCode::NewSpread {
            dst,
            callee: a,
            args_arr: b,
        }
        | OpCode::IteratorNext {
            dst,
            iter: a,
            val: b,
        } => valid_reg(dst) && valid_reg(a) && valid_reg(b),
        OpCode::CallMethodSpread {
            dst,
            this_reg,
            callee,
            args_arr,
        } => valid_reg(dst) && valid_reg(this_reg) && valid_reg(callee) && valid_reg(args_arr),
        OpCode::New {
            dst,
            callee,
            base,
            argc,
        } => {
            valid_reg(dst)
                && valid_reg(callee)
                && (usize::from(base) + usize::from(argc) <= reg_count)
        }
        OpCode::ArraySlice { dst, arr: obj, .. } | OpCode::GetIterator { dst, src: obj, .. } => {
            valid_reg(dst) && valid_reg(obj)
        }
        OpCode::ObjectKeys { dst, obj, snap } => {
            valid_reg(dst)
                && valid_reg(obj)
                && (snap == u16::MAX || snap.checked_add(1).is_some_and(valid_reg))
        }
        OpCode::ForInHasKey {
            dst,
            obj,
            snap,
            key,
        } => {
            valid_reg(dst)
                && valid_reg(obj)
                && valid_reg(key)
                && (snap == u16::MAX || snap.checked_add(1).is_some_and(valid_reg))
        }
        OpCode::MakeClosure { dst, .. }
        | OpCode::NewRegExp { dst, .. }
        | OpCode::LoadNewTarget { dst }
        | OpCode::GetTemplateObject { dst, .. }
        | OpCode::GetArgCount { dst }
        | OpCode::Throw { src: dst } => valid_reg(dst),
        OpCode::GetArgIndex { dst, idx } => valid_reg(dst) && valid_reg(idx),
        OpCode::CallApplyArgs {
            dst,
            callee,
            this_arg,
            ..
        } => valid_reg(dst) && valid_reg(callee) && valid_reg(this_arg),
        OpCode::PushContext { .. } | OpCode::PopContext | OpCode::CopyContext => true,
        OpCode::ThrowTypeError { .. } => true,
        OpCode::PrepareIndexKey { obj, key } => valid_reg(obj) && valid_reg(key),
        OpCode::ArrayPush { arr, val }
        | OpCode::ArraySpread { arr, src: val }
        | OpCode::ObjectSpread { dst: arr, src: val }
        | OpCode::InheritClass {
            sub_ctor: arr,
            super_ctor: val,
        }
        | OpCode::SetPrivate { obj: arr, val, .. }
        | OpCode::InitPrivate { obj: arr, val, .. } => valid_reg(arr) && valid_reg(val),
        OpCode::GetPrivate { dst, obj, .. } | OpCode::HasPrivate { dst, obj, .. } => {
            valid_reg(dst) && valid_reg(obj)
        }
        OpCode::SuperCall {
            dst,
            this_reg,
            callee,
            base,
            argc,
        } => {
            valid_reg(dst)
                && valid_reg(this_reg)
                && valid_reg(callee)
                && (argc == 0 || (base as usize) + (argc as usize) <= reg_count)
        }
        OpCode::SuperCallSpread {
            dst,
            this_reg,
            callee,
            args_arr,
        } => valid_reg(dst) && valid_reg(this_reg) && valid_reg(callee) && valid_reg(args_arr),
        OpCode::BindSuperThis { src } => valid_reg(src),
        OpCode::GetSuperBase { dst, home } => valid_reg(dst) && valid_reg(home),
        OpCode::GetSuperProp {
            dst,
            base,
            key,
            receiver,
        } => valid_reg(dst) && valid_reg(base) && valid_reg(key) && valid_reg(receiver),
        OpCode::GetSuperPropIc {
            dst,
            home,
            receiver,
            ..
        } => valid_reg(dst) && valid_reg(home) && valid_reg(receiver),
        OpCode::SetSuperProp {
            dst,
            base,
            key,
            val,
            receiver,
        } => {
            valid_reg(dst)
                && valid_reg(base)
                && valid_reg(key)
                && valid_reg(val)
                && valid_reg(receiver)
        }
        OpCode::AttachMethod { ctor, func, .. } | OpCode::AttachAccessor { ctor, func, .. } => {
            valid_reg(ctor) && valid_reg(func)
        }
        OpCode::AttachMethodKey {
            ctor, key, func, ..
        }
        | OpCode::AttachAccessorKey {
            ctor, key, func, ..
        } => valid_reg(ctor) && valid_reg(key) && valid_reg(func),
        OpCode::PushTry {
            catch_target,
            catch_reg,
            finally_target,
        } => {
            valid_reg(catch_reg)
                && (catch_target == u32::MAX || valid_target(catch_target))
                && (finally_target == u32::MAX || valid_target(finally_target))
        }
        OpCode::PopTry => true,
        OpCode::EndFinally { finally_target } => {
            finally_target == u32::MAX || valid_target(finally_target)
        }
        _ => false,
    }
}

pub(crate) fn collect_boxed_regs(_proto: &FunctionProto, _initial_boxed: &[u16]) -> Vec<u16> {
    Vec::new()
}

fn max_call_argc(code: &[OpCode]) -> usize {
    let mut max_argc = 0usize;
    for op in code {
        match *op {
            OpCode::Call { argc, .. } | OpCode::CallMethod { argc, .. } => {
                max_argc = max_argc.max(usize::from(argc));
            }
            OpCode::NewArray { count, .. } => {
                max_argc = max_argc.max(usize::from(count));
            }
            OpCode::New { argc, .. } => {
                max_argc = max_argc.max(usize::from(argc));
            }
            _ => {}
        }
    }
    max_argc
}

struct HelperSigs {
    float_mod: SigRef,
    math_floor: SigRef,
    math_sin: SigRef,
    math_cos: SigRef,
    get_global: SigRef,
    set_global: SigRef,
    get_prop: SigRef,
    get_super_prop: SigRef,
    set_prop: SigRef,
    get_index: SigRef,
    set_index: SigRef,
    call: SigRef,
    call_host_method: SigRef,
    call_fast_host: SigRef,
    call_fast_getter: SigRef,
    load_ctx: SigRef,
    store_ctx: SigRef,
    load_const_str: SigRef,
    typeof_val: SigRef,
    new_object: SigRef,
    new_object_with_shape_inline: SigRef,
    new_object_with_shape_vals: SigRef,
    new_array: SigRef,
    add_slow: SigRef,
    bigint_binop: SigRef,
    exec_single_op: SigRef,
    str_eq: SigRef,
    is_truthy: SigRef,
    to_int32: SigRef,
    resume_child_in_place: SigRef,
    release_frame_extras: SigRef,
    direct_fn: SigRef,
    array_push_one: SigRef,
    array_pop: SigRef,
    object_assign_one: SigRef,
    string_char_at: SigRef,
    string_char_code_at: SigRef,
    string_slice: SigRef,
    regexp_test: SigRef,
    array_slice: SigRef,
    regexp_exec: SigRef,
    string_replace: SigRef,
    barrier_cell: SigRef,
    set_prop_transition: SigRef,
    get_private: SigRef,
    set_private: SigRef,
    instanceof: SigRef,
    context_op: SigRef,
    make_closure: SigRef,
    load_new_target: SigRef,
    has_private: SigRef,
    load_private_accessor: SigRef,
    runtime_op: SigRef,
    construct: SigRef,
    iterator_next: SigRef,
    window_enter: SigRef,
    window_exit: SigRef,
    push_try: SigRef,
    pop_try: SigRef,
    call_spread: SigRef,
    alloc_rest_array: SigRef,
    call_apply_args: SigRef,
    alloc_ctor_instance: SigRef,
    materialize_iter: SigRef,
    collection_iter_next: SigRef,
    concat_n: SigRef,
    host_collection_get_index: SigRef,
    host_collection_length: SigRef,
    host_collection_get_named: SigRef,
    i32_to_str: SigRef,
    is_string_ctor: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_prop_hit: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_global_hit: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_global_var_ptr: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_host_call: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_bound_call: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_instanceof: SigRef,
    #[cfg(feature = "ic-check")]
    ic_check_construct: SigRef,
}

impl HelperSigs {
    fn import_all(
        builder: &mut FunctionBuilder<'_>,
        ptr_ty: types::Type,
        call_conv: CallConv,
    ) -> Self {
        let mk = |params: &[types::Type], ret: types::Type| {
            let mut s = Signature::new(call_conv);
            for &ty in params {
                s.params.push(AbiParam::new(ty));
            }
            s.returns.push(AbiParam::new(ret));
            s
        };
        let mk_void = |params: &[types::Type]| {
            let mut s = Signature::new(call_conv);
            for &ty in params {
                s.params.push(AbiParam::new(ty));
            }
            s
        };
        Self {
            float_mod: builder.import_signature(mk(&[types::F64, types::F64], types::F64)),
            math_floor: builder.import_signature(mk(&[types::F64], types::F64)),
            math_sin: builder.import_signature(mk(&[types::F64], types::F64)),
            math_cos: builder.import_signature(mk(&[types::F64], types::F64)),
            get_global: builder.import_signature(mk(&[ptr_ty, types::I32, types::I32], types::I64)),
            set_global: builder.import_signature(mk(&[ptr_ty, types::I32, types::I64], types::I32)),
            get_prop: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32],
                types::I64,
            )),
            get_super_prop: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I64, types::I32],
                types::I64,
            )),
            set_prop: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I64, types::I32],
                types::I32,
            )),
            get_index: builder.import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            set_index: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, types::I64],
                types::I32,
            )),
            call: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I64,
                    types::I64,
                    ptr_ty,
                    types::I32,
                    types::I32,
                ],
                types::I64,
            )),
            call_host_method: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I64, ptr_ty, types::I32],
                types::I64,
            )),
            call_fast_host: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I64, ptr_ty, types::I32],
                types::I64,
            )),
            call_fast_getter: builder
                .import_signature(mk(&[ptr_ty, types::I32, types::I64], types::I64)),
            load_ctx: builder.import_signature(mk(&[ptr_ty, types::I32, types::I32], types::I64)),
            store_ctx: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I32, types::I64],
                types::I32,
            )),
            load_const_str: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            typeof_val: builder.import_signature(mk(&[ptr_ty, types::I64], types::I64)),
            new_object: builder.import_signature(mk(&[ptr_ty], types::I64)),
            new_object_with_shape_inline: builder
                .import_signature(mk(&[ptr_ty, types::I32, ptr_ty, types::I32], types::I64)),
            new_object_with_shape_vals: builder
                .import_signature(mk(&[ptr_ty, types::I32, ptr_ty, types::I32], types::I64)),
            new_array: builder.import_signature(mk(&[ptr_ty, ptr_ty, types::I32], types::I64)),
            add_slow: builder.import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            bigint_binop: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I64, types::I64],
                types::I64,
            )),
            exec_single_op: builder.import_signature(mk(&[ptr_ty, types::I32], types::I32)),
            str_eq: builder.import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I32)),
            is_truthy: builder.import_signature(mk(&[ptr_ty, types::I64], types::I32)),
            to_int32: builder.import_signature(mk(&[types::F64], types::I32)),
            resume_child_in_place: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I32,
                    types::I32,
                    ptr_ty,
                    types::I32,
                    types::I64,
                ],
                types::I64,
            )),
            release_frame_extras: builder.import_signature(mk_void(&[ptr_ty, ptr_ty])),
            direct_fn: builder.import_signature(mk(&[ptr_ty], types::I32)),
            array_push_one: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            array_pop: builder.import_signature(mk(&[ptr_ty, types::I64], types::I64)),
            object_assign_one: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            string_char_at: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I32], types::I64)),
            string_char_code_at: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            string_slice: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32],
                types::I64,
            )),
            array_slice: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I64, types::I64],
                types::I64,
            )),
            regexp_test: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            regexp_exec: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I64], types::I64)),
            string_replace: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, types::I64],
                types::I64,
            )),
            barrier_cell: builder.import_signature(mk_void(&[ptr_ty, types::I32])),
            set_prop_transition: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I64,
                    types::I64,
                    types::I32,
                    types::I32,
                    types::I32,
                    types::I32,
                    types::I64,
                ],
                types::I8,
            )),
            get_private: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32, types::I32],
                types::I64,
            )),
            set_private: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I64,
                    types::I32,
                    types::I64,
                    types::I32,
                    types::I32,
                ],
                types::I32,
            )),
            instanceof: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, types::I32],
                types::I64,
            )),
            has_private: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32, types::I32],
                types::I64,
            )),
            load_private_accessor: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32],
                types::I64,
            )),
            runtime_op: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I32,
                    types::I32,
                    types::I64,
                    types::I64,
                    types::I32,
                ],
                types::I64,
            )),
            construct: builder.import_signature(mk(
                &[ptr_ty, types::I64, ptr_ty, types::I32, types::I32],
                types::I64,
            )),
            iterator_next: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I64,
                    types::I64,
                    ptr_ty,
                    types::I32,
                    types::I32,
                ],
                types::I32,
            )),
            window_enter: builder.import_signature(mk(&[ptr_ty, ptr_ty, types::I32], types::I32)),
            window_exit: builder.import_signature(mk(&[ptr_ty, types::I32], types::I32)),
            push_try: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I32,
                types::I32,
                types::I32,
            ])),
            pop_try: builder.import_signature(mk_void(&[ptr_ty])),
            call_spread: builder.import_signature(mk(
                &[
                    ptr_ty,
                    types::I32,
                    types::I64,
                    types::I64,
                    types::I64,
                    types::I32,
                ],
                types::I64,
            )),
            alloc_rest_array: builder
                .import_signature(mk(&[ptr_ty, ptr_ty, types::I32], types::I64)),
            call_apply_args: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I64, types::I32],
                types::I64,
            )),
            alloc_ctor_instance: builder.import_signature(mk(&[ptr_ty, types::I64], types::I64)),
            materialize_iter: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I64, types::I32],
                types::I64,
            )),
            collection_iter_next: builder.import_signature(mk(
                &[ptr_ty, types::I32, types::I64, ptr_ty, ptr_ty, types::I32],
                types::I32,
            )),
            concat_n: builder
                .import_signature(mk(&[ptr_ty, ptr_ty, types::I32, types::I32], types::I64)),
            host_collection_get_index: builder
                .import_signature(mk(&[ptr_ty, types::I64, types::I32], types::I64)),
            host_collection_length: builder.import_signature(mk(&[ptr_ty, types::I64], types::I64)),
            host_collection_get_named: builder.import_signature(mk(
                &[ptr_ty, types::I64, types::I32, types::I32],
                types::I64,
            )),
            i32_to_str: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            is_string_ctor: builder.import_signature(mk(&[ptr_ty, types::I64], types::I32)),
            context_op: builder.import_signature(mk(&[ptr_ty, types::I32, types::I32], types::I32)),
            make_closure: builder.import_signature(mk(&[ptr_ty, types::I32], types::I64)),
            load_new_target: builder.import_signature(mk(&[ptr_ty], types::I64)),
            #[cfg(feature = "ic-check")]
            ic_check_prop_hit: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
                types::I64,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_global_hit: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I32,
                types::I32,
                types::I64,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_global_var_ptr: builder.import_signature(mk_void(&[
                ptr_ty,
                ptr_ty,
                types::I32,
                types::I32,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_host_call: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_bound_call: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I64,
                types::I64,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_instanceof: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I64,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
                types::I32,
            ])),
            #[cfg(feature = "ic-check")]
            ic_check_construct: builder.import_signature(mk_void(&[
                ptr_ty,
                types::I64,
                types::I32,
                types::I64,
                types::I32,
                types::I32,
                types::I32,
            ])),
        }
    }
}

type HoistedTaSlot = (u16, u32, Variable, Variable, Option<u16>);

#[derive(Clone, Copy)]
struct LocalTaEntry {
    reg: u16,
    ta_tag: u32,
    ptr_var: Variable,
    len_var: Variable,
    writable: bool,
    checked_min_len: u32,
}

type ColdExitCache =
    std::cell::RefCell<std::collections::HashMap<(u32, Vec<(u16, DeoptRegVal)>), Block>>;

#[derive(Clone, Copy)]
pub(super) struct FastIterSlot {
    pub(super) iter_reg: u16,
    pub(super) kind_var: Variable,
    pub(super) arr_var: Variable,
    pub(super) idx_var: Variable,
}

const MAX_FAST_ITER_SLOTS: usize = 4;

/// Returns registers written solely by non-async `GetIterator` and read only by
/// `IteratorNext`, `GetPropIc("return")`, or `CallMethod(this = iter)`.
fn collect_fast_iter_regs(proto: &FunctionProto) -> Vec<u16> {
    let mut candidates: Vec<u16> = Vec::new();
    for op in proto.code.iter() {
        if let OpCode::GetIterator {
            dst,
            is_async: false,
            ..
        } = *op
            && !candidates.contains(&dst)
        {
            if candidates.len() >= MAX_FAST_ITER_SLOTS {
                break;
            }
            candidates.push(dst);
        }
    }
    if candidates.is_empty() {
        return candidates;
    }
    let all_mask = RegSet::fill_all(proto.reg_count as usize);
    let mut uses = RegSet::new(proto.reg_count as usize);
    let mut defs = RegSet::new(proto.reg_count as usize);
    let mut disallowed: Vec<u16> = Vec::new();
    for (pc, op) in proto.code.iter().enumerate() {
        uses.clear();
        defs.clear();
        op_use_def(*op, &all_mask, &mut uses, &mut defs);
        match *op {
            OpCode::GetIterator {
                dst,
                src,
                is_async: false,
            } => {
                if candidates.contains(&src) && !disallowed.contains(&src) {
                    disallowed.push(src);
                }
                for r in defs.iter_ones() {
                    let r = r as u16;
                    if r != dst && candidates.contains(&r) && !disallowed.contains(&r) {
                        disallowed.push(r);
                    }
                }
            }
            OpCode::IteratorNext { dst, iter, val } => {
                if candidates.contains(&dst) && !disallowed.contains(&dst) {
                    disallowed.push(dst);
                }
                if candidates.contains(&val) && !disallowed.contains(&val) {
                    disallowed.push(val);
                }
                if candidates.contains(&iter)
                    && !disallowed.contains(&iter)
                    && crate::vm::Vm::match_for_of_at_loop_start(&proto.code, &proto.constants, pc)
                        .is_none()
                {
                    disallowed.push(iter);
                }
            }
            OpCode::GetPropIc {
                dst, obj, name_idx, ..
            } => {
                if candidates.contains(&dst) && !disallowed.contains(&dst) {
                    disallowed.push(dst);
                }
                let is_return = matches!(
                    proto.constants.get(name_idx as usize),
                    Some(Constant::String(s)) if s.as_ref() == "return"
                );
                if !is_return && candidates.contains(&obj) && !disallowed.contains(&obj) {
                    disallowed.push(obj);
                }
            }
            OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc,
                ..
            } => {
                if candidates.contains(&dst) && !disallowed.contains(&dst) {
                    disallowed.push(dst);
                }
                if candidates.contains(&callee) && !disallowed.contains(&callee) {
                    disallowed.push(callee);
                }
                for i in 0..argc {
                    let r = base.saturating_add(i);
                    if candidates.contains(&r) && !disallowed.contains(&r) {
                        disallowed.push(r);
                    }
                }
                let _ = this_reg;
            }
            OpCode::PushTry { catch_reg, .. } => {
                if candidates.contains(&catch_reg) && !disallowed.contains(&catch_reg) {
                    disallowed.push(catch_reg);
                }
            }
            OpCode::EndFinally { .. } => {}
            _ => {
                for r in uses.iter_ones() {
                    let r = r as u16;
                    if candidates.contains(&r) && !disallowed.contains(&r) {
                        disallowed.push(r);
                    }
                }
                for r in defs.iter_ones() {
                    let r = r as u16;
                    if candidates.contains(&r) && !disallowed.contains(&r) {
                        disallowed.push(r);
                    }
                }
            }
        }
    }
    candidates.retain(|r| !disallowed.contains(r));
    candidates
}

struct IrState<'a> {
    proto: &'a FunctionProto,
    caller_proto_id: u32,
    deopt_sites: std::cell::RefCell<Vec<DeoptSite>>,
    embedded_proto_ids: std::cell::RefCell<Vec<u32>>,
    used_validity_cells: std::cell::RefCell<Vec<crate::vm::ValidityCellGuard>>,
    live_proto_ics_base: usize,
    live_proto_ics_len: usize,
    lookup_callee: &'a dyn Fn(u32) -> Option<ProtoView<'a>>,
    object_proto_clean: bool,
    ptr_ty: types::Type,
    ctx_ptr: Value,
    helpers_ptr: Value,
    arena_base: Value,
    arena_mask: Value,
    val_vars: Vec<Option<Variable>>,
    i32_vars: Vec<Option<Variable>>,
    u32_vars: Vec<Option<Variable>>,
    f64_vars: Vec<Option<Variable>>,
    active_i32_mask: Cell<u64>,
    active_u32_mask: Cell<u64>,
    active_f64_mask: Cell<u64>,
    local_f64: [Cell<Option<Value>>; 64],
    local_f64_dirty: Cell<u64>,
    local_const_smi: [Cell<Option<i32>>; 64],
    active_mod_i32_mask: Cell<u64>,
    active_mod_u32_mask: Cell<u64>,
    active_mod_f64_mask: Cell<u64>,
    active_no_overflow_inc_mask: Cell<u64>,
    active_loop_range: Cell<Option<(usize, usize)>>,
    active_loop_idx: Cell<Option<usize>>,
    proto_ta_fb: u16,
    in_loop_pcs: Vec<bool>,
    hoisted_ta_vars: Vec<Vec<HoistedTaSlot>>,
    fast_iters: Vec<FastIterSlot>,
    local_ta_cache: std::cell::RefCell<Vec<LocalTaEntry>>,
    shape_facts: std::cell::RefCell<std::collections::HashMap<Value, KnownObjFact>>,
    block_pred_counts: Vec<u32>,
    pred_edge_facts: std::cell::RefCell<
        std::collections::HashMap<Block, Option<std::collections::HashMap<Value, KnownObjFact>>>,
    >,
    block_starts: Vec<bool>,
    preheader_by_header: Vec<Option<Block>>,
    wrapping_i32_ops: Vec<Option<WrappingFusion>>,
    virtual_allocs: VirtualAllocPlan,
    object_literal_inits: ObjectLiteralInitPlan,
    virtual_slot_vars: Vec<Variable>,
    scalar_repl_guard: &'a crate::vm::ValidityCellGuard,
    string_proto_guard: Option<&'a crate::vm::ValidityCellGuard>,
    current_deopt_rewind_pc: Cell<Option<u32>>,
    boxed_mask: Vec<bool>,
    live_at: Vec<RegSet>,
    sigs: HelperSigs,
    has_native_floor: bool,
    has_fuel_limit: bool,
    optimize: bool,
    collect_uninit_call_ic: bool,
    is_large_fn: bool,
    compact_loop_free: bool,
    inline_budget: Cell<u32>,
    tiny_inline_count: Cell<u32>,
    inline_stats: Cell<InlineCompileStats>,
    args_slot: Option<StackSlot>,
    lit_vals_slot: Option<StackSlot>,
    fuel_var: Variable,
    stop_word_ptr: Value,
    tmp_f64_a: Variable,
    tmp_f64_b: Variable,
    tmp_bool: Variable,
    tmp_i64: Variable,
    fuel_exhausted_block: Block,
    bailout_block: Block,
    error_block: Block,
    single_op_exit_block: Block,
    deopt_stubs: ColdExitCache,
    error_flush_stubs: ColdExitCache,
}

#[derive(Clone, Copy)]
struct KnownObjFact {
    shape: crate::shape::ShapeId,
    cell_idx: Value,
    hdr_ptr: Value,
    /// True only if `DICT_MODE | IS_PROTOTYPE | FROZEN` were all verified zero.
    not_proto_frozen: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum DeoptRegVal {
    I32(Value),
    U32(Value),
    F64(Value),
    LocalF64(Value),
    Boxed(Value),
}

impl<'a> IrState<'a> {
    fn record_inline_stat(&self, f: impl FnOnce(&mut InlineCompileStats)) {
        let mut s = self.inline_stats.get();
        f(&mut s);
        self.inline_stats.set(s);
    }

    fn try_spend_inline_budget(&self, ops: usize) -> bool {
        if ops <= TINY_INLINE_MAX_OPS {
            if self.optimize {
                return true;
            }
            let used = self.tiny_inline_count.get();
            if used < MAX_TINY_INLINES_NO_OPT {
                self.tiny_inline_count.set(used + 1);
                return true;
            }
        }
        let cost = ops as u32;
        let rem = self.inline_budget.get();
        if cost <= rem {
            self.inline_budget.set(rem - cost);
            true
        } else {
            false
        }
    }

    fn record_deopt_site(&self, frames: Vec<DeoptFrame>) -> u32 {
        let mut sites = self.deopt_sites.borrow_mut();
        let id = sites.len() as u32;
        sites.push(DeoptSite { frames });
        id
    }

    fn record_validity_cell(&self, guard: &crate::vm::ValidityCellGuard) {
        let mut cells = self.used_validity_cells.borrow_mut();
        if !cells
            .iter()
            .any(|g| std::sync::Arc::ptr_eq(&g.cell, &guard.cell) && g.version == guard.version)
        {
            cells.push(guard.clone());
        }
    }

    fn load_helper_fn(&self, builder: &mut FunctionBuilder<'_>, offset: usize) -> Value {
        builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.helpers_ptr,
            offset as i32,
        )
    }

    fn live_mask(&self, pc: u32) -> &RegSet {
        self.live_at.get(pc as usize).unwrap_or(&EMPTY_REG_SET)
    }

    fn flush_fuel(&self, builder: &mut FunctionBuilder<'_>) {
        if !self.has_fuel_limit {
            return;
        }
        let fuel = builder.use_var(self.fuel_var);
        builder.ins().store(
            MemFlagsData::trusted(),
            fuel,
            self.ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
    }

    fn reload_fuel(&self, builder: &mut FunctionBuilder<'_>) {
        if !self.has_fuel_limit {
            return;
        }
        let fuel = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
        builder.def_var(self.fuel_var, fuel);
    }

    fn reload_fast_meta(&self, builder: &mut FunctionBuilder<'_>) {
        if let Some(lidx) = self.active_loop_idx.get()
            && let Some(vars) = self.hoisted_ta_vars.get(lidx)
        {
            let zero_ptr = builder.ins().iconst(self.ptr_ty, 0);
            for &(_, _, ptr_var, _, _) in vars {
                builder.def_var(ptr_var, zero_ptr);
            }
        }
        // Drop the block-local views. The next access guards and loads again, while a
        // zeroed pointer would deopt every constant-index access after a call.
        // Keep `local_const_smi`: helper calls cannot mutate local registers in this frame,
        // and block boundaries still clear both via `clear_local_ta_cache`.
        self.local_ta_cache.borrow_mut().clear();
        self.clear_shape_facts();
    }

    fn clear_shape_facts(&self) {
        self.shape_facts.borrow_mut().clear();
    }

    fn record_shape_fact(&self, obj_v: Value, fact: KnownObjFact) {
        self.shape_facts.borrow_mut().insert(obj_v, fact);
    }

    fn get_shape_fact(&self, obj_v: Value) -> Option<KnownObjFact> {
        self.shape_facts.borrow().get(&obj_v).copied()
    }

    /// Removes all facts with `shape` for every value (two SSA values may alias one object).
    fn invalidate_shape(&self, shape: crate::shape::ShapeId) {
        self.shape_facts
            .borrow_mut()
            .retain(|_, f| f.shape != shape);
    }

    /// Records the current block's end facts along an outgoing edge to `target_blk`.
    /// If more than one edge targets `target_blk`, the entry is poisoned to `None`.
    fn record_edge_facts(&self, target_blk: Block) {
        let mut edges = self.pred_edge_facts.borrow_mut();
        match edges.get_mut(&target_blk) {
            Some(slot) => {
                *slot = None;
            }
            None => {
                let snap = self.shape_facts.borrow().clone();
                edges.insert(target_blk, Some(snap));
            }
        }
    }

    /// Initializes `shape_facts` on entry to bytecode block `pc` (`blk`).
    /// Single-predecessor blocks inherit their sole predecessor's end facts;
    /// multi-predecessor / entry / exception blocks clear everything.
    fn enter_block_facts(&self, pc: usize, blk: Block) {
        let saved = self.pred_edge_facts.borrow_mut().remove(&blk);
        if self.block_pred_counts.get(pc).copied().unwrap_or(2) == 1
            && let Some(Some(facts)) = saved
        {
            *self.shape_facts.borrow_mut() = facts;
        } else {
            self.clear_shape_facts();
        }
    }

    fn clear_local_ta_cache(&self) {
        self.local_ta_cache.borrow_mut().clear();
        self.clear_all_local_const_smis();
    }

    fn invalidate_local_ta_reg(&self, reg: u16) {
        let mut cache = self.local_ta_cache.borrow_mut();
        if !cache.is_empty() {
            cache.retain(|e| e.reg != reg);
        }
    }

    fn find_local_ta(&self, reg: u16, need_writable: bool) -> Option<LocalTaEntry> {
        self.local_ta_cache
            .borrow()
            .iter()
            .copied()
            .find(|e| e.reg == reg && (!need_writable || e.writable))
    }

    fn set_local_ta_checked_min_len(&self, reg: u16, need_writable: bool, min_len: u32) {
        let mut cache = self.local_ta_cache.borrow_mut();
        if let Some(e) = cache
            .iter_mut()
            .find(|e| e.reg == reg && (!need_writable || e.writable))
            && min_len > e.checked_min_len
        {
            e.checked_min_len = min_len;
        }
    }

    fn find_active_hoisted_ta(&self, reg: u16) -> Option<(u32, Variable, Variable, Option<u16>)> {
        let lidx = self.active_loop_idx.get()?;
        let vars = self.hoisted_ta_vars.get(lidx)?;
        vars.iter().find(|&&(r, _, _, _, _)| r == reg).map(
            |&(_, ta_tag, ptr_var, len_var, bce_iv_reg)| (ta_tag, ptr_var, len_var, bce_iv_reg),
        )
    }

    fn is_in_loop(&self, pc: u32) -> bool {
        self.in_loop_pcs.get(pc as usize).copied().unwrap_or(false)
    }

    fn effective_index_fb(&self, pc: u32) -> u16 {
        let fb = self
            .proto
            .index_feedback
            .get(pc as usize)
            .copied()
            .unwrap_or(0);
        if fb == 0 && self.proto_ta_fb != 0 && self.is_in_loop(pc) {
            IDX_FB_ALL_TA
        } else {
            fb
        }
    }

    #[inline]
    fn bump_ic_hit(&self, builder: &mut FunctionBuilder<'_>) {
        #[cfg(test)]
        {
            let hits = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, ic_hits) as i32,
            );
            let hits_next = builder.ins().iadd_imm_s(hits, 1);
            builder.ins().store(
                MemFlagsData::trusted(),
                hits_next,
                self.ctx_ptr,
                offset_of!(JitContext, ic_hits) as i32,
            );
        }
        #[cfg(not(test))]
        let _ = builder;
    }

    #[inline]
    pub(super) fn fast_iter(&self, reg: u16) -> Option<FastIterSlot> {
        self.fast_iters.iter().copied().find(|s| s.iter_reg == reg)
    }

    fn flush_exit_state(&self, builder: &mut FunctionBuilder<'_>) {
        self.flush_fuel(builder);
        if self.fast_iters.is_empty() {
            return;
        }
        let regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let mat_fn = self.load_helper_fn(builder, offset_of!(JitHelpers, materialize_iter));
        for &slot in &self.fast_iters {
            let kind = builder.use_var(slot.kind_var);
            let is_active = builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 0);
            let mat_blk = builder.create_block();
            let next_blk = builder.create_block();
            builder.ins().brif(is_active, mat_blk, &[], next_blk, &[]);
            builder.switch_to_block(mat_blk);
            let kind_u32 = builder.ins().uextend(types::I32, kind);
            let arr_v = builder.use_var(slot.arr_var);
            let idx_v = builder.use_var(slot.idx_var);
            let call = builder.ins().call_indirect(
                self.sigs.materialize_iter,
                mat_fn,
                &[self.ctx_ptr, kind_u32, arr_v, idx_v],
            );
            let iter_v = *builder.inst_results(call).first().unwrap_or(&arr_v);
            builder.ins().store(
                MemFlagsData::trusted(),
                iter_v,
                regs_ptr,
                i32::from(slot.iter_reg) * 8,
            );
            builder.ins().jump(next_blk, &[]);
            builder.switch_to_block(next_blk);
        }
    }

    fn store_resume_pc(&self, builder: &mut FunctionBuilder<'_>, pc: Value) {
        builder.ins().store(
            MemFlagsData::trusted(),
            pc,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
    }

    fn collect_flush_vals(
        &self,
        builder: &mut FunctionBuilder<'_>,
        mask: &RegSet,
    ) -> Vec<(u16, DeoptRegVal)> {
        if mask.is_empty() {
            return Vec::new();
        }
        let active_i32 = self.active_i32_mask.get();
        let active_u32 = self.active_u32_mask.get();
        let active_f64 = self.active_f64_mask.get();
        let local_f64_dirty = self.local_f64_dirty.get();
        let mut out = Vec::new();
        for (r, &maybe_var) in self.val_vars.iter().enumerate() {
            let Some(var) = maybe_var else {
                continue;
            };
            if mask.contains(r) && !self.boxed_mask.get(r).copied().unwrap_or(false) {
                let drv = if r < 64
                    && (active_i32 & (1u64 << r)) != 0
                    && let Some(i32_var) = self.i32_vars.get(r).copied().flatten()
                {
                    DeoptRegVal::I32(builder.use_var(i32_var))
                } else if r < 64
                    && (active_u32 & (1u64 << r)) != 0
                    && let Some(u32_var) = self.u32_vars.get(r).copied().flatten()
                {
                    DeoptRegVal::U32(builder.use_var(u32_var))
                } else if r < 64
                    && (active_f64 & (1u64 << r)) != 0
                    && let Some(f64_var) = self.f64_vars.get(r).copied().flatten()
                {
                    DeoptRegVal::F64(builder.use_var(f64_var))
                } else if r < 64
                    && (local_f64_dirty & (1u64 << r)) != 0
                    && let Some(fv) = self.local_f64[r].get()
                {
                    DeoptRegVal::LocalF64(fv)
                } else {
                    DeoptRegVal::Boxed(builder.use_var(var))
                };
                out.push((r as u16, drv));
            }
        }
        out
    }

    fn emit_flush_reg_vals(&self, builder: &mut FunctionBuilder<'_>, vals: &[(u16, DeoptRegVal)]) {
        if vals.is_empty() {
            return;
        }
        let regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        for &(r, drv) in vals {
            let val = match drv {
                DeoptRegVal::I32(iv) => self.box_i32(builder, iv),
                DeoptRegVal::U32(uv) => self.box_u32(builder, uv),
                DeoptRegVal::F64(fv) => self.box_f64_or_smi(builder, fv),
                DeoptRegVal::LocalF64(fv) => self.box_f64(builder, fv),
                DeoptRegVal::Boxed(v) => v,
            };
            builder
                .ins()
                .store(MemFlagsData::trusted(), val, regs_ptr, i32::from(r) * 8);
        }
    }

    fn emit_cold_exit_stub(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target_pc: u32,
        mask: &RegSet,
        dest_block: Block,
        cache: &ColdExitCache,
    ) {
        let vals = self.collect_flush_vals(builder, mask);
        let key = (target_pc, vals);
        if let Some(&stub) = cache.borrow().get(&key) {
            builder.ins().jump(stub, &[]);
            return;
        }
        let stub = builder.create_block();
        builder.set_cold_block(stub);
        builder.ins().jump(stub, &[]);
        builder.switch_to_block(stub);
        self.emit_flush_reg_vals(builder, &key.1);
        let pc_v = builder.ins().iconst(types::I32, i64::from(target_pc));
        builder.ins().jump(dest_block, &[BlockArg::Value(pc_v)]);
        cache.borrow_mut().insert(key, stub);
    }

    fn jump_deopt(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        let target_pc = self.current_deopt_rewind_pc.get().unwrap_or(pc);
        self.emit_cold_exit_stub(
            builder,
            target_pc,
            self.live_mask(target_pc),
            self.bailout_block,
            &self.deopt_stubs,
        );
    }

    fn check_helper_error(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        let err_prep = builder.create_block();
        builder.set_cold_block(err_prep);
        let ok = builder.create_block();
        builder.ins().brif(is_err, err_prep, &[], ok, &[]);
        builder.switch_to_block(err_prep);
        self.emit_cold_exit_stub(
            builder,
            pc,
            self.live_mask(pc),
            self.error_block,
            &self.error_flush_stubs,
        );
        builder.switch_to_block(ok);
    }

    /// Checks `JitContext::has_error` after a helper call whose caller already
    /// flushed `live_mask(pc)` to `regs_ptr`, jumping directly to the shared
    /// per-function `error_block` with `pc` as a block parameter.
    fn check_helper_error_flushed(&self, builder: &mut FunctionBuilder<'_>, pc: u32) {
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
        let ok = builder.create_block();
        builder
            .ins()
            .brif(is_err, self.error_block, &[BlockArg::Value(pc_v)], ok, &[]);
        builder.switch_to_block(ok);
    }

    fn active_i32_var(&self, reg: u16) -> Option<Variable> {
        let idx = reg as usize;
        if idx < 64 && (self.active_i32_mask.get() & (1u64 << idx)) != 0 {
            self.i32_vars.get(idx).copied().flatten()
        } else {
            None
        }
    }

    fn active_u32_var(&self, reg: u16) -> Option<Variable> {
        let idx = reg as usize;
        if idx < 64 && (self.active_u32_mask.get() & (1u64 << idx)) != 0 {
            self.u32_vars.get(idx).copied().flatten()
        } else {
            None
        }
    }

    fn active_f64_var(&self, reg: u16) -> Option<Variable> {
        let idx = reg as usize;
        if idx < 64 && (self.active_f64_mask.get() & (1u64 << idx)) != 0 {
            self.f64_vars.get(idx).copied().flatten()
        } else {
            None
        }
    }

    fn active_no_overflow_inc_mask(&self) -> u64 {
        self.active_no_overflow_inc_mask.get()
    }

    #[inline]
    fn val_var(&self, reg: usize) -> Option<Variable> {
        self.val_vars.get(reg).copied().flatten()
    }

    fn box_active_modified_to_val_vars(&self, builder: &mut FunctionBuilder<'_>) {
        let mut mi = self.active_mod_i32_mask.get();
        while mi != 0 {
            let r = mi.trailing_zeros() as usize;
            mi &= mi - 1;
            if let (Some(i32_var), Some(val_var)) =
                (self.i32_vars.get(r).copied().flatten(), self.val_var(r))
            {
                let iv = builder.use_var(i32_var);
                let boxed = self.box_i32(builder, iv);
                builder.def_var(val_var, boxed);
            }
        }
        let mut mu = self.active_mod_u32_mask.get();
        while mu != 0 {
            let r = mu.trailing_zeros() as usize;
            mu &= mu - 1;
            if let (Some(u32_var), Some(val_var)) =
                (self.u32_vars.get(r).copied().flatten(), self.val_var(r))
            {
                let uv = builder.use_var(u32_var);
                let boxed = self.box_u32(builder, uv);
                builder.def_var(val_var, boxed);
            }
        }
        let mut mf = self.active_mod_f64_mask.get();
        while mf != 0 {
            let r = mf.trailing_zeros() as usize;
            mf &= mf - 1;
            if let (Some(f64_var), Some(val_var)) =
                (self.f64_vars.get(r).copied().flatten(), self.val_var(r))
            {
                let fv = builder.use_var(f64_var);
                let boxed = self.box_f64_or_smi(builder, fv);
                builder.def_var(val_var, boxed);
            }
        }
    }

    fn get_local_f64(&self, reg: u16) -> Option<Value> {
        if self.val_var(reg as usize).is_none()
            || (reg as usize) >= 64
            || self.boxed_mask.get(reg as usize).copied().unwrap_or(true)
        {
            return None;
        }
        self.local_f64[reg as usize].get()
    }

    fn get_local_const_smi(&self, reg: u16) -> Option<i32> {
        let idx = reg as usize;
        if idx >= 64 || self.boxed_mask.get(idx).copied().unwrap_or(true) {
            return None;
        }
        self.local_const_smi[idx].get()
    }

    fn set_local_const_smi(&self, reg: u16, val: i32) {
        let idx = reg as usize;
        if idx < 64 && !self.boxed_mask.get(idx).copied().unwrap_or(true) {
            self.local_const_smi[idx].set(Some(val));
        }
    }

    fn clear_local_const_smi(&self, reg: u16) {
        let idx = reg as usize;
        if idx < 64 {
            self.local_const_smi[idx].set(None);
        }
    }

    fn clear_all_local_const_smis(&self) {
        for slot in &self.local_const_smi {
            slot.set(None);
        }
    }

    fn set_local_f64(&self, reg: u16, fv: Value) {
        self.clear_local_const_smi(reg);
        self.invalidate_local_ta_reg(reg);
        if self.val_var(reg as usize).is_some()
            && (reg as usize) < 64
            && !self.boxed_mask.get(reg as usize).copied().unwrap_or(true)
            && self.active_f64_var(reg).is_none()
            && self.active_i32_var(reg).is_none()
        {
            self.local_f64[reg as usize].set(Some(fv));
            self.local_f64_dirty
                .set(self.local_f64_dirty.get() | (1u64 << reg));
        }
    }

    fn set_local_f64_clean(&self, reg: u16, fv: Value) {
        self.clear_local_const_smi(reg);
        if self.val_var(reg as usize).is_some()
            && (reg as usize) < 64
            && !self.boxed_mask.get(reg as usize).copied().unwrap_or(true)
            && self.active_f64_var(reg).is_none()
            && self.active_i32_var(reg).is_none()
        {
            self.local_f64[reg as usize].set(Some(fv));
        }
    }

    fn clear_local_f64_reg(&self, reg: u16) {
        self.clear_local_const_smi(reg);
        if (reg as usize) < 64 {
            self.local_f64[reg as usize].set(None);
            self.local_f64_dirty
                .set(self.local_f64_dirty.get() & !(1u64 << reg));
        }
    }

    fn clear_all_local_f64(&self) {
        if self.local_f64_dirty.get() == 0 {
            for slot in &self.local_f64 {
                slot.set(None);
            }
            return;
        }
        for slot in &self.local_f64 {
            slot.set(None);
        }
        self.local_f64_dirty.set(0);
    }

    fn flush_and_clear_local_f64(&self, builder: &mut FunctionBuilder<'_>) {
        let mut dirty = self.local_f64_dirty.get();
        while dirty != 0 {
            let r = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            if let Some(fv) = self.local_f64[r].get()
                && let Some(var) = self.val_var(r)
            {
                let boxed = self.box_f64(builder, fv);
                builder.def_var(var, boxed);
            }
        }
        self.clear_all_local_f64();
        self.clear_all_local_const_smis();
    }

    fn read_reg(&self, builder: &mut FunctionBuilder<'_>, reg: u16, _pc: u32) -> Option<Value> {
        let idx = reg as usize;
        if idx >= self.boxed_mask.len() {
            return None;
        }
        if let Some(i32_var) = self.active_i32_var(reg) {
            let iv = builder.use_var(i32_var);
            Some(self.box_i32(builder, iv))
        } else if let Some(u32_var) = self.active_u32_var(reg) {
            let uv = builder.use_var(u32_var);
            Some(self.box_u32(builder, uv))
        } else if let Some(f64_var) = self.active_f64_var(reg) {
            let fv = builder.use_var(f64_var);
            Some(self.box_f64_or_smi(builder, fv))
        } else if let Some(var) = self.val_var(idx) {
            if let Some(fv) = self.get_local_f64(reg)
                && (self.local_f64_dirty.get() & (1u64 << reg)) != 0
            {
                return Some(self.box_f64(builder, fv));
            }
            Some(builder.use_var(var))
        } else {
            let regs_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, regs_ptr) as i32,
            );
            Some(builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                regs_ptr,
                (idx * 8) as i32,
            ))
        }
    }

    fn write_reg(
        &self,
        builder: &mut FunctionBuilder<'_>,
        reg: u16,
        val: Value,
        pc: u32,
    ) -> Option<()> {
        self.clear_local_f64_reg(reg);
        self.clear_local_const_smi(reg);
        self.invalidate_local_ta_reg(reg);
        let idx = reg as usize;
        if idx >= self.boxed_mask.len() {
            return None;
        }
        if let Some(i32_var) = self.active_i32_var(reg) {
            let is_i = self.is_int(builder, val);
            let ok_blk = builder.create_block();
            let deopt_here = builder.create_block();
            builder.set_cold_block(deopt_here);
            builder.ins().brif(is_i, ok_blk, &[], deopt_here, &[]);
            builder.switch_to_block(deopt_here);
            self.deopt_with_result(builder, reg, val, pc);
            builder.switch_to_block(ok_blk);
            let iv = builder.ins().ireduce(types::I32, val);
            builder.def_var(i32_var, iv);
        } else if let Some(u32_var) = self.active_u32_var(reg) {
            let (deopt_here, cont) = self.branch_unbox_u32(builder, val, u32_var);
            builder.switch_to_block(deopt_here);
            self.deopt_with_result(builder, reg, val, pc);
            builder.switch_to_block(cont);
        } else if let Some(f64_var) = self.active_f64_var(reg) {
            let (deopt_here, cont) = self.branch_unbox_number(builder, val, f64_var);
            builder.switch_to_block(deopt_here);
            self.deopt_with_result(builder, reg, val, pc);
            builder.switch_to_block(cont);
        } else if let Some(var) = self.val_var(idx) {
            builder.def_var(var, val);
        } else {
            let regs_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, regs_ptr) as i32,
            );
            builder
                .ins()
                .store(MemFlagsData::trusted(), val, regs_ptr, (idx * 8) as i32);
        }
        Some(())
    }

    fn emit_flush_regs(&self, builder: &mut FunctionBuilder<'_>, mask: &RegSet) {
        let vals = self.collect_flush_vals(builder, mask);
        self.emit_flush_reg_vals(builder, &vals);
    }

    fn is_int(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_INT)
    }

    fn is_bool(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_BOOL)
    }

    fn is_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_MASK);
        let masked = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::NotEqual, masked, TAG_MASK)
    }

    fn is_number(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let int_flag = self.is_int(builder, val);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().bor(int_flag, f64_flag)
    }

    fn is_bigint(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let shifted = builder.ins().ushr_imm_u(val, 32);
        builder
            .ins()
            .icmp_imm_s(IntCC::Equal, shifted, BIGINT_HANDLE_PREFIX)
    }

    fn is_nullish(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_NULL);
        let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
        builder.ins().bor(is_null, is_undef)
    }

    fn unbox_number_to_var(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        out_var: Variable,
        deopt_pc: u32,
    ) {
        let (deopt_here, cont) = self.branch_unbox_number(builder, val, out_var);
        builder.switch_to_block(deopt_here);
        self.jump_deopt(builder, deopt_pc);
        builder.switch_to_block(cont);
    }

    /// Deopts to `pc` after an instruction produced `val` for `reg`, whose unboxed
    /// variable cannot hold it.
    ///
    /// The variable is stale, so `val` itself goes to the frame register. A
    /// window rewind re-executes from an earlier PC and keeps the old value.
    fn deopt_with_result(&self, builder: &mut FunctionBuilder<'_>, reg: u16, val: Value, pc: u32) {
        if self.current_deopt_rewind_pc.get().is_some() {
            self.jump_deopt(builder, pc);
            return;
        }
        let mut mask = self.live_mask(pc).clone();
        mask.remove(reg as usize);
        self.emit_flush_regs(builder, &mask);
        let regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        builder
            .ins()
            .store(MemFlagsData::trusted(), val, regs_ptr, i32::from(reg) * 8);
        let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
        builder
            .ins()
            .jump(self.bailout_block, &[BlockArg::Value(pc_v)]);
    }

    /// Branches on whether `val` is a number, defining `out_var` when it is.
    ///
    /// Returns the unfilled block of the other case and the continuation block.
    fn branch_unbox_number(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        out_var: Variable,
    ) -> (Block, Block) {
        let int_flag = self.is_int(builder, val);
        let int_blk = builder.create_block();
        let not_int_blk = builder.create_block();
        let f64_blk = builder.create_block();
        let deopt_here = builder.create_block();
        builder.set_cold_block(deopt_here);
        let cont = builder.create_block();
        builder.ins().brif(int_flag, int_blk, &[], not_int_blk, &[]);

        builder.switch_to_block(int_blk);
        let i32_val = builder.ins().ireduce(types::I32, val);
        let as_f64 = builder.ins().fcvt_from_sint(types::F64, i32_val);
        builder.def_var(out_var, as_f64);
        builder.ins().jump(cont, &[]);

        builder.switch_to_block(not_int_blk);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().brif(f64_flag, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let raw_f64 = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        builder.def_var(out_var, raw_f64);
        builder.ins().jump(cont, &[]);

        (deopt_here, cont)
    }

    fn box_i32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, val);
        let tag = builder.ins().iconst(types::I64, TAG_INT);
        builder.ins().bor(tag, ext)
    }

    /// Boxes an unsigned 32-bit value (`0..=4294967295`) into a `JsValue`:
    /// values `<= 0x7fff_ffff` box as tagged `Int32`; values `>= 0x8000_0000` box as `f64`.
    fn box_u32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let is_high = builder.ins().icmp_imm_s(IntCC::SignedLessThan, val, 0);
        let f64_blk = builder.create_block();
        let smi_blk = builder.create_block();
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I64);
        builder.ins().brif(is_high, f64_blk, &[], smi_blk, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().fcvt_from_uint(types::F64, val);
        let boxed_f = self.box_f64(builder, f);
        builder.ins().jump(done_blk, &[boxed_f.into()]);

        builder.switch_to_block(smi_blk);
        let boxed_i = self.box_i32(builder, val);
        builder.ins().jump(done_blk, &[boxed_i.into()]);

        builder.switch_to_block(done_blk);
        out_param
    }

    /// Unboxes a `JsValue` into an exact unsigned 32-bit `I32` register (`0..=4294967295`),
    /// returning `(deopt_block, cont_block)`.
    fn branch_unbox_u32(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        out_var: Variable,
    ) -> (Block, Block) {
        let int_blk = builder.create_block();
        let c_f64 = builder.create_block();
        let f64_blk = builder.create_block();
        let f64_exact = builder.create_block();
        let deopt_here = builder.create_block();
        builder.set_cold_block(deopt_here);
        let cont = builder.create_block();

        let is_i = self.is_int(builder, val);
        builder.ins().brif(is_i, int_blk, &[], c_f64, &[]);

        builder.switch_to_block(int_blk);
        let iv = builder.ins().ireduce(types::I32, val);
        let non_neg = builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, iv, 0);
        let int_ok = builder.create_block();
        builder.ins().brif(non_neg, int_ok, &[], deopt_here, &[]);
        builder.switch_to_block(int_ok);
        builder.def_var(out_var, iv);
        builder.ins().jump(cont, &[]);

        builder.switch_to_block(c_f64);
        let is_f = self.is_f64(builder, val);
        builder.ins().brif(is_f, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        let min_f = builder.ins().f64const(2_147_483_648.0);
        let max_f = builder.ins().f64const(4_294_967_295.0);
        let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, f, min_f);
        let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, f, max_f);
        let in_range = builder.ins().band(ge_min, le_max);
        builder
            .ins()
            .brif(in_range, f64_exact, &[], deopt_here, &[]);

        builder.switch_to_block(f64_exact);
        let uv = builder.ins().fcvt_to_uint(types::I32, f);
        let back = builder.ins().fcvt_from_uint(types::F64, uv);
        let is_exact = builder.ins().fcmp(FloatCC::Equal, back, f);
        let f64_ok = builder.create_block();
        builder.ins().brif(is_exact, f64_ok, &[], deopt_here, &[]);
        builder.switch_to_block(f64_ok);
        builder.def_var(out_var, uv);
        builder.ins().jump(cont, &[]);

        (deopt_here, cont)
    }

    fn box_bool(&self, builder: &mut FunctionBuilder<'_>, flag: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, flag);
        let tag = builder.ins().iconst(types::I64, TAG_BOOL);
        builder.ins().bor(tag, ext)
    }

    fn box_f64(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), f);
        let canon = builder.ins().iconst(types::I64, CANONICAL_NAN);
        builder.ins().select(is_nan, canon, raw_bits)
    }

    fn box_f64_or_smi(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let min_v = builder.ins().f64const(-2_147_483_648.0);
        let max_v = builder.ins().f64const(2_147_483_647.0);
        let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, f, min_v);
        let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, f, max_v);
        let in_range = builder.ins().band(ge_min, le_max);
        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), f);
        let neg_zero_bits = builder
            .ins()
            .iconst(types::I64, (-0.0_f64).to_bits() as i64);
        let not_neg_zero = builder.ins().icmp(IntCC::NotEqual, raw_bits, neg_zero_bits);
        let candidate = builder.ins().band(in_range, not_neg_zero);

        let check_exact = builder.create_block();
        let smi_blk = builder.create_block();
        let f64_blk = builder.create_block();
        let join_blk = builder.create_block();
        let join_val = builder.append_block_param(join_blk, types::I64);

        builder
            .ins()
            .brif(candidate, check_exact, &[], f64_blk, &[]);

        builder.switch_to_block(check_exact);
        let iv = builder.ins().fcvt_to_sint(types::I32, f);
        let back = builder.ins().fcvt_from_sint(types::F64, iv);
        let is_exact = builder.ins().fcmp(FloatCC::Equal, back, f);
        builder.ins().brif(is_exact, smi_blk, &[], f64_blk, &[]);

        builder.switch_to_block(smi_blk);
        let smi = self.box_i32(builder, iv);
        builder
            .ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(smi)]);

        builder.switch_to_block(f64_blk);
        let boxed_f64 = self.box_f64(builder, f);
        builder.ins().jump(
            join_blk,
            &[cranelift_codegen::ir::BlockArg::Value(boxed_f64)],
        );

        builder.switch_to_block(join_blk);
        join_val
    }

    fn is_handle(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let tag = builder.ins().band(val, mask);
        let handle_tag = builder.ins().iconst(types::I64, TAG_HANDLE);
        builder.ins().icmp(IntCC::Equal, tag, handle_tag)
    }

    fn handle_kind(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let shifted = builder.ins().ushr_imm_u(val, 32);
        let mask = builder.ins().iconst(types::I64, 0xff);
        builder.ins().band(shifted, mask)
    }

    fn unbox_to_i32_or_deopt(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        deopt_pc: u32,
    ) -> Value {
        let int_blk = builder.create_block();
        let c_f64 = builder.create_block();
        let f64_blk = builder.create_block();
        let deopt_here = builder.create_block();
        builder.set_cold_block(deopt_here);
        let done = builder.create_block();
        let out_param = builder.append_block_param(done, types::I32);

        let is_i = self.is_int(builder, val);
        builder.ins().brif(is_i, int_blk, &[], c_f64, &[]);

        builder.switch_to_block(int_blk);
        let i32_v = builder.ins().ireduce(types::I32, val);
        builder.ins().jump(done, &[i32_v.into()]);

        builder.switch_to_block(c_f64);
        let is_f = self.is_f64(builder, val);
        builder.ins().brif(is_f, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        let wrapped = self.f64_to_i32_untagged(builder, f);
        builder.ins().jump(done, &[wrapped.into()]);

        builder.switch_to_block(deopt_here);
        self.jump_deopt(builder, deopt_pc);

        builder.switch_to_block(done);
        out_param
    }

    /// Native `ToInt32` / low-32-bit `ToUint32` conversion for an untagged `f64`.
    /// Fast path handles every finite double in `[-2^63, 2^63)` with a single
    /// `fcvt_to_sint(I64)` + `ireduce(I32)` (no `fmod`). `NaN` and `±Infinity`
    /// return `0` natively; only huge finite doubles (`|x| >= 2^63`) call Rust.
    fn f64_to_i32_untagged(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let f64_fast = builder.create_block();
        let f64_non_fast = builder.create_block();
        let f64_slow = builder.create_block();
        builder.set_cold_block(f64_non_fast);
        builder.set_cold_block(f64_slow);
        let done = builder.create_block();
        let out_param = builder.append_block_param(done, types::I32);

        let min_f = builder.ins().f64const(-9_223_372_036_854_775_808.0); // -2^63 (exact)
        let max_f = builder.ins().f64const(9_223_372_036_854_775_808.0); // +2^63 (exact)
        let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, f, min_f);
        let lt_max = builder.ins().fcmp(FloatCC::LessThan, f, max_f);
        let in_range = builder.ins().band(ge_min, lt_max);
        builder
            .ins()
            .brif(in_range, f64_fast, &[], f64_non_fast, &[]);

        builder.switch_to_block(f64_fast);
        let conv64 = builder.ins().fcvt_to_sint(types::I64, f);
        let conv32 = builder.ins().ireduce(types::I32, conv64);
        builder.ins().jump(done, &[conv32.into()]);

        builder.switch_to_block(f64_non_fast);
        // NaN or ±Infinity -> 0 natively; only |f| >= 2^63 finite calls the helper.
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let abs_f = builder.ins().fabs(f);
        let inf_f = builder.ins().f64const(f64::INFINITY);
        let is_inf = builder.ins().fcmp(FloatCC::Equal, abs_f, inf_f);
        let is_nan_or_inf = builder.ins().bor(is_nan, is_inf);
        let zero_i32 = builder.ins().iconst(types::I32, 0);
        builder
            .ins()
            .brif(is_nan_or_inf, done, &[zero_i32.into()], f64_slow, &[]);

        builder.switch_to_block(f64_slow);
        let fn_ptr = self.load_helper_fn(builder, offset_of!(JitHelpers, to_int32));
        let inst = builder
            .ins()
            .call_indirect(self.sigs.to_int32, fn_ptr, &[f]);
        let wrapped = builder.inst_results(inst)[0];
        builder.ins().jump(done, &[wrapped.into()]);

        builder.switch_to_block(done);
        out_param
    }

    fn unbox_active_to_i32(
        &self,
        builder: &mut FunctionBuilder<'_>,
        reg: u16,
        pc: u32,
    ) -> Option<Value> {
        if let Some(i32_var) = self.active_i32_var(reg) {
            Some(builder.use_var(i32_var))
        } else if let Some(u32_var) = self.active_u32_var(reg) {
            Some(builder.use_var(u32_var))
        } else if let Some(f64_var) = self.active_f64_var(reg) {
            let f = builder.use_var(f64_var);
            Some(self.f64_to_i32_untagged(builder, f))
        } else {
            let val = self.read_reg(builder, reg, pc)?;
            Some(self.unbox_to_i32_or_deopt(builder, val, pc))
        }
    }

    fn eval_truthy_to_var(&self, builder: &mut FunctionBuilder<'_>, val: Value, pc: u32) {
        let done = builder.create_block();
        let int_blk = builder.create_block();
        let c_bool = builder.create_block();
        let bool_blk = builder.create_block();
        let c_nullish = builder.create_block();
        let nullish_blk = builder.create_block();
        let c_handle = builder.create_block();
        let handle_blk = builder.create_block();
        let handle_true = builder.create_block();
        let handle_helper = builder.create_block();
        let c_f64 = builder.create_block();
        let f64_blk = builder.create_block();
        let deopt_here = builder.create_block();
        builder.set_cold_block(deopt_here);

        let is_i = self.is_int(builder, val);
        builder.ins().brif(is_i, int_blk, &[], c_bool, &[]);

        builder.switch_to_block(int_blk);
        let i32_v = builder.ins().ireduce(types::I32, val);
        let nz = builder.ins().icmp_imm_s(IntCC::NotEqual, i32_v, 0);
        builder.def_var(self.tmp_bool, nz);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_bool);
        let is_b = self.is_bool(builder, val);
        builder.ins().brif(is_b, bool_blk, &[], c_nullish, &[]);

        builder.switch_to_block(bool_blk);
        let one_mask = builder.ins().iconst(types::I64, 1);
        let bit = builder.ins().band(val, one_mask);
        let bval = builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
        builder.def_var(self.tmp_bool, bval);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_nullish);
        let is_n = self.is_nullish(builder, val);
        builder.ins().brif(is_n, nullish_blk, &[], c_handle, &[]);

        builder.switch_to_block(nullish_blk);
        let f_false = builder.ins().iconst(types::I8, 0);
        builder.def_var(self.tmp_bool, f_false);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_handle);
        let is_h = self.is_handle(builder, val);
        builder.ins().brif(is_h, handle_blk, &[], c_f64, &[]);

        builder.switch_to_block(handle_blk);
        let kind = self.handle_kind(builder, val);
        let is_str = builder.ins().icmp_imm_s(
            IntCC::Equal,
            kind,
            i64::from(crate::value::HeapKind::String as u8),
        );
        let is_bi = builder.ins().icmp_imm_s(
            IntCC::Equal,
            kind,
            i64::from(crate::value::HeapKind::BigInt as u8),
        );
        let needs_helper = builder.ins().bor(is_str, is_bi);
        builder
            .ins()
            .brif(needs_helper, handle_helper, &[], handle_true, &[]);

        builder.switch_to_block(handle_true);
        let t_true = builder.ins().iconst(types::I8, 1);
        builder.def_var(self.tmp_bool, t_true);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(handle_helper);
        let fn_ptr = self.load_helper_fn(builder, offset_of!(JitHelpers, is_truthy));
        let inst = builder
            .ins()
            .call_indirect(self.sigs.is_truthy, fn_ptr, &[self.ctx_ptr, val]);
        let res_i32 = builder.inst_results(inst)[0];
        let res_b = builder.ins().icmp_imm_s(IntCC::NotEqual, res_i32, 0);
        builder.def_var(self.tmp_bool, res_b);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(c_f64);
        let is_f = self.is_f64(builder, val);
        builder.ins().brif(is_f, f64_blk, &[], deopt_here, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
        let zero_bits = builder.ins().iconst(types::I64, 0);
        let zero = builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), zero_bits);
        let ordered = builder.ins().fcmp(FloatCC::Ordered, f, f);
        let non_zero = builder.ins().fcmp(FloatCC::NotEqual, f, zero);
        let f_truthy = builder.ins().band(ordered, non_zero);
        builder.def_var(self.tmp_bool, f_truthy);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(deopt_here);
        self.jump_deopt(builder, pc);

        builder.switch_to_block(done);
    }
}

fn compute_block_pred_counts(code: &[OpCode], osr_entry: Option<usize>) -> Vec<u32> {
    let len = code.len();
    let mut preds = vec![0u32; len];
    if len == 0 {
        return preds;
    }
    preds[0] = 2;
    if let Some(pc) = osr_entry
        && pc < len
    {
        preds[pc] = 2;
    }
    for (idx, op) in code.iter().enumerate() {
        match *op {
            OpCode::Jump { target } | OpCode::LoopBack { target } => {
                if let Some(slot) = preds.get_mut(target as usize) {
                    *slot = slot.saturating_add(1);
                }
            }
            OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                if let Some(slot) = preds.get_mut(target as usize) {
                    *slot = slot.saturating_add(1);
                }
                if let Some(slot) = preds.get_mut(idx + 1) {
                    *slot = slot.saturating_add(1);
                }
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if catch_target != u32::MAX
                    && let Some(slot) = preds.get_mut(catch_target as usize)
                {
                    *slot = 2;
                }
                if finally_target != u32::MAX
                    && let Some(slot) = preds.get_mut(finally_target as usize)
                {
                    *slot = 2;
                }
                if let Some(slot) = preds.get_mut(idx + 1) {
                    *slot = slot.saturating_add(1);
                }
            }
            OpCode::Return { .. } | OpCode::Throw { .. } => {}
            _ => {
                if let Some(slot) = preds.get_mut(idx + 1) {
                    *slot = slot.saturating_add(1);
                }
            }
        }
    }
    preds
}

/// Returns `true` if a later property access in the same basic block reads or writes
/// `obj_reg` before `obj_reg` is overwritten or control flow / a call occurs.
fn has_later_prop_access_in_block(
    proto: &FunctionProto,
    start_pc: usize,
    obj_reg: u16,
    block_starts: &[bool],
) -> bool {
    let mut pc = start_pc;
    while pc < proto.code.len() {
        if block_starts.get(pc).copied().unwrap_or(true) {
            return false;
        }
        match proto.code[pc] {
            OpCode::GetPropIc { obj, dst, .. } => {
                if obj == obj_reg {
                    return true;
                }
                if dst == obj_reg {
                    return false;
                }
            }
            OpCode::SetPropIc { obj, .. }
            | OpCode::DefineOwnPropIc { obj, .. }
            | OpCode::SetPrivate { obj, .. } => {
                if obj == obj_reg {
                    return true;
                }
            }
            OpCode::GetPrivate { obj, dst, .. } | OpCode::HasPrivate { obj, dst, .. } => {
                if obj == obj_reg {
                    return true;
                }
                if dst == obj_reg {
                    return false;
                }
            }
            OpCode::Move { dst, .. }
            | OpCode::LoadConst { dst, .. }
            | OpCode::LoadSmi { dst, .. }
            | OpCode::LoadUndef { dst }
            | OpCode::LoadNull { dst }
            | OpCode::LoadBool { dst, .. }
            | OpCode::LoadThis { dst }
            | OpCode::Add { dst, .. }
            | OpCode::Sub { dst, .. }
            | OpCode::Mul { dst, .. }
            | OpCode::Div { dst, .. }
            | OpCode::Mod { dst, .. }
            | OpCode::Neg { dst, .. }
            | OpCode::BitAnd { dst, .. }
            | OpCode::BitOr { dst, .. }
            | OpCode::BitXor { dst, .. }
            | OpCode::Shl { dst, .. }
            | OpCode::Shr { dst, .. }
            | OpCode::UShr { dst, .. }
            | OpCode::GetIndex { dst, .. }
            | OpCode::LoadCtx { dst, .. }
            | OpCode::LoadCtxChecked { dst, .. }
            | OpCode::GetGlobal { dst, .. } => {
                if dst == obj_reg {
                    return false;
                }
            }
            OpCode::Nop | OpCode::SetIndex { .. } | OpCode::DefineOwnIndex { .. } => {}
            _ => return false,
        }
        pc += 1;
    }
    false
}

fn collect_block_starts(code: &[OpCode], osr_entry: Option<usize>) -> HashSet<usize> {
    let mut starts = HashSet::new();
    starts.insert(0);
    if let Some(pc) = osr_entry {
        starts.insert(pc);
    }
    for (idx, op) in code.iter().enumerate() {
        match *op {
            OpCode::Jump { target } | OpCode::LoopBack { target } => {
                starts.insert(target as usize);
                if idx + 1 < code.len() {
                    starts.insert(idx + 1);
                }
            }
            OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                starts.insert(target as usize);
                if idx + 1 < code.len() {
                    starts.insert(idx + 1);
                }
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if catch_target != u32::MAX {
                    starts.insert(catch_target as usize);
                }
                if finally_target != u32::MAX {
                    starts.insert(finally_target as usize);
                }
                if idx + 1 < code.len() {
                    starts.insert(idx + 1);
                }
            }
            OpCode::Return { .. } if idx + 1 < code.len() => {
                starts.insert(idx + 1);
            }
            _ => {}
        }
    }
    starts
}

/// Compact arbitrary-length bitset for register liveness sets.
///
/// Inline storage covers registers `0..256` with zero heap allocation; larger
/// frames spill to a `Box<[u64]>`.
#[derive(Clone, PartialEq, Eq, Debug)]
enum RegSet {
    Inline([u64; 4]),
    Heap(Box<[u64]>),
}

static EMPTY_REG_SET: RegSet = RegSet::Inline([0; 4]);

impl RegSet {
    fn new(num_regs: usize) -> Self {
        if num_regs <= 256 {
            Self::Inline([0; 4])
        } else {
            Self::Heap(vec![0u64; num_regs.div_ceil(64)].into_boxed_slice())
        }
    }

    fn fill_all(num_regs: usize) -> Self {
        let mut set = Self::new(num_regs);
        let full_words = num_regs / 64;
        let rem = num_regs % 64;
        let words = set.words_mut();
        for w in words.iter_mut().take(full_words) {
            *w = u64::MAX;
        }
        if rem != 0
            && let Some(w) = words.get_mut(full_words)
        {
            *w = (1u64 << rem) - 1;
        }
        set
    }

    #[inline]
    fn words(&self) -> &[u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn words_mut(&mut self) -> &mut [u64] {
        match self {
            Self::Inline(w) => w,
            Self::Heap(w) => w,
        }
    }

    #[inline]
    fn low_u64(&self) -> u64 {
        self.words().first().copied().unwrap_or(0)
    }

    fn clear(&mut self) {
        self.words_mut().fill(0);
    }

    fn copy_from(&mut self, other: &RegSet) {
        let src = other.words();
        if src.len() > self.words().len() {
            *self = other.clone();
            return;
        }
        let dst = self.words_mut();
        let n = src.len();
        dst[..n].copy_from_slice(src);
        dst[n..].fill(0);
    }

    fn ensure_word(&mut self, word: usize) {
        if word < self.words().len() {
            return;
        }
        let mut grown = vec![0u64; word + 1];
        let old = self.words();
        grown[..old.len()].copy_from_slice(old);
        *self = Self::Heap(grown.into_boxed_slice());
    }

    fn insert(&mut self, r: usize) {
        let word = r / 64;
        self.ensure_word(word);
        self.words_mut()[word] |= 1u64 << (r % 64);
    }

    fn insert_range(&mut self, start: u16, count: u16) {
        for i in 0..count {
            self.insert(start.saturating_add(i) as usize);
        }
    }

    fn remove(&mut self, r: usize) {
        let word = r / 64;
        if let Some(w) = self.words_mut().get_mut(word) {
            *w &= !(1u64 << (r % 64));
        }
    }

    #[inline]
    fn contains(&self, r: usize) -> bool {
        self.words()
            .get(r / 64)
            .is_some_and(|&w| (w & (1u64 << (r % 64))) != 0)
    }

    fn union_with(&mut self, other: &RegSet) -> bool {
        let src = other.words();
        if let Some(max_nz) = src.iter().rposition(|&w| w != 0) {
            self.ensure_word(max_nz);
        }
        let dst = self.words_mut();
        let n = dst.len().min(src.len());
        let mut changed = false;
        for i in 0..n {
            let next = dst[i] | src[i];
            if next != dst[i] {
                dst[i] = next;
                changed = true;
            }
        }
        changed
    }

    fn diff_with(&mut self, other: &RegSet) {
        let dst = self.words_mut();
        let src = other.words();
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] &= !src[i];
        }
    }

    fn intersect_with(&mut self, other: &RegSet) {
        let dst = self.words_mut();
        let src = other.words();
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] &= src[i];
        }
        dst[n..].fill(0);
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.words().iter().all(|&w| w == 0)
    }

    fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.words()
            .iter()
            .copied()
            .enumerate()
            .flat_map(|(wi, mut w)| {
                std::iter::from_fn(move || {
                    if w == 0 {
                        None
                    } else {
                        let bit = w.trailing_zeros() as usize;
                        w &= w - 1;
                        Some(wi * 64 + bit)
                    }
                })
            })
    }
}

/// Returns the maximum number of registers promoted to Cranelift SSA variables
/// in large Tier-2 functions.
///
/// Temporary benchmark hook: `ECMAR_LARGE_FN_SSA_LIMIT` overrides the default
/// (`64`); `0` disables the cap.
const fn large_fn_ssa_limit() -> usize {
    16
}

/// Populates `uses` and `defs` for a single bytecode instruction.
/// Conservative fallback copies `all_mask` into `uses` so no live register or GC
/// root can ever be dropped.
fn op_use_def(op: OpCode, all_mask: &RegSet, uses: &mut RegSet, defs: &mut RegSet) {
    match op {
        OpCode::Nop
        | OpCode::Jump { .. }
        | OpCode::LoopBack { .. }
        | OpCode::ThrowTypeError { .. }
        | OpCode::PopTry
        | OpCode::PopWith
        | OpCode::PushContext { .. }
        | OpCode::PopContext
        | OpCode::CopyContext => {}

        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadThis { dst }
        | OpCode::LoadNewTarget { dst }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::NewObject { dst }
        | OpCode::GetTemplateObject { dst, .. }
        | OpCode::GetArgCount { dst }
        | OpCode::NewRegExp { dst, .. }
        | OpCode::MakeClosure { dst, .. }
        | OpCode::ImportMeta { dst } => {
            defs.insert(dst as usize);
        }
        OpCode::GetArgIndex { dst, idx } => {
            uses.insert(idx as usize);
            defs.insert(dst as usize);
        }
        OpCode::CallApplyArgs {
            dst,
            callee,
            this_arg,
            ..
        } => {
            uses.insert(callee as usize);
            uses.insert(this_arg as usize);
            defs.insert(dst as usize);
        }

        OpCode::SetGlobal { src, .. }
        | OpCode::StoreCtx { src, .. }
        | OpCode::StoreCtxChecked { src, .. }
        | OpCode::BindSuperThis { src }
        | OpCode::Return { src }
        | OpCode::Throw { src }
        | OpCode::PushWith { obj: src }
        | OpCode::JumpIfFalse { cond: src, .. }
        | OpCode::JumpIfTrue { cond: src, .. }
        | OpCode::JumpIfNullish { val: src, .. }
        | OpCode::JumpIfUndef { val: src, .. } => {
            uses.insert(src as usize);
        }

        OpCode::IncLocal { dst } | OpCode::DecLocal { dst } => {
            uses.insert(dst as usize);
            defs.insert(dst as usize);
        }
        OpCode::PrepareIndexKey { obj, key } => {
            uses.insert(obj as usize);
            uses.insert(key as usize);
            defs.insert(key as usize);
        }

        OpCode::ToNumeric { dst, src }
        | OpCode::Move { dst, src }
        | OpCode::Neg { dst, src }
        | OpCode::Pos { dst, src }
        | OpCode::Not { dst, src }
        | OpCode::BitNot { dst, src }
        | OpCode::Typeof { dst, src }
        | OpCode::ToString { dst, src }
        | OpCode::GetPropIc { dst, obj: src, .. }
        | OpCode::GetPrivate { dst, obj: src, .. }
        | OpCode::HasPrivate { dst, obj: src, .. }
        | OpCode::ArraySlice { dst, arr: src, .. }
        | OpCode::GetIterator { dst, src, .. }
        | OpCode::Await { dst, src }
        | OpCode::Yield { dst, src }
        | OpCode::GetSuperBase { dst, home: src } => {
            uses.insert(src as usize);
            defs.insert(dst as usize);
        }
        OpCode::ConcatN { dst, base, count } => {
            for i in 0..count {
                uses.insert(base.saturating_add(i) as usize);
            }
            defs.insert(dst as usize);
        }
        OpCode::ObjectKeys {
            dst,
            obj: src,
            snap,
        } => {
            uses.insert(src as usize);
            defs.insert(dst as usize);
            if snap != u16::MAX {
                defs.insert(snap as usize);
                defs.insert(snap.saturating_add(1) as usize);
            }
        }
        OpCode::ForInHasKey {
            dst,
            obj,
            snap,
            key,
        } => {
            uses.insert(obj as usize);
            uses.insert(key as usize);
            if snap != u16::MAX {
                uses.insert(snap as usize);
                uses.insert(snap.saturating_add(1) as usize);
            }
            defs.insert(dst as usize);
        }
        OpCode::DynamicImport {
            dst, src, options, ..
        } => {
            uses.insert(src as usize);
            if options != u16::MAX {
                uses.insert(options as usize);
            }
            defs.insert(dst as usize);
        }

        OpCode::SetPropIc { obj, val, .. }
        | OpCode::DefineOwnPropIc { obj, val, .. }
        | OpCode::SetPrivate { obj, val, .. }
        | OpCode::InitPrivate { obj, val, .. }
        | OpCode::ArrayPush { arr: obj, val }
        | OpCode::ArraySpread { arr: obj, src: val }
        | OpCode::ObjectSpread { dst: obj, src: val }
        | OpCode::AttachMethod {
            ctor: obj,
            func: val,
            ..
        }
        | OpCode::AttachAccessor {
            ctor: obj,
            func: val,
            ..
        }
        | OpCode::InheritClass {
            sub_ctor: obj,
            super_ctor: val,
        }
        | OpCode::DefineObjectProto { obj, proto: val } => {
            uses.insert(obj as usize);
            uses.insert(val as usize);
        }
        OpCode::GetSuperProp {
            dst,
            base,
            key,
            receiver,
        } => {
            uses.insert(base as usize);
            uses.insert(key as usize);
            uses.insert(receiver as usize);
            defs.insert(dst as usize);
        }
        OpCode::GetSuperPropIc {
            dst,
            home,
            receiver,
            ..
        } => {
            uses.insert(home as usize);
            uses.insert(receiver as usize);
            defs.insert(dst as usize);
        }
        OpCode::SetSuperProp {
            dst,
            base,
            key,
            val,
            receiver,
        } => {
            uses.insert(base as usize);
            uses.insert(key as usize);
            uses.insert(val as usize);
            uses.insert(receiver as usize);
            defs.insert(dst as usize);
        }

        OpCode::SetIndex { obj, key, val }
        | OpCode::DefineOwnIndex { obj, key, val }
        | OpCode::AttachMethodKey {
            ctor: obj,
            key,
            func: val,
            ..
        }
        | OpCode::AttachAccessorKey {
            ctor: obj,
            key,
            func: val,
            ..
        }
        | OpCode::DefineObjectAccessor {
            obj,
            key,
            func: val,
            ..
        } => {
            uses.insert(obj as usize);
            uses.insert(key as usize);
            uses.insert(val as usize);
        }

        OpCode::GetIndex { dst, obj, key }
        | OpCode::DeleteProp { dst, obj, key }
        | OpCode::ObjectRest {
            dst,
            src: obj,
            exclude_arr: key,
        }
        | OpCode::IteratorNext {
            dst,
            iter: obj,
            val: key,
        }
        | OpCode::Add {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::AddInt {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Sub {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Mul {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Div {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Mod {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Pow {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::BitAnd {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::BitOr {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::BitXor {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Shl {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Shr {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::UShr {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::EqEq {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::BangEq {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::StrictEq {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::StrictNe {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Lt {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::LessInt {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::LtEq {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Gt {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::GtEq {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::In {
            dst,
            a: obj,
            b: key,
        }
        | OpCode::Instanceof {
            dst,
            a: obj,
            b: key,
        } => {
            uses.insert(obj as usize);
            uses.insert(key as usize);
            defs.insert(dst as usize);
        }

        OpCode::NewArray { dst, start, count } => {
            uses.insert_range(start, count);
            defs.insert(dst as usize);
        }

        OpCode::Call {
            dst,
            callee,
            base,
            argc,
            ..
        }
        | OpCode::DirectCall {
            dst,
            callee,
            base,
            argc,
            ..
        }
        | OpCode::New {
            dst,
            callee,
            base,
            argc,
        } => {
            uses.insert(callee as usize);
            uses.insert_range(base, argc);
            defs.insert(dst as usize);
        }

        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
            ..
        }
        | OpCode::SuperCall {
            dst,
            this_reg,
            callee,
            base,
            argc,
        } => {
            uses.insert(this_reg as usize);
            uses.insert(callee as usize);
            uses.insert_range(base, argc);
            defs.insert(dst as usize);
        }

        OpCode::CallSpread {
            dst,
            callee,
            args_arr,
        }
        | OpCode::DirectCallSpread {
            dst,
            callee,
            args_arr,
        }
        | OpCode::NewSpread {
            dst,
            callee,
            args_arr,
        } => {
            uses.insert(callee as usize);
            uses.insert(args_arr as usize);
            defs.insert(dst as usize);
        }

        OpCode::CallMethodSpread {
            dst,
            this_reg,
            callee,
            args_arr,
        }
        | OpCode::SuperCallSpread {
            dst,
            this_reg,
            callee,
            args_arr,
        } => {
            uses.insert(this_reg as usize);
            uses.insert(callee as usize);
            uses.insert(args_arr as usize);
            defs.insert(dst as usize);
        }

        OpCode::PushTry { .. } | OpCode::EndFinally { .. } | OpCode::HasWithProp { .. } => {
            let _ = uses.union_with(all_mask);
        }
    }
}

/// Computes per-PC live-in register bitsets via backward dataflow over the CFG.
fn compute_liveness(code: &[OpCode], reg_count: usize) -> Vec<RegSet> {
    let n = code.len();
    let all_mask = RegSet::fill_all(reg_count);
    let mut use_def = Vec::with_capacity(n);
    for &op in code {
        let mut uses = RegSet::new(reg_count);
        let mut defs = RegSet::new(reg_count);
        op_use_def(op, &all_mask, &mut uses, &mut defs);
        use_def.push((uses, defs));
    }
    let mut live_in = vec![RegSet::new(reg_count); n];
    if n == 0 {
        return live_in;
    }
    // Any op inside a `try` can throw into its handlers, so their live-in set
    // must be flushed there too.
    let mut handlers: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (try_pc, &op) in code.iter().enumerate() {
        let OpCode::PushTry {
            catch_target,
            finally_target,
            ..
        } = op
        else {
            continue;
        };
        let targets = [catch_target, finally_target]
            .into_iter()
            .filter(|&t| t != u32::MAX)
            .map(|t| t as usize);
        let end = targets.clone().max().unwrap_or(0).min(n);
        for (pc, list) in handlers.iter_mut().enumerate().take(end).skip(try_pc + 1) {
            list.extend(targets.clone().filter(|&t| t > pc));
        }
    }

    let mut next_in = RegSet::new(reg_count);
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..n).rev() {
            let op = code[pc];
            next_in.clear();
            match op {
                OpCode::Jump { target } | OpCode::LoopBack { target } => {
                    if let Some(t) = live_in.get(target as usize) {
                        let _ = next_in.union_with(t);
                    }
                }
                OpCode::Return { .. } | OpCode::Throw { .. } | OpCode::EndFinally { .. } => {}
                OpCode::JumpIfFalse { target, .. }
                | OpCode::JumpIfTrue { target, .. }
                | OpCode::JumpIfNullish { target, .. }
                | OpCode::JumpIfUndef { target, .. } => {
                    if let Some(fall) = live_in.get(pc + 1) {
                        let _ = next_in.union_with(fall);
                    }
                    if let Some(t) = live_in.get(target as usize) {
                        let _ = next_in.union_with(t);
                    }
                }
                OpCode::PushTry {
                    catch_target,
                    finally_target,
                    ..
                } => {
                    if let Some(fall) = live_in.get(pc + 1) {
                        let _ = next_in.union_with(fall);
                    }
                    if catch_target != u32::MAX
                        && let Some(t) = live_in.get(catch_target as usize)
                    {
                        let _ = next_in.union_with(t);
                    }
                    if finally_target != u32::MAX
                        && let Some(t) = live_in.get(finally_target as usize)
                    {
                        let _ = next_in.union_with(t);
                    }
                }
                _ => {
                    if let Some(fall) = live_in.get(pc + 1) {
                        let _ = next_in.union_with(fall);
                    }
                }
            }
            let (use_m, def_m) = &use_def[pc];
            next_in.diff_with(def_m);
            let _ = next_in.union_with(use_m);
            // A throwing op never wrote its destination, so no def kills these.
            for &t in &handlers[pc] {
                if let Some(handler_live) = live_in.get(t) {
                    let _ = next_in.union_with(handler_live);
                }
            }
            next_in.intersect_with(&all_mask);
            if next_in != live_in[pc] {
                live_in[pc].copy_from(&next_in);
                changed = true;
            }
        }
    }
    live_in
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn build_ir<'a>(
    builder: &mut FunctionBuilder<'_>,
    main: ProtoView<'a>,
    caller_proto_id: u32,
    osr_entry: Option<usize>,
    boxed_regs: &[u16],
    lookup_callee: &'a dyn Fn(u32) -> Option<ProtoView<'a>>,
    ptr_ty: types::Type,
    call_conv: CallConv,
    has_native_floor: bool,
    scalar_repl_guard: &'a crate::vm::ValidityCellGuard,
    string_proto_guard: Option<&'a crate::vm::ValidityCellGuard>,
    object_proto_clean: bool,
    has_fuel_limit: bool,
    optimize: bool,
    collect_uninit_call_ic: bool,
) -> Option<(
    Vec<DeoptSite>,
    Vec<u32>,
    Vec<crate::vm::ValidityCellGuard>,
    InlineCompileStats,
)> {
    let proto = main.proto;
    let entry_block = builder.create_block();
    builder.append_block_params_for_function_params(entry_block);

    let fuel_exhausted_block = builder.create_block();
    builder.append_block_param(fuel_exhausted_block, types::I32);
    builder.set_cold_block(fuel_exhausted_block);
    let bailout_block = builder.create_block();
    builder.append_block_param(bailout_block, types::I32);
    builder.set_cold_block(bailout_block);
    let error_block = builder.create_block();
    builder.append_block_param(error_block, types::I32);
    builder.set_cold_block(error_block);
    let single_op_exit_block = builder.create_block();
    builder.append_block_param(single_op_exit_block, types::I32); // status
    builder.append_block_param(single_op_exit_block, types::I32); // pc + 1
    builder.set_cold_block(single_op_exit_block);

    let mut starts = collect_block_starts(&proto.code, osr_entry);
    let mut block_pred_counts = compute_block_pred_counts(&proto.code, osr_entry);
    // A built-in iterator jumps past the two property reads of a `for-of` head.
    for pc in 0..proto.code.len() {
        if let Some(site) =
            crate::vm::Vm::match_for_of_at_loop_start(&proto.code, &proto.constants, pc)
        {
            starts.insert(site.after_pc as usize);
            if let Some(slot) = block_pred_counts.get_mut(site.after_pc as usize) {
                *slot = 2;
            }
        }
    }
    let mut block_starts = vec![false; proto.code.len()];
    let mut blocks: Vec<Option<Block>> = vec![None; proto.code.len()];
    for &idx in &starts {
        if let Some(slot) = block_starts.get_mut(idx) {
            *slot = true;
        }
        if let Some(slot) = blocks.get_mut(idx) {
            *slot = Some(builder.create_block());
        }
    }

    let reg_count = proto.reg_count as usize;
    let mut boxed_mask = vec![false; reg_count];
    for &r in boxed_regs {
        if let Some(slot) = boxed_mask.get_mut(r as usize) {
            *slot = true;
        }
    }

    let is_large_fn = reg_count > 64 || proto.code.len() > 512;
    let has_loop = proto
        .code
        .iter()
        .any(|op| matches!(op, OpCode::LoopBack { .. }));
    let compact_loop_free = !has_loop && proto.code.len() >= 32;
    let use_mem_regs = is_large_fn || !optimize;
    let val_vars: Vec<Option<Variable>> = if !optimize {
        Vec::new()
    } else if !is_large_fn {
        (0..reg_count)
            .map(|_| Some(builder.declare_var(types::I64)))
            .collect()
    } else {
        // Selective SSA for large Tier-2 functions: promote the top `limit`
        // unboxed registers across `0..reg_count` by static loop read+write count.
        let limit = large_fn_ssa_limit();
        if limit == usize::MAX {
            (0..reg_count)
                .map(|r| {
                    if !boxed_mask.get(r).copied().unwrap_or(true) {
                        Some(builder.declare_var(types::I64))
                    } else {
                        None
                    }
                })
                .collect()
        } else {
            let mut counts = vec![0u32; reg_count];
            let mut in_loop = vec![false; proto.code.len()];
            let mut has_loop = false;
            for (pc, op) in proto.code.iter().enumerate() {
                if let OpCode::LoopBack { target } = *op {
                    let start = (target as usize).min(pc);
                    for flag in in_loop.iter_mut().take(pc + 1).skip(start) {
                        *flag = true;
                    }
                    has_loop = true;
                }
            }
            let all_mask = RegSet::fill_all(reg_count);
            let mut uses = RegSet::new(reg_count);
            let mut defs = RegSet::new(reg_count);
            for (pc, op) in proto.code.iter().enumerate() {
                if has_loop && !in_loop[pc] {
                    continue;
                }
                uses.clear();
                defs.clear();
                op_use_def(*op, &all_mask, &mut uses, &mut defs);
                let _ = uses.union_with(&defs);
                for r in uses.iter_ones() {
                    if r < reg_count && !boxed_mask.get(r).copied().unwrap_or(true) {
                        counts[r] = counts[r].saturating_add(1);
                    }
                }
            }
            let mut ranked: Vec<(usize, u32)> = counts
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, c)| c > 0)
                .collect();
            ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(limit);
            let mut vars = vec![None; reg_count];
            for (r, _) in ranked {
                if let Some(slot) = vars.get_mut(r) {
                    *slot = Some(builder.declare_var(types::I64));
                }
            }
            vars
        }
    };
    let live_at = compute_liveness(&proto.code, reg_count);
    let live_at_low: Vec<u64> = live_at.iter().map(RegSet::low_u64).collect();
    let ir_analysis = ir::analyze(
        proto,
        &live_at_low,
        &boxed_mask,
        osr_entry,
        object_proto_clean && !is_large_fn,
    );
    let mut virtual_slot_vars = Vec::with_capacity(ir_analysis.virtual_allocs.total_slots);
    for _ in 0..ir_analysis.virtual_allocs.total_slots {
        virtual_slot_vars.push(builder.declare_var(types::I64));
    }
    let mut i32_vars: Vec<Option<Variable>> = vec![None; reg_count];
    let mut u32_vars: Vec<Option<Variable>> = vec![None; reg_count];
    let mut f64_vars: Vec<Option<Variable>> = vec![None; reg_count];
    if !use_mem_regs {
        for r in 0..reg_count.min(64) {
            if (ir_analysis.any_i32_mask & (1u64 << r)) != 0 {
                i32_vars[r] = Some(builder.declare_var(types::I32));
            }
            if (ir_analysis.any_u32_mask & (1u64 << r)) != 0 {
                u32_vars[r] = Some(builder.declare_var(types::I32));
            }
            if (ir_analysis.any_f64_mask & (1u64 << r)) != 0 {
                f64_vars[r] = Some(builder.declare_var(types::F64));
            }
        }
    }
    let mut preheader_by_header: Vec<Option<Block>> = vec![None; proto.code.len()];
    let mut hoisted_ta_vars: Vec<Vec<HoistedTaSlot>> = Vec::with_capacity(if use_mem_regs {
        0
    } else {
        ir_analysis.typed_loops.len()
    });
    for tloop in if use_mem_regs {
        &[][..]
    } else {
        ir_analysis.typed_loops.as_slice()
    } {
        if let Some(slot) = preheader_by_header.get_mut(tloop.header) {
            *slot = Some(builder.create_block());
        }
        let mut loop_tas = Vec::with_capacity(tloop.hoisted_tas.len());
        for hta in &tloop.hoisted_tas {
            let ptr_var = builder.declare_var(ptr_ty);
            let len_var = builder.declare_var(types::I32);
            let bce_iv_reg = if hta.bce_exclusive_iv {
                tloop.bce_iv.map(|(idx_reg, _)| idx_reg)
            } else {
                None
            };
            loop_tas.push((hta.reg, hta.ta_tag, ptr_var, len_var, bce_iv_reg));
        }
        hoisted_ta_vars.push(loop_tas);
    }
    let fuel_var = builder.declare_var(types::I64);
    let tmp_f64_a = builder.declare_var(types::F64);
    let tmp_f64_b = builder.declare_var(types::F64);
    let tmp_bool = builder.declare_var(types::I8);
    let tmp_i64 = builder.declare_var(types::I64);
    let fast_iter_regs = collect_fast_iter_regs(proto);
    let fast_iters: Vec<FastIterSlot> = fast_iter_regs
        .into_iter()
        .map(|iter_reg| FastIterSlot {
            iter_reg,
            kind_var: builder.declare_var(types::I8),
            arr_var: builder.declare_var(types::I64),
            idx_var: builder.declare_var(types::I32),
        })
        .collect();

    let argc_max = max_call_argc(&proto.code);
    let args_slot = if argc_max > 0 {
        let size = (argc_max * 8) as u32;
        Some(builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size,
            3,
        )))
    } else {
        None
    };
    let lit_vals_slot = if ir_analysis.object_literal_inits.has_any {
        Some(builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (crate::jit::ir::MAX_FUSED_LITERAL_SLOTS * 8) as u32,
            3,
        )))
    } else {
        None
    };
    builder.switch_to_block(entry_block);
    let ctx_ptr = *builder.block_params(entry_block).first()?;
    // Populate this function's compile-time-constant per-frame identity on the shared JitContext.
    // Skip `proto_id` for standalone unit-test compilations where `caller_proto_id == u32::MAX`.
    if caller_proto_id != u32::MAX {
        let self_proto_id = builder.ins().iconst(types::I32, i64::from(caller_proto_id));
        builder.ins().store(
            MemFlagsData::trusted(),
            self_proto_id,
            ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
    }
    let self_reg_count = builder.ins().iconst(ptr_ty, i64::from(proto.reg_count));
    builder.ins().store(
        MemFlagsData::trusted(),
        self_reg_count,
        ctx_ptr,
        offset_of!(JitContext, reg_count) as i32,
    );
    let helpers_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, helpers) as i32,
    );
    let regs_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, regs_ptr) as i32,
    );

    let sigs = HelperSigs::import_all(builder, ptr_ty, call_conv);
    let undef_const = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let fuel_init = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, fuel) as i32,
    );
    builder.def_var(fuel_var, fuel_init);
    let stop_word_ptr = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted().with_readonly(),
        ctx_ptr,
        offset_of!(JitContext, stop_word_ptr) as i32,
    );
    let arena_base = builder.ins().load(
        ptr_ty,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, arena_base) as i32,
    );
    let arena_mask_i32 = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        ctx_ptr,
        offset_of!(JitContext, arena_mask) as i32,
    );
    let arena_mask = if ptr_ty == types::I32 {
        arena_mask_i32
    } else {
        builder.ins().uextend(ptr_ty, arena_mask_i32)
    };

    let entry_param_regs = proto.param_count as usize + usize::from(proto.has_rest);
    for (r, &maybe_var) in val_vars.iter().enumerate() {
        let Some(var) = maybe_var else {
            continue;
        };
        if osr_entry.is_some() || r < entry_param_regs {
            let val = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                regs_ptr,
                (r * 8) as i32,
            );
            builder.def_var(var, val);
        } else {
            builder.def_var(var, undef_const);
        }
    }

    let start_pc = osr_entry.unwrap_or(0);
    let start_block = preheader_by_header
        .get(start_pc)
        .copied()
        .flatten()
        .or_else(|| blocks.get(start_pc).copied().flatten())?;
    for slot in &fast_iters {
        let z8 = builder.ins().iconst(types::I8, 0);
        let z32 = builder.ins().iconst(types::I32, 0);
        let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
        let is_live = live_at
            .get(start_pc)
            .is_some_and(|m| m.contains(slot.iter_reg as usize));
        if osr_entry.is_some() && is_live {
            let iter_v = if let Some(Some(var)) = val_vars.get(slot.iter_reg as usize) {
                builder.use_var(*var)
            } else {
                builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    regs_ptr,
                    (usize::from(slot.iter_reg) * 8) as i32,
                )
            };
            let intact_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, iteration_intact_ptr) as i32,
            );
            let intact = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), intact_ptr, 0);
            let arr_bit = builder
                .ins()
                .band_imm_s(intact, i64::from(crate::vm::Vm::ITER_INTACT_ARRAY));
            let arr_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_bit, 0);

            let table_check = builder.create_block();
            let hit_blk = builder.create_block();
            let miss_blk = builder.create_block();
            let next_blk = builder.create_block();
            builder
                .ins()
                .brif(arr_intact, table_check, &[], miss_blk, &[]);

            builder.switch_to_block(table_check);
            builder.seal_block(table_check);
            let table_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, fast_array_iters_ptr) as i32,
            );
            let slot_idx_64 = builder
                .ins()
                .band_imm_s(iter_v, (crate::heap::FAST_ARRAY_ITER_SLOTS - 1) as i64);
            let slot_idx_ptr = if ptr_ty == types::I32 {
                builder.ins().ireduce(types::I32, slot_idx_64)
            } else {
                slot_idx_64
            };
            let entry_size = builder.ins().iconst(
                ptr_ty,
                std::mem::size_of::<crate::heap::FastArrayIter>() as i64,
            );
            let entry_off = builder.ins().imul(slot_idx_ptr, entry_size);
            let entry_ptr = builder.ins().iadd(table_ptr, entry_off);
            let slot_iter = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                entry_ptr,
                offset_of!(crate::heap::FastArrayIter, iter_bits) as i32,
            );
            let slot_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, slot_iter, 0);
            let slot_eq = builder.ins().icmp(IntCC::Equal, slot_iter, iter_v);
            let slot_hit = builder.ins().band(slot_nz, slot_eq);
            builder.ins().brif(slot_hit, hit_blk, &[], miss_blk, &[]);

            builder.switch_to_block(hit_blk);
            builder.seal_block(hit_blk);
            let arr_v = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                entry_ptr,
                offset_of!(crate::heap::FastArrayIter, array_bits) as i32,
            );
            let idx_v = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                entry_ptr,
                offset_of!(crate::heap::FastArrayIter, index) as i32,
            );
            let zero_i64 = builder.ins().iconst(types::I64, 0);
            builder.ins().store(
                MemFlagsData::trusted(),
                zero_i64,
                entry_ptr,
                offset_of!(crate::heap::FastArrayIter, iter_bits) as i32,
            );
            let kind_arr = builder
                .ins()
                .iconst(types::I8, i64::from(crate::jit::runtime::FAST_ITER_ARRAY));
            builder.def_var(slot.kind_var, kind_arr);
            builder.def_var(slot.arr_var, arr_v);
            builder.def_var(slot.idx_var, idx_v);
            builder.ins().jump(next_blk, &[]);

            builder.switch_to_block(miss_blk);
            builder.seal_block(miss_blk);
            builder.def_var(slot.kind_var, z8);
            builder.def_var(slot.arr_var, undef);
            builder.def_var(slot.idx_var, z32);
            builder.ins().jump(next_blk, &[]);

            builder.switch_to_block(next_blk);
            builder.seal_block(next_blk);
        } else {
            builder.def_var(slot.kind_var, z8);
            builder.def_var(slot.arr_var, undef);
            builder.def_var(slot.idx_var, z32);
        }
    }
    {
        // Function-entry stop check (handles pure recursion without loops).
        let entry_pc = osr_entry.unwrap_or(0) as u32;
        let word = builder
            .ins()
            .atomic_load(types::I64, MemFlagsData::trusted(), stop_word_ptr);
        let stop_bit = builder.ins().band_imm_u(word, 1);
        let stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
        let stop_blk = builder.create_block();
        builder.set_cold_block(stop_blk);
        builder.ins().brif(stopped, stop_blk, &[], start_block, &[]);
        builder.switch_to_block(stop_blk);
        builder.seal_block(stop_blk);
        let pc_v = builder.ins().iconst(types::I32, i64::from(entry_pc));
        builder
            .ins()
            .jump(fuel_exhausted_block, &[BlockArg::Value(pc_v)]);
    }

    let state = IrState {
        proto,
        caller_proto_id,
        deopt_sites: std::cell::RefCell::new(Vec::new()),
        embedded_proto_ids: std::cell::RefCell::new({
            let mut ids = Vec::new();
            crate::jit::record_embedded_proto_id(&mut ids, caller_proto_id);
            ids
        }),
        used_validity_cells: std::cell::RefCell::new(Vec::new()),
        live_proto_ics_base: main.live_proto_ics_base,
        live_proto_ics_len: main.live_proto_ics_len,
        lookup_callee,
        object_proto_clean,
        ptr_ty,
        ctx_ptr,
        helpers_ptr,
        arena_base,
        arena_mask,
        val_vars,
        i32_vars,
        u32_vars,
        f64_vars,
        active_i32_mask: Cell::new(0),
        active_u32_mask: Cell::new(0),
        active_f64_mask: Cell::new(0),
        local_f64: [const { Cell::new(None) }; 64],
        local_f64_dirty: Cell::new(0),
        local_const_smi: [const { Cell::new(None) }; 64],
        active_mod_i32_mask: Cell::new(0),
        active_mod_u32_mask: Cell::new(0),
        active_mod_f64_mask: Cell::new(0),
        active_no_overflow_inc_mask: Cell::new(0),
        active_loop_range: Cell::new(None),
        active_loop_idx: Cell::new(None),
        proto_ta_fb: proto
            .index_feedback
            .iter()
            .copied()
            .fold(0u16, |acc, b| acc | (b & IDX_FB_ALL_TA)),
        in_loop_pcs: if proto
            .index_feedback
            .iter()
            .any(|&b| (b & IDX_FB_ALL_TA) != 0)
        {
            let mut flags = vec![false; proto.code.len()];
            for (pc, op) in proto.code.iter().enumerate() {
                if let OpCode::LoopBack { target } = *op {
                    let start = (target as usize).min(pc);
                    for flag in flags.iter_mut().take(pc + 1).skip(start) {
                        *flag = true;
                    }
                }
            }
            flags
        } else {
            Vec::new()
        },
        hoisted_ta_vars,
        fast_iters,
        local_ta_cache: std::cell::RefCell::new(Vec::new()),
        shape_facts: std::cell::RefCell::new(std::collections::HashMap::new()),
        block_pred_counts,
        pred_edge_facts: std::cell::RefCell::new(std::collections::HashMap::new()),
        block_starts,
        preheader_by_header,
        wrapping_i32_ops: ir_analysis.wrapping_i32_ops,
        virtual_allocs: ir_analysis.virtual_allocs,
        object_literal_inits: ir_analysis.object_literal_inits,
        virtual_slot_vars,
        scalar_repl_guard,
        string_proto_guard,
        current_deopt_rewind_pc: Cell::new(None),
        boxed_mask,
        live_at,
        sigs,
        has_native_floor,
        has_fuel_limit,
        optimize,
        collect_uninit_call_ic,
        is_large_fn,
        compact_loop_free,
        inline_budget: Cell::new(if optimize {
            256
        } else if is_large_fn {
            0
        } else {
            96
        }),
        tiny_inline_count: Cell::new(0),
        inline_stats: Cell::new(InlineCompileStats::default()),
        args_slot,
        lit_vals_slot,
        fuel_var,
        stop_word_ptr,
        tmp_f64_a,
        tmp_f64_b,
        tmp_bool,
        tmp_i64,
        fuel_exhausted_block,
        bailout_block,
        error_block,
        single_op_exit_block,
        deopt_stubs: std::cell::RefCell::new(std::collections::HashMap::new()),
        error_flush_stubs: std::cell::RefCell::new(std::collections::HashMap::new()),
    };

    // Emit single pre-header type guard block per typed loop.
    for (lidx, tloop) in (if use_mem_regs {
        &[][..]
    } else {
        ir_analysis.typed_loops.as_slice()
    })
    .iter()
    .enumerate()
    {
        let Some(pre_blk) = state
            .preheader_by_header
            .get(tloop.header)
            .copied()
            .flatten()
        else {
            continue;
        };
        let Some(hdr_blk) = blocks.get(tloop.header).copied().flatten() else {
            continue;
        };
        builder.switch_to_block(pre_blk);
        let mut mi = tloop.i32_mask;
        while mi != 0 {
            let r = mi.trailing_zeros() as usize;
            mi &= mi - 1;
            let Some(i32_var) = state.i32_vars.get(r).copied().flatten() else {
                continue;
            };
            if (tloop.guard_i32_mask & (1u64 << r)) != 0
                && let Some(val_var) = state.val_var(r)
            {
                let val = builder.use_var(val_var);
                let is_i = state.is_int(builder, val);
                let ok_blk = builder.create_block();
                let deopt_blk = builder.create_block();
                builder.set_cold_block(deopt_blk);
                builder.ins().brif(is_i, ok_blk, &[], deopt_blk, &[]);
                builder.switch_to_block(deopt_blk);
                state.jump_deopt(builder, tloop.header as u32);
                builder.switch_to_block(ok_blk);
                let iv = builder.ins().ireduce(types::I32, val);
                builder.def_var(i32_var, iv);
            } else {
                let zero_i = builder.ins().iconst(types::I32, 0);
                builder.def_var(i32_var, zero_i);
            }
        }
        let mut mu = tloop.u32_mask;
        while mu != 0 {
            let r = mu.trailing_zeros() as usize;
            mu &= mu - 1;
            let Some(u32_var) = state.u32_vars.get(r).copied().flatten() else {
                continue;
            };
            if (tloop.guard_u32_mask & (1u64 << r)) != 0
                && let Some(val_var) = state.val_var(r)
            {
                let val = builder.use_var(val_var);
                let (deopt_blk, cont_blk) = state.branch_unbox_u32(builder, val, u32_var);
                builder.switch_to_block(deopt_blk);
                state.jump_deopt(builder, tloop.header as u32);
                builder.switch_to_block(cont_blk);
            } else {
                let zero_u = builder.ins().iconst(types::I32, 0);
                builder.def_var(u32_var, zero_u);
            }
        }
        let mut mf = tloop.f64_mask;
        while mf != 0 {
            let r = mf.trailing_zeros() as usize;
            mf &= mf - 1;
            let Some(f64_var) = state.f64_vars.get(r).copied().flatten() else {
                continue;
            };
            if (tloop.guard_f64_mask & (1u64 << r)) != 0
                && let Some(val_var) = state.val_var(r)
            {
                let val = builder.use_var(val_var);
                state.unbox_number_to_var(builder, val, f64_var, tloop.header as u32);
            } else {
                let zero_f = builder.ins().f64const(0.0);
                builder.def_var(f64_var, zero_f);
            }
        }
        if let Some(ta_vars) = state.hoisted_ta_vars.get(lidx) {
            let bce_iv_info = if tloop.hoisted_tas.iter().any(|h| h.bce_exclusive_iv) {
                tloop.bce_iv.and_then(|(idx_reg, bound_reg)| {
                    let idx_var = state.i32_vars.get(idx_reg as usize).copied().flatten()?;
                    let idx_init = builder.use_var(idx_var);
                    let idx_non_neg =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx_init, 0);
                    let (bound_i32, bound_ok) = if (tloop.i32_mask & (1u64 << bound_reg)) != 0
                        && let Some(bound_var) =
                            state.i32_vars.get(bound_reg as usize).copied().flatten()
                    {
                        let b = builder.use_var(bound_var);
                        let non_neg =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, b, 0);
                        (b, non_neg)
                    } else {
                        let bound_v = builder.use_var(state.val_var(bound_reg as usize)?);
                        let is_i = state.is_int(builder, bound_v);
                        let b = builder.ins().ireduce(types::I32, bound_v);
                        let non_neg =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, b, 0);
                        (b, builder.ins().band(is_i, non_neg))
                    };
                    let iv_range_ok = builder.ins().band(idx_non_neg, bound_ok);
                    Some((bound_i32, iv_range_ok))
                })
            } else {
                None
            };
            for (hta, &(_, _, ptr_var, len_var, _)) in tloop.hoisted_tas.iter().zip(ta_vars.iter())
            {
                let Some(val_var) = state.val_var(hta.reg as usize) else {
                    continue;
                };
                let val = builder.use_var(val_var);
                let fail_blk = builder.create_block();
                builder.set_cold_block(fail_blk);
                let next_blk = builder.create_block();
                let (_cell_off, hdr) =
                    emit_arena_kind_hdr(builder, &state, val, TYPED_ARRAY_HANDLE_PREFIX, fail_blk);

                let tag = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let want_tag = builder.ins().iconst(types::I32, i64::from(hta.ta_tag));
                let tag_ok = builder.ins().icmp(IntCC::Equal, tag, want_tag);
                let len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                let max_len = builder.ins().iconst(types::I32, 0x8000_0000u32 as i64);
                let len_ok = builder.ins().icmp(IntCC::UnsignedLessThan, len, max_len);
                let data_ptr = builder
                    .ins()
                    .load(state.ptr_ty, MemFlagsData::trusted(), hdr, 24);
                let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
                let mut ok = builder.ins().band(tag_ok, len_ok);
                ok = builder.ins().band(ok, ptr_ok);
                if hta.has_store {
                    let ta_flags = builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                    let writable = builder
                        .ins()
                        .band_imm_s(ta_flags, i64::from(crate::heap::TA_FLAG_WRITABLE.bits()));
                    let is_writable = builder.ins().icmp_imm_s(IntCC::NotEqual, writable, 0);
                    ok = builder.ins().band(ok, is_writable);
                }
                if hta.bce_exclusive_iv {
                    if let Some((bound_i32, iv_range_ok)) = bce_iv_info {
                        let bound_in_len =
                            builder
                                .ins()
                                .icmp(IntCC::UnsignedLessThanOrEqual, bound_i32, len);
                        let bce_ok = builder.ins().band(iv_range_ok, bound_in_len);
                        ok = builder.ins().band(ok, bce_ok);
                    } else {
                        ok = builder.ins().iconst(types::I8, 0);
                    }
                }
                let ok_blk = builder.create_block();
                builder.ins().brif(ok, ok_blk, &[], fail_blk, &[]);

                builder.switch_to_block(ok_blk);
                builder.def_var(ptr_var, data_ptr);
                builder.def_var(len_var, len);
                builder.ins().jump(next_blk, &[]);

                builder.switch_to_block(fail_blk);
                let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
                let zero_len = builder.ins().iconst(types::I32, 0);
                builder.def_var(ptr_var, zero_ptr);
                builder.def_var(len_var, zero_len);
                builder.ins().jump(next_blk, &[]);

                builder.switch_to_block(next_blk);
            }
        }
        builder.ins().jump(hdr_blk, &[]);
    }

    let mut block_terminated = true;
    let mut active_loop_idx: Option<usize> = None;
    let mut idx = 0usize;
    while idx < proto.code.len() {
        let next_loop_idx = if use_mem_regs {
            None
        } else {
            ir_analysis
                .typed_loops
                .iter()
                .position(|tl| idx >= tl.header && idx <= tl.back_pc)
        };
        if let Some(blk) = blocks.get(idx).copied().flatten() {
            if !block_terminated {
                state.flush_and_clear_local_f64(builder);
                if active_loop_idx.is_some() && active_loop_idx != next_loop_idx {
                    state.box_active_modified_to_val_vars(builder);
                }
                let fall_target = if next_loop_idx != active_loop_idx {
                    state
                        .preheader_by_header
                        .get(idx)
                        .copied()
                        .flatten()
                        .unwrap_or(blk)
                } else {
                    blk
                };
                state.record_edge_facts(fall_target);
                builder.ins().jump(fall_target, &[]);
            }
            state.clear_all_local_f64();
            state.clear_local_ta_cache();
            builder.switch_to_block(blk);
            state.enter_block_facts(idx, blk);
        } else if block_terminated {
            idx += 1;
            continue;
        }
        if next_loop_idx != active_loop_idx {
            active_loop_idx = next_loop_idx;
            state.active_loop_idx.set(active_loop_idx);
            if let Some(li) = active_loop_idx {
                let tl = &ir_analysis.typed_loops[li];
                state.active_i32_mask.set(tl.i32_mask);
                state.active_u32_mask.set(tl.u32_mask);
                state.active_f64_mask.set(tl.f64_mask);
                state.active_mod_i32_mask.set(tl.modified_i32_mask);
                state.active_mod_u32_mask.set(tl.modified_u32_mask);
                state.active_mod_f64_mask.set(tl.modified_f64_mask);
                state
                    .active_no_overflow_inc_mask
                    .set(tl.no_overflow_inc_mask);
                state.active_loop_range.set(Some((tl.header, tl.back_pc)));
            } else {
                state.active_i32_mask.set(0);
                state.active_u32_mask.set(0);
                state.active_f64_mask.set(0);
                state.active_mod_i32_mask.set(0);
                state.active_mod_u32_mask.set(0);
                state.active_mod_f64_mask.set(0);
                state.active_no_overflow_inc_mask.set(0);
                state.active_loop_range.set(None);
            }
        }
        state.current_deopt_rewind_pc.set(
            state
                .virtual_allocs
                .deopt_rewind_pc
                .get(idx)
                .copied()
                .flatten()
                .or_else(|| {
                    state
                        .object_literal_inits
                        .deopt_rewind_pc
                        .get(idx)
                        .copied()
                        .flatten()
                }),
        );
        if let Some(fusion) = state.wrapping_i32_ops.get(idx).copied().flatten() {
            block_terminated = emit_wrapping_fusion(builder, &state, idx as u32, fusion)?;
            idx = fusion.end_pc;
            continue;
        }
        if let Some(alloc_id) = state.virtual_allocs.alloc_at.get(idx).copied().flatten() {
            block_terminated = emit_virtual_alloc(builder, &state, idx as u32, alloc_id)?;
            idx += 1;
            continue;
        }
        if let Some(access) = state.virtual_allocs.access_at.get(idx).copied().flatten() {
            block_terminated = emit_virtual_access(builder, &state, idx as u32, access)?;
            idx += 1;
            continue;
        }
        if state
            .virtual_allocs
            .skip_at
            .get(idx)
            .copied()
            .unwrap_or(false)
        {
            block_terminated = false;
            idx += 1;
            continue;
        }
        if let Some(action) = state
            .object_literal_inits
            .action_at
            .get(idx)
            .copied()
            .flatten()
        {
            block_terminated =
                emit_object_literal_init_action(builder, &state, idx as u32, action)?;
            idx += 1;
            continue;
        }
        if state
            .virtual_allocs
            .deopt_rewind_pc
            .get(idx)
            .copied()
            .flatten()
            .is_none()
            && idx + 1 < proto.code.len()
            && blocks.get(idx + 1).copied().flatten().is_none()
            && let OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc: 2,
                call_ic_idx,
            } = proto.code[idx]
            && let OpCode::GetPropIc {
                dst: len_dst,
                obj: prop_obj,
                name_idx,
                ic_idx,
            } = proto.code[idx + 1]
            && prop_obj == dst
            && matches!(
                proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target),
                Some(crate::ic::CallTarget::NativeBuiltin {
                    id: crate::ic::BuiltinId::StringSlice,
                })
            )
            && matches!(
                proto.constants.get(name_idx as usize),
                Some(Constant::String(s)) if s.as_ref() == "length"
            )
            && dst < 64
            && !state.boxed_mask.get(dst as usize).copied().unwrap_or(false)
            && !state
                .boxed_mask
                .get(len_dst as usize)
                .copied()
                .unwrap_or(false)
            && (dst == len_dst || !state.live_mask((idx + 2) as u32).contains(dst as usize))
        {
            block_terminated = emit_fused_string_slice_length(
                builder,
                &state,
                idx as u32,
                dst,
                this_reg,
                callee,
                base,
                call_ic_idx,
                len_dst,
                name_idx,
                ic_idx,
            )?;
            idx += 2;
            continue;
        }
        if state
            .virtual_allocs
            .deopt_rewind_pc
            .get(idx)
            .copied()
            .flatten()
            .is_none()
            && idx + 3 < proto.code.len()
            && blocks.get(idx + 1).copied().flatten().is_none()
            && blocks.get(idx + 2).copied().flatten().is_none()
            && blocks.get(idx + 3).copied().flatten().is_none()
            && let OpCode::CallMethod {
                dst,
                this_reg,
                callee,
                base,
                argc: 1,
                call_ic_idx,
            } = proto.code[idx]
            && let OpCode::GetPropIc {
                dst: cc_callee,
                obj: prop_obj,
                name_idx,
                ic_idx,
            } = proto.code[idx + 1]
            && let OpCode::LoadSmi {
                dst: cc_arg,
                val: 0,
            } = proto.code[idx + 2]
            && let OpCode::CallMethod {
                dst: cc_dst,
                this_reg: cc_this,
                callee: cc_callee2,
                base: cc_base,
                argc: 1,
                call_ic_idx: cc_call_ic_idx,
            } = proto.code[idx + 3]
            && prop_obj == dst
            && cc_this == dst
            && cc_callee2 == cc_callee
            && cc_base == cc_arg
            && matches!(
                proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target),
                Some(crate::ic::CallTarget::NativeBuiltin {
                    id: crate::ic::BuiltinId::StringCharAt,
                })
            )
            && matches!(
                proto
                    .call_ics
                    .get(cc_call_ic_idx as usize)
                    .map(|ic| ic.target),
                Some(crate::ic::CallTarget::NativeBuiltin {
                    id: crate::ic::BuiltinId::StringCharCodeAt,
                })
            )
            && matches!(
                proto.constants.get(name_idx as usize),
                Some(Constant::String(s)) if s.as_ref() == "charCodeAt"
            )
            && dst < 64
            && cc_callee < 64
            && cc_arg < 64
            && cc_dst < 64
            && !state.boxed_mask.get(dst as usize).copied().unwrap_or(false)
            && !state
                .boxed_mask
                .get(cc_callee as usize)
                .copied()
                .unwrap_or(false)
            && !state
                .boxed_mask
                .get(cc_arg as usize)
                .copied()
                .unwrap_or(false)
            && !state
                .boxed_mask
                .get(cc_dst as usize)
                .copied()
                .unwrap_or(false)
            && {
                let live_after = state.live_mask((idx + 4) as u32);
                (dst == cc_dst || !live_after.contains(dst as usize))
                    && (cc_callee == cc_dst || !live_after.contains(cc_callee as usize))
                    && (cc_arg == cc_dst || !live_after.contains(cc_arg as usize))
            }
        {
            block_terminated = emit_fused_string_char_at_char_code_at(
                builder,
                &state,
                idx as u32,
                dst,
                this_reg,
                callee,
                base,
                call_ic_idx,
                cc_callee,
                name_idx,
                ic_idx,
                cc_arg,
                cc_dst,
                cc_call_ic_idx,
            )?;
            idx += 4;
            continue;
        }
        if state
            .virtual_allocs
            .deopt_rewind_pc
            .get(idx)
            .copied()
            .flatten()
            .is_none()
            && idx + 1 < proto.code.len()
            && blocks.get(idx + 1).copied().flatten().is_none()
            && let Some((dst, a, b, icc, fcc)) = num_cmp_parts(proto.code[idx])
            && let Some((cond, target, jump_on_true)) = branch_parts(proto.code[idx + 1])
            && cond == dst
            && dst < 64
            && !state.boxed_mask.get(dst as usize).copied().unwrap_or(false)
            && !state.live_mask((idx + 2) as u32).contains(dst as usize)
            && !state.live_mask(target).contains(dst as usize)
        {
            state.flush_and_clear_local_f64(builder);
            let next_block = blocks.get(idx + 2).copied().flatten();
            block_terminated = emit_fused_num_cmp_branch(
                builder,
                &state,
                idx as u32,
                &blocks,
                next_block,
                a,
                b,
                icc,
                fcc,
                target,
                jump_on_true,
            )?;
            idx += 2;
            continue;
        }
        if state
            .virtual_allocs
            .deopt_rewind_pc
            .get(idx)
            .copied()
            .flatten()
            .is_none()
            && idx + 2 < proto.code.len()
            && blocks.get(idx + 1).copied().flatten().is_none()
            && blocks.get(idx + 2).copied().flatten().is_none()
            && let Some((src, lit_idx, cmp_dst, negate, t_reg, c_reg)) =
                match_typeof_eq_const_str(proto.code[idx], proto.code[idx + 1], proto.code[idx + 2])
            && let Some(Constant::String(lit)) = proto.constants.get(usize::from(lit_idx))
            && {
                let live_after = state.live_mask((idx + 3) as u32);
                (t_reg == cmp_dst || t_reg >= 64 || !live_after.contains(t_reg as usize))
                    && (c_reg == cmp_dst || c_reg >= 64 || !live_after.contains(c_reg as usize))
            }
        {
            block_terminated =
                emit_typeof_eq_literal(builder, &state, idx as u32, cmp_dst, src, lit, negate)?;
            idx += 3;
            continue;
        }
        let op = proto.code[idx];
        let next_block = blocks.get(idx + 1).copied().flatten();
        block_terminated = emit_op(builder, &state, idx as u32, op, &blocks, next_block)?;
        idx += 1;
    }

    state.current_deopt_rewind_pc.set(None);
    if !block_terminated {
        state.jump_deopt(builder, proto.code.len() as u32);
    }

    builder.switch_to_block(fuel_exhausted_block);
    let fuel_pc = *builder.block_params(fuel_exhausted_block).first()?;
    state.flush_exit_state(builder);
    state.store_resume_pc(builder, fuel_pc);
    let fuel_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
    builder.ins().return_(&[fuel_code]);

    builder.switch_to_block(bailout_block);
    let bail_pc = *builder.block_params(bailout_block).first()?;
    state.flush_exit_state(builder);
    state.store_resume_pc(builder, bail_pc);
    let bail_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
    builder.ins().return_(&[bail_code]);

    builder.switch_to_block(error_block);
    let err_pc = *builder.block_params(error_block).first()?;
    state.flush_exit_state(builder);
    state.store_resume_pc(builder, err_pc);
    let err_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_ERROR));
    builder.ins().return_(&[err_code]);

    builder.switch_to_block(single_op_exit_block);
    let so_status = *builder.block_params(single_op_exit_block).first()?;
    let so_pc = *builder.block_params(single_op_exit_block).get(1)?;
    let is_bail = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, so_status, i64::from(SINGLE_OP_BAILOUT));
    let so_bail_bb = builder.create_block();
    let so_not_bail_bb = builder.create_block();
    builder.set_cold_block(so_bail_bb);
    builder.set_cold_block(so_not_bail_bb);
    builder
        .ins()
        .brif(is_bail, so_bail_bb, &[], so_not_bail_bb, &[]);

    builder.switch_to_block(so_bail_bb);
    let rpc = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, resume_pc) as i32,
    );
    builder.ins().jump(bailout_block, &[BlockArg::Value(rpc)]);

    builder.switch_to_block(so_not_bail_bb);
    let is_ret = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, so_status, i64::from(SINGLE_OP_RETURN));
    let so_ret_bb = builder.create_block();
    builder.set_cold_block(so_ret_bb);
    builder.ins().brif(
        is_ret,
        so_ret_bb,
        &[],
        error_block,
        &[BlockArg::Value(so_pc)],
    );

    builder.switch_to_block(so_ret_bb);
    state.flush_exit_state(builder);
    let ok_code = builder
        .ins()
        .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
    builder.ins().return_(&[ok_code]);

    Some((
        state.deopt_sites.into_inner(),
        state.embedded_proto_ids.into_inner(),
        state.used_validity_cells.into_inner(),
        state.inline_stats.into_inner(),
    ))
}

fn emit_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: OpCode,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
) -> Option<bool> {
    if matches!(
        op,
        OpCode::Jump { .. }
            | OpCode::JumpIfFalse { .. }
            | OpCode::JumpIfTrue { .. }
            | OpCode::JumpIfNullish { .. }
            | OpCode::JumpIfUndef { .. }
            | OpCode::LoopBack { .. }
            | OpCode::IteratorNext { .. }
            | OpCode::Throw { .. }
            | OpCode::ThrowTypeError { .. }
            | OpCode::PushTry { .. }
            | OpCode::PopTry
            | OpCode::EndFinally { .. }
            | OpCode::Return { .. }
    ) {
        state.flush_and_clear_local_f64(builder);
    }
    let result = match op {
        OpCode::Nop => Some(false),
        OpCode::LoadConst { dst, idx } => emit_load_const(builder, state, pc, dst, idx),
        OpCode::LoadSmi { dst, val } => {
            if let Some(i32_var) = state.active_i32_var(dst) {
                let iv = builder.ins().iconst(types::I32, i64::from(val));
                builder.def_var(i32_var, iv);
            } else if let Some(u32_var) = state.active_u32_var(dst) {
                if val >= 0 {
                    let uv = builder.ins().iconst(types::I32, i64::from(val));
                    builder.def_var(u32_var, uv);
                } else {
                    let bits = builder
                        .ins()
                        .iconst(types::I64, JsValue::from_int(val).to_bits() as i64);
                    state.deopt_with_result(builder, dst, bits, pc + 1);
                    return Some(true);
                }
            } else {
                let bits = builder
                    .ins()
                    .iconst(types::I64, JsValue::from_int(val).to_bits() as i64);
                state.write_reg(builder, dst, bits, pc)?;
            }
            state.set_local_const_smi(dst, val);
            return Some(false);
        }
        OpCode::LoadBool { dst, val } => {
            let bits = builder
                .ins()
                .iconst(types::I64, JsValue::from_bool(val).to_bits() as i64);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadUndef { dst } => {
            let bits = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadNull { dst } => {
            let bits = builder.ins().iconst(types::I64, TAG_NULL);
            state.write_reg(builder, dst, bits, pc)?;
            Some(false)
        }
        OpCode::LoadThis { dst } => emit_load_this(builder, state, pc, dst),
        OpCode::NewObject { dst } => {
            if state.compact_loop_free {
                state.emit_flush_regs(builder, state.live_mask(pc));
                let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, new_object));
                let inst =
                    builder
                        .ins()
                        .call_indirect(state.sigs.new_object, fn_ptr, &[state.ctx_ptr]);
                let res = *builder.inst_results(inst).first()?;
                state.reload_fast_meta(builder);
                state.check_helper_error_flushed(builder, pc + 1);
                state.write_reg(builder, dst, res, pc + 1)?;
                Some(false)
            } else {
                runtime_ops::emit_new_object(builder, state, pc, dst)
            }
        }
        OpCode::NewArray { dst, start, count } => {
            emit_new_array(builder, state, pc, dst, start, count)
        }
        OpCode::Move { dst, src } => {
            if let Some(dst_f64) = state.active_f64_var(dst) {
                if let Some(src_f64) = state.active_f64_var(src) {
                    let fv = builder.use_var(src_f64);
                    builder.def_var(dst_f64, fv);
                } else if let Some(fv) = state.get_local_f64(src) {
                    builder.def_var(dst_f64, fv);
                } else if let Some(src_i32) = state.active_i32_var(src) {
                    let iv = builder.use_var(src_i32);
                    let fv = builder.ins().fcvt_from_sint(types::F64, iv);
                    builder.def_var(dst_f64, fv);
                } else if let Some(src_u32) = state.active_u32_var(src) {
                    let uv = builder.use_var(src_u32);
                    let fv = builder.ins().fcvt_from_uint(types::F64, uv);
                    builder.def_var(dst_f64, fv);
                } else {
                    let v = state.read_reg(builder, src, pc)?;
                    state.unbox_number_to_var(builder, v, dst_f64, pc);
                }
            } else if let Some(dst_i32) = state.active_i32_var(dst) {
                if let Some(src_i32) = state.active_i32_var(src) {
                    let iv = builder.use_var(src_i32);
                    builder.def_var(dst_i32, iv);
                } else if let Some(src_u32) = state.active_u32_var(src) {
                    let uv = builder.use_var(src_u32);
                    let fits = builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, uv, 0);
                    let ok_blk = builder.create_block();
                    let deopt_here = builder.create_block();
                    builder.set_cold_block(deopt_here);
                    builder.ins().brif(fits, ok_blk, &[], deopt_here, &[]);
                    builder.switch_to_block(deopt_here);
                    state.jump_deopt(builder, pc);
                    builder.switch_to_block(ok_blk);
                    builder.def_var(dst_i32, uv);
                } else {
                    let v = state.read_reg(builder, src, pc)?;
                    let iv = state.unbox_to_i32_or_deopt(builder, v, pc);
                    builder.def_var(dst_i32, iv);
                }
            } else if let Some(dst_u32) = state.active_u32_var(dst) {
                if let Some(src_u32) = state.active_u32_var(src) {
                    let uv = builder.use_var(src_u32);
                    builder.def_var(dst_u32, uv);
                } else if let Some(src_i32) = state.active_i32_var(src) {
                    let iv = builder.use_var(src_i32);
                    let non_neg = builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, iv, 0);
                    let ok_blk = builder.create_block();
                    let deopt_here = builder.create_block();
                    builder.set_cold_block(deopt_here);
                    builder.ins().brif(non_neg, ok_blk, &[], deopt_here, &[]);
                    builder.switch_to_block(deopt_here);
                    state.jump_deopt(builder, pc);
                    builder.switch_to_block(ok_blk);
                    builder.def_var(dst_u32, iv);
                } else {
                    let v = state.read_reg(builder, src, pc)?;
                    let (deopt_here, cont) = state.branch_unbox_u32(builder, v, dst_u32);
                    builder.switch_to_block(deopt_here);
                    state.jump_deopt(builder, pc);
                    builder.switch_to_block(cont);
                }
            } else if let Some(fv) = state.get_local_f64(src)
                && state.val_var(src as usize).is_some()
                && state.val_var(dst as usize).is_some()
                && (dst as usize) < 64
                && !state.boxed_mask.get(dst as usize).copied().unwrap_or(true)
            {
                state.set_local_f64(dst, fv);
            } else {
                let v = state.read_reg(builder, src, pc)?;
                state.write_reg(builder, dst, v, pc)?;
            }
            Some(false)
        }
        OpCode::GetGlobal { dst, name_idx } => emit_get_global(builder, state, pc, dst, name_idx),
        OpCode::SetGlobal { name_idx, src } => emit_set_global(builder, state, pc, name_idx, src),
        OpCode::LoadCtx { dst, depth, slot } => {
            emit_load_ctx(builder, state, pc, dst, depth, slot, false)
        }
        OpCode::StoreCtx { depth, slot, src } => {
            emit_store_ctx(builder, state, pc, depth, slot, src, false)
        }
        OpCode::LoadCtxChecked {
            dst, depth, slot, ..
        } => emit_load_ctx(builder, state, pc, dst, depth, slot, true),
        OpCode::StoreCtxChecked {
            depth, slot, src, ..
        } => emit_store_ctx(builder, state, pc, depth, slot, src, true),
        OpCode::GetPropIc {
            dst,
            obj,
            name_idx,
            ic_idx,
        } => emit_get_prop(builder, state, pc, dst, obj, name_idx, ic_idx),
        OpCode::GetSuperPropIc {
            dst,
            home,
            key_idx,
            receiver,
            ic_idx,
        } => emit_get_super_prop_ic(builder, state, pc, dst, home, key_idx, receiver, ic_idx),
        OpCode::SetPropIc {
            obj,
            name_idx,
            val,
            ic_idx,
        } => emit_set_prop(builder, state, pc, obj, name_idx, val, ic_idx, false),
        OpCode::DefineOwnPropIc {
            obj,
            name_idx,
            val,
            ic_idx,
        } => emit_set_prop(builder, state, pc, obj, name_idx, val, ic_idx, true),
        OpCode::GetIndex { dst, obj, key } => emit_get_index(builder, state, pc, dst, obj, key),
        OpCode::SetIndex { obj, key, val } => emit_set_index(builder, state, pc, obj, key, val),
        OpCode::DefineOwnIndex { obj, key, val } => {
            emit_define_own_index(builder, state, pc, obj, key, val)
        }
        OpCode::Call {
            dst,
            callee,
            base,
            argc,
            call_ic_idx,
        } => emit_call(
            builder,
            state,
            pc,
            dst,
            None,
            callee,
            base,
            argc,
            call_ic_idx,
        ),
        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
            call_ic_idx,
        } => emit_call(
            builder,
            state,
            pc,
            dst,
            Some(this_reg),
            callee,
            base,
            argc,
            call_ic_idx,
        ),
        OpCode::IncLocal { dst } => emit_inc_local(builder, state, pc, dst),
        OpCode::DecLocal { dst } => emit_dec_local(builder, state, pc, dst),
        OpCode::ToNumeric { dst, src } => emit_to_numeric(builder, state, pc, dst, src),
        OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
            emit_arith(builder, state, pc, dst, a, b, ArithKind::Add)
        }
        OpCode::Sub { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Sub),
        OpCode::Mul { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Mul),
        OpCode::Div { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Div),
        OpCode::Mod { dst, a, b } => emit_arith(builder, state, pc, dst, a, b, ArithKind::Mod),
        OpCode::BitAnd { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::And),
        OpCode::BitOr { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::Or),
        OpCode::BitXor { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::Xor),
        OpCode::Shl { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::Shl),
        OpCode::Shr { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::Shr),
        OpCode::UShr { dst, a, b } => emit_bitwise(builder, state, pc, dst, a, b, BitOp::UShr),
        OpCode::Neg { dst, src } => emit_neg(builder, state, pc, dst, src),
        OpCode::Pos { dst, src } => emit_pos(builder, state, pc, dst, src),
        OpCode::Not { dst, src } => emit_not(builder, state, pc, dst, src),
        OpCode::BitNot { dst, src } => emit_bit_not(builder, state, pc, dst, src),
        OpCode::Typeof { dst, src } => emit_typeof(builder, state, pc, dst, src),
        OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedLessThan,
            FloatCC::LessThan,
        ),
        OpCode::LtEq { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedLessThanOrEqual,
            FloatCC::LessThanOrEqual,
        ),
        OpCode::Gt { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedGreaterThan,
            FloatCC::GreaterThan,
        ),
        OpCode::GtEq { dst, a, b } => emit_num_cmp(
            builder,
            state,
            pc,
            dst,
            a,
            b,
            IntCC::SignedGreaterThanOrEqual,
            FloatCC::GreaterThanOrEqual,
        ),
        OpCode::StrictEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, false, true),
        OpCode::StrictNe { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, true, true),
        OpCode::EqEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, false, false),
        OpCode::BangEq { dst, a, b } => emit_eq(builder, state, pc, dst, a, b, true, false),
        OpCode::Jump { target } => {
            let target_usize = target as usize;
            let active = state.active_loop_range.get();
            let exits_loop = active.is_some_and(|(h, b)| target_usize < h || target_usize > b);
            if exits_loop {
                state.box_active_modified_to_val_vars(builder);
            }
            let blk = if exits_loop || active.is_none() {
                state
                    .preheader_by_header
                    .get(target_usize)
                    .copied()
                    .flatten()
                    .or_else(|| blocks.get(target_usize).copied().flatten())?
            } else {
                blocks.get(target_usize).copied().flatten()?
            };
            state.record_edge_facts(blk);
            builder.ins().jump(blk, &[]);
            Some(true)
        }
        OpCode::LoopBack { target } => emit_loop_back(builder, state, pc, blocks, target),
        OpCode::JumpIfFalse { cond, target } => {
            emit_branch(builder, state, pc, blocks, next_block, cond, target, false)
        }
        OpCode::JumpIfTrue { cond, target } => {
            emit_branch(builder, state, pc, blocks, next_block, cond, target, true)
        }
        OpCode::JumpIfNullish { val, target } => {
            emit_branch_nullish(builder, state, pc, blocks, next_block, val, target)
        }
        OpCode::JumpIfUndef { val, target } => {
            emit_branch_undef(builder, state, pc, blocks, next_block, val, target)
        }
        OpCode::Return { src } => {
            let val = state.read_reg(builder, src, pc)?;
            if !state.proto.is_arrow
                && (state.proto.call_flags & crate::bytecode::CALL_FLAG_USES_SUPER_CALL) != 0
            {
                let is_override = emit_is_ctor_object_override(builder, val);
                let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
                let this_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, this_bits) as i32,
                );
                let this_init = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, this_bits, TAG_EMPTY);
                let undef_ok = builder.ins().band(is_undef, this_init);
                let ret_ok = builder.ins().bor(is_override, undef_ok);
                let bad_blk = builder.create_block();
                builder.set_cold_block(bad_blk);
                let ok_blk = builder.create_block();
                builder.ins().brif(ret_ok, ok_blk, &[], bad_blk, &[]);
                builder.switch_to_block(bad_blk);
                builder.seal_block(bad_blk);
                state.emit_flush_regs(builder, state.live_mask(pc));
                state.flush_fuel(builder);
                let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
                builder
                    .ins()
                    .jump(state.bailout_block, &[BlockArg::Value(pc_v)]);
                builder.switch_to_block(ok_blk);
                builder.seal_block(ok_blk);
            }
            state.flush_exit_state(builder);
            builder.ins().store(
                MemFlagsData::trusted(),
                val,
                state.ctx_ptr,
                offset_of!(JitContext, out_bits) as i32,
            );
            let status = builder
                .ins()
                .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
            builder.ins().return_(&[status]);
            Some(true)
        }
        OpCode::Instanceof { .. }
        | OpCode::GetPrivate { .. }
        | OpCode::SetPrivate { .. }
        | OpCode::HasPrivate { .. }
        | OpCode::InitPrivate { .. }
        | OpCode::New { .. }
        | OpCode::GetIterator { .. }
        | OpCode::IteratorNext { .. }
        | OpCode::ArrayPush { .. }
        | OpCode::ArraySpread { .. }
        | OpCode::ObjectSpread { .. }
        | OpCode::ObjectRest { .. }
        | OpCode::ArraySlice { .. }
        | OpCode::ToString { .. }
        | OpCode::ConcatN { .. }
        | OpCode::DeleteProp { .. }
        | OpCode::In { .. }
        | OpCode::Pow { .. }
        | OpCode::Throw { .. }
        | OpCode::ThrowTypeError { .. }
        | OpCode::ObjectKeys { .. }
        | OpCode::ForInHasKey { .. }
        | OpCode::NewRegExp { .. }
        | OpCode::CallSpread { .. }
        | OpCode::DirectCallSpread { .. }
        | OpCode::CallMethodSpread { .. }
        | OpCode::NewSpread { .. } => runtime_ops::emit(builder, state, pc, op, blocks),
        OpCode::DirectCall { dst, .. } | OpCode::GetTemplateObject { dst, .. } => {
            emit_single_op_fallback(builder, state, pc, Some(dst))
        }
        OpCode::GetArgCount { dst } => {
            let argc_32 = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, cur_argc) as i32,
            );
            let boxed = state.box_i32(builder, argc_32);
            state.write_reg(builder, dst, boxed, pc + 1)?;
            Some(false)
        }
        OpCode::GetArgIndex { dst, idx } => {
            let idx_v = state.read_reg(builder, idx, pc)?;
            let mask = builder.ins().iconst(types::I64, TAG_MASK);
            let masked = builder.ins().band(idx_v, mask);
            let is_int = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
            let int_blk = builder.create_block();
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let in_bounds_blk = builder.create_block();
            let done_blk = builder.create_block();
            builder.ins().brif(is_int, int_blk, &[], slow_blk, &[]);

            builder.switch_to_block(int_blk);
            let idx_i32 = builder.ins().ireduce(types::I32, idx_v);
            let cur_argc = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, cur_argc) as i32,
            );
            let in_bounds = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, idx_i32, cur_argc);
            builder
                .ins()
                .brif(in_bounds, in_bounds_blk, &[], slow_blk, &[]);

            builder.switch_to_block(in_bounds_blk);
            let rs_base = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, reg_stack_base_ptr) as i32,
            );
            let args_base = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, cur_args_base) as i32,
            );
            let idx_ptr = if state.ptr_ty == types::I32 {
                idx_i32
            } else {
                builder.ins().uextend(state.ptr_ty, idx_i32)
            };
            let slot_idx = builder.ins().iadd(args_base, idx_ptr);
            let slot_off = builder.ins().ishl_imm_s(slot_idx, 3);
            let slot_addr = builder.ins().iadd(rs_base, slot_off);
            let arg_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot_addr, 0);
            builder.def_var(state.tmp_i64, arg_val);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(slow_blk);
            emit_single_op_fallback(builder, state, pc, Some(dst))?;
            let fb_val = state.read_reg(builder, dst, pc)?;
            builder.def_var(state.tmp_i64, fb_val);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            let res_v = builder.use_var(state.tmp_i64);
            state.write_reg(builder, dst, res_v, pc + 1)?;
            Some(false)
        }
        OpCode::CallApplyArgs {
            dst,
            callee,
            this_arg,
            call_ic_idx,
        } => {
            let callee_v = state.read_reg(builder, callee, pc)?;
            let this_v = state.read_reg(builder, this_arg, pc)?;
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let done_blk = builder.create_block();

            // Guard Function.prototype.apply is intact.
            let fn_apply_bits = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, fn_apply_bits) as i32,
            );
            let apply_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_apply_bits, 0);
            let check_fn_blk = builder.create_block();
            builder
                .ins()
                .brif(apply_intact, check_fn_blk, &[], slow_blk, &[]);

            builder.switch_to_block(check_fn_blk);
            let (_fn_off, fn_hdr) =
                emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
            // Default [[Prototype]] (word 1 low half == 0) and no own props (word 2 high half == 0).
            let fn_proto_h = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, 8);
            let fn_props_h = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                fn_hdr,
                FN_PROTOTYPE_OFFSET + 4,
            );
            let no_proto_override = builder.ins().icmp_imm_s(IntCC::Equal, fn_proto_h, 0);
            let no_own_props = builder.ins().icmp_imm_s(IntCC::Equal, fn_props_h, 0);
            let clean_apply = builder.ins().band(no_proto_override, no_own_props);
            let fast_blk = builder.create_block();
            builder
                .ins()
                .brif(clean_apply, fast_blk, &[], slow_blk, &[]);

            builder.switch_to_block(fast_blk);
            let rs_base = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, reg_stack_base_ptr) as i32,
            );
            let args_base = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, cur_args_base) as i32,
            );
            let cur_argc = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, cur_argc) as i32,
            );
            let args_off = builder.ins().ishl_imm_s(args_base, 3);
            let src_args_ptr = builder.ins().iadd(rs_base, args_off);
            emit_direct_call_sequence_ext(
                builder,
                state,
                pc,
                callee_v,
                this_v,
                &[],
                Some((src_args_ptr, cur_argc)),
                None,
                false,
                false,
                false,
                slow_blk,
                done_blk,
            )?;

            builder.switch_to_block(slow_blk);
            state.emit_flush_regs(builder, state.live_mask(pc));
            let helper_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call_apply_args));
            let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
            let call_inst = builder.ins().call_indirect(
                state.sigs.call_apply_args,
                helper_fn,
                &[state.ctx_ptr, callee_v, this_v, ic_v],
            );
            let slow_res = *builder.inst_results(call_inst).first()?;
            state.reload_fast_meta(builder);
            state.check_helper_error(builder, pc);
            builder.def_var(state.tmp_i64, slow_res);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            let res_v = builder.use_var(state.tmp_i64);
            state.write_reg(builder, dst, res_v, pc + 1)?;
            Some(false)
        }
        OpCode::MakeClosure {
            dst,
            proto_id: child_id,
        } => {
            if state.compact_loop_free {
                state.emit_flush_regs(builder, state.live_mask(pc));
                let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, make_closure));
                let id_v = builder.ins().iconst(types::I32, i64::from(child_id));
                let inst = builder.ins().call_indirect(
                    state.sigs.make_closure,
                    fn_ptr,
                    &[state.ctx_ptr, id_v],
                );
                let res = *builder.inst_results(inst).first()?;
                state.reload_fast_meta(builder);
                state.check_helper_error_flushed(builder, pc + 1);
                state.write_reg(builder, dst, res, pc + 1)?;
                Some(false)
            } else {
                runtime_ops::emit_make_closure(builder, state, pc, dst, child_id)
            }
        }
        OpCode::LoadNewTarget { dst } => {
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, load_new_target));
            let inst =
                builder
                    .ins()
                    .call_indirect(state.sigs.load_new_target, fn_ptr, &[state.ctx_ptr]);
            let res = *builder.inst_results(inst).first()?;
            state.write_reg(builder, dst, res, pc + 1)?;
            Some(false)
        }
        OpCode::PushContext { slots } => {
            emit_context_op(builder, state, pc, CONTEXT_OP_PUSH, slots)
        }
        OpCode::PopContext => emit_context_op(builder, state, pc, CONTEXT_OP_POP, 0),
        OpCode::CopyContext => emit_context_op(builder, state, pc, CONTEXT_OP_COPY, 0),
        OpCode::AttachMethod { .. }
        | OpCode::AttachMethodKey { .. }
        | OpCode::AttachAccessor { .. }
        | OpCode::AttachAccessorKey { .. }
        | OpCode::InheritClass { .. } => emit_single_op_fallback(builder, state, pc, None),
        OpCode::BindSuperThis { src } => emit_bind_super_this(builder, state, pc, src),
        OpCode::GetSuperBase { dst, .. }
        | OpCode::GetSuperProp { dst, .. }
        | OpCode::SetSuperProp { dst, .. } => {
            emit_single_op_fallback(builder, state, pc, Some(dst))
        }
        OpCode::SuperCall {
            dst,
            this_reg: _,
            callee: _,
            base,
            argc,
        } => runtime_ops::emit_super_call(builder, state, pc, dst, base, argc),
        OpCode::SuperCallSpread { dst, .. } => {
            emit_single_op_fallback(builder, state, pc, Some(dst))
        }
        OpCode::PushTry { .. } | OpCode::PopTry => runtime_ops::emit_try_op(builder, state, op),
        OpCode::EndFinally { .. } => {
            let frame_idx_v = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, frame_idx) as i32,
            );
            let is_shadow = builder.ins().icmp_imm_s(IntCC::Equal, frame_idx_v, -1);
            let shadow_bb = builder.create_block();
            let real_bb = builder.create_block();
            builder.ins().brif(is_shadow, shadow_bb, &[], real_bb, &[]);
            builder.switch_to_block(shadow_bb);
            builder.seal_block(shadow_bb);
            state.jump_deopt(builder, pc);
            builder.switch_to_block(real_bb);
            builder.seal_block(real_bb);
            emit_single_op_fallback(builder, state, pc, None)
        }
        OpCode::PrepareIndexKey { obj, key } => {
            if state.find_active_hoisted_ta(obj).is_some()
                && (state.active_i32_var(key).is_some()
                    || state.active_u32_var(key).is_some()
                    || state.active_f64_var(key).is_some())
            {
                return Some(false);
            }
            let obj_val = state.read_reg(builder, obj, pc)?;
            let is_null = builder.ins().icmp_imm_s(IntCC::Equal, obj_val, TAG_NULL);
            let is_undef = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, obj_val, TAG_UNDEFINED);
            let obj_nullish = builder.ins().bor(is_null, is_undef);
            let check_key_bb = builder.create_block();
            let check_kind_bb = builder.create_block();
            let slow_bb = builder.create_block();
            builder.set_cold_block(slow_bb);
            let done_bb = builder.create_block();
            builder
                .ins()
                .brif(obj_nullish, slow_bb, &[], check_key_bb, &[]);

            builder.switch_to_block(check_key_bb);
            builder.seal_block(check_key_bb);
            let key_val = state.read_reg(builder, key, pc)?;
            let key_tag = builder.ins().band_imm_s(key_val, TAG_PREFIX_MASK);
            let is_handle = builder.ins().icmp_imm_s(IntCC::Equal, key_tag, TAG_HANDLE);
            builder
                .ins()
                .brif(is_handle, check_kind_bb, &[], done_bb, &[]);

            builder.switch_to_block(check_kind_bb);
            builder.seal_block(check_kind_bb);
            let key_prefix = builder.ins().ushr_imm_u(key_val, 32);
            let is_str = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, key_prefix, STRING_HANDLE_PREFIX);
            let is_bigint =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, key_prefix, BIGINT_HANDLE_PREFIX);
            let sym_prefix = 0xfffd_0000_u32 as i64 | (crate::value::HeapKind::Symbol as u8 as i64);
            let is_sym = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, key_prefix, sym_prefix);
            let safe_str_or_bi = builder.ins().bor(is_str, is_bigint);
            let safe_key = builder.ins().bor(safe_str_or_bi, is_sym);
            builder.ins().brif(safe_key, done_bb, &[], slow_bb, &[]);

            builder.switch_to_block(slow_bb);
            builder.seal_block(slow_bb);
            let _ = emit_single_op_fallback(builder, state, pc, Some(key))?;
            builder.ins().jump(done_bb, &[]);

            builder.switch_to_block(done_bb);
            builder.seal_block(done_bb);
            Some(false)
        }
        _ => None,
    };
    if !matches!(op, OpCode::LoadSmi { .. }) {
        let mut uses = RegSet::new(64);
        let mut defs = RegSet::new(64);
        op_use_def(op, &EMPTY_REG_SET, &mut uses, &mut defs);
        let mut def_mask = defs.low_u64();
        while def_mask != 0 {
            let r = def_mask.trailing_zeros() as u16;
            def_mask &= def_mask - 1;
            state.clear_local_const_smi(r);
        }
    }
    result
}

/// Lowers `PushContext`, `PopContext` and `CopyContext` through `JitHelpers::context_op`,
/// which updates the frame's context and `JitContext::context_bits`.
fn emit_context_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: u32,
    slots: u16,
) -> Option<bool> {
    // The helper allocates, so live handles must sit in the traced register stack.
    state.emit_flush_regs(builder, state.live_mask(pc));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, context_op));
    let op_v = builder.ins().iconst(types::I32, i64::from(op));
    let slots_v = builder.ins().iconst(types::I32, i64::from(slots));
    let _ = builder.ins().call_indirect(
        state.sigs.context_op,
        fn_ptr,
        &[state.ctx_ptr, op_v, slots_v],
    );
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    Some(false)
}

fn emit_single_op_fallback(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst_opt: Option<u16>,
) -> Option<bool> {
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, exec_single_op));
    let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
    let inst =
        builder
            .ins()
            .call_indirect(state.sigs.exec_single_op, fn_ptr, &[state.ctx_ptr, pc_v]);
    let status = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);

    let is_ok = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_OK));
    let cont_bb = builder.create_block();
    let next_pc_v = builder.ins().iconst(types::I32, i64::from(pc + 1));
    builder.ins().brif(
        is_ok,
        cont_bb,
        &[],
        state.single_op_exit_block,
        &[BlockArg::Value(status), BlockArg::Value(next_pc_v)],
    );

    builder.switch_to_block(cont_bb);
    builder.seal_block(cont_bb);
    state.reload_fast_meta(builder);
    if let Some(dst) = dst_opt
        && !state.boxed_mask.get(dst as usize).copied().unwrap_or(false)
    {
        let regs_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let val = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            regs_ptr,
            (usize::from(dst) * 8) as i32,
        );
        state.write_reg(builder, dst, val, pc + 1)?;
    }
    Some(false)
}

fn emit_load_const(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    idx: u16,
) -> Option<bool> {
    match state.proto.constants.get(idx as usize)? {
        Constant::Number(n) => {
            if let Some(f64_var) = state.active_f64_var(dst) {
                let f = builder.ins().f64const(*n);
                builder.def_var(f64_var, f);
            } else if let Some(u32_var) = state.active_u32_var(dst) {
                if let Some(u) = crate::jit::ir::u32_const_value(*n) {
                    let uv = builder.ins().iconst(types::I32, i64::from(u));
                    builder.def_var(u32_var, uv);
                } else if *n >= 0.0 && *n <= 2_147_483_647.0 && n.trunc() == *n {
                    let uv = builder.ins().iconst(types::I32, *n as i64);
                    builder.def_var(u32_var, uv);
                } else {
                    let bits = builder
                        .ins()
                        .iconst(types::I64, JsValue::from_f64(*n).to_bits() as i64);
                    state.deopt_with_result(builder, dst, bits, pc + 1);
                    return Some(true);
                }
            } else {
                let bits = builder
                    .ins()
                    .iconst(types::I64, JsValue::from_f64(*n).to_bits() as i64);
                state.write_reg(builder, dst, bits, pc)?;
                if state.active_i32_var(dst).is_none() && state.active_u32_var(dst).is_none() {
                    let f = builder.ins().f64const(*n);
                    state.set_local_f64_clean(dst, f);
                }
            }
        }
        Constant::String(_) => {
            if let Some(bits) = state
                .proto
                .const_str_bits
                .get(idx as usize)
                .copied()
                .filter(|&b| b != 0)
            {
                let v = builder.ins().iconst(types::I64, bits as i64);
                state.write_reg(builder, dst, v, pc + 1)?;
            } else {
                let idx_v = builder.ins().iconst(types::I32, i64::from(idx));
                let val = runtime_ops::call_helper(
                    builder,
                    state,
                    pc,
                    offset_of!(JitHelpers, load_const_str),
                    state.sigs.load_const_str,
                    &[state.ctx_ptr, idx_v],
                )?;
                state.write_reg(builder, dst, val, pc + 1)?;
            }
        }
        // `load_const_str` serves every heap constant from the per-proto handle cache.
        Constant::Utf16String(_) | Constant::BigInt(_) => {
            let idx_v = builder.ins().iconst(types::I32, i64::from(idx));
            let val = runtime_ops::call_helper(
                builder,
                state,
                pc,
                offset_of!(JitHelpers, load_const_str),
                state.sigs.load_const_str,
                &[state.ctx_ptr, idx_v],
            )?;
            state.write_reg(builder, dst, val, pc + 1)?;
        }
    }
    Some(false)
}

fn emit_bind_super_this(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    src: u16,
) -> Option<bool> {
    use crate::jit::runtime::JitFrame;
    use crate::vm::FrameStackRaw;

    let cur_this = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, cur_this, TAG_EMPTY);
    let ok_blk = builder.create_block();
    let dup_blk = builder.create_block();
    builder.set_cold_block(dup_blk);
    builder.ins().brif(is_empty, ok_blk, &[], dup_blk, &[]);

    builder.switch_to_block(dup_blk);
    builder.seal_block(dup_blk);
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
    builder
        .ins()
        .jump(state.bailout_block, &[BlockArg::Value(pc_v)]);

    builder.switch_to_block(ok_blk);
    builder.seal_block(ok_blk);
    let val = state.read_reg(builder, src, pc)?;
    builder.ins().store(
        MemFlagsData::trusted(),
        val,
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    let frame_stack = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, frame_stack) as i32,
    );
    let frame_idx_v = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, frame_idx) as i32,
    );
    let is_shadow = builder.ins().icmp_imm_s(IntCC::Equal, frame_idx_v, -1);
    let jf_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        frame_stack,
        offset_of!(FrameStackRaw, len) as i32,
    );
    let top_idx = builder.ins().iadd_imm_s(jf_len, -1);
    let active_idx = builder.ins().select(is_shadow, top_idx, frame_idx_v);
    let jf_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        frame_stack,
        offset_of!(FrameStackRaw, ptr) as i32,
    );
    let jf_stride = builder
        .ins()
        .iconst(state.ptr_ty, std::mem::size_of::<JitFrame>() as i64);
    let jf_off = builder.ins().imul(active_idx, jf_stride);
    let jf_entry = builder.ins().iadd(jf_ptr, jf_off);
    builder.ins().store(
        MemFlagsData::trusted(),
        val,
        jf_entry,
        offset_of!(JitFrame, this_val) as i32,
    );
    Some(false)
}

fn emit_load_this(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    let val = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    if state.proto.eval_allow_super_call
        || (state.proto.call_flags & crate::bytecode::CALL_FLAG_USES_SUPER_CALL) != 0
    {
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_EMPTY);
        let empty_blk = builder.create_block();
        builder.set_cold_block(empty_blk);
        let ok_blk = builder.create_block();
        builder.ins().brif(is_empty, empty_blk, &[], ok_blk, &[]);
        builder.switch_to_block(empty_blk);
        builder.seal_block(empty_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
        builder
            .ins()
            .jump(state.bailout_block, &[BlockArg::Value(pc_v)]);
        builder.switch_to_block(ok_blk);
        builder.seal_block(ok_blk);
    }
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_virtual_alloc(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    alloc_id: u16,
) -> Option<bool> {
    let alloc = *state.virtual_allocs.allocs.get(alloc_id as usize)?;
    // Guard `scalar_repl_cell` so Object.prototype / Array.prototype mutations
    // invalidate scalar replacement and deopt to the interpreter to invoke setters.
    let ver_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, scalar_repl_ver_ptr) as i32,
    );
    let want_ver_ptr = builder.ins().iconst(
        state.ptr_ty,
        state.scalar_repl_guard.version_ptr() as usize as i64,
    );
    let ptr_ok = builder.ins().icmp(IntCC::Equal, ver_ptr, want_ver_ptr);
    let cur_ver = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
    let want_ver = builder
        .ins()
        .iconst(types::I32, state.scalar_repl_guard.version as i64);
    let ver_eq = builder.ins().icmp(IntCC::Equal, cur_ver, want_ver);
    let ver_ok = builder.ins().band(ptr_ok, ver_eq);
    state.record_validity_cell(state.scalar_repl_guard);
    let ok_blk = builder.create_block();
    let deopt_blk = builder.create_block();
    builder.set_cold_block(deopt_blk);
    builder.ins().brif(ver_ok, ok_blk, &[], deopt_blk, &[]);
    builder.switch_to_block(deopt_blk);
    state.jump_deopt(builder, pc);
    builder.switch_to_block(ok_blk);

    let base = alloc.slot_base as usize;
    match alloc.kind {
        VirtualAllocKind::Object { key_count, .. } => {
            let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            for k in 0..usize::from(key_count) {
                let slot_var = *state.virtual_slot_vars.get(base + k)?;
                builder.def_var(slot_var, undef);
            }
        }
        VirtualAllocKind::Array { start, count, .. } => {
            for k in 0..usize::from(count) {
                let elem = state.read_reg(builder, start + k as u16, pc)?;
                let slot_var = *state.virtual_slot_vars.get(base + k)?;
                builder.def_var(slot_var, elem);
            }
        }
    }
    Some(false)
}

fn emit_virtual_access(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    access: VirtualAccess,
) -> Option<bool> {
    let alloc = *state.virtual_allocs.allocs.get(access.alloc_id as usize)?;
    let slot_var = *state
        .virtual_slot_vars
        .get(alloc.slot_base as usize + usize::from(access.slot_idx))?;
    if access.is_store {
        let val = state.read_reg(builder, access.reg, pc)?;
        builder.def_var(slot_var, val);
    } else {
        let val = builder.use_var(slot_var);
        state.write_reg(builder, access.reg, val, pc + 1)?;
    }
    Some(false)
}

fn emit_object_literal_init_action(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    action: ObjectLiteralInitAction,
) -> Option<bool> {
    match action {
        ObjectLiteralInitAction::SkipNewObject => Some(false),
        ObjectLiteralInitAction::CaptureSlot { slot_idx, val_reg } => {
            let slot = state.lit_vals_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            let val = state.read_reg(builder, val_reg, pc)?;
            builder
                .ins()
                .store(MemFlagsData::trusted(), val, ptr, (slot_idx as i32) * 8);
            Some(false)
        }
        ObjectLiteralInitAction::EmitFinal {
            slot_idx,
            val_reg,
            dst,
            final_shape,
            count,
            new_pc,
        } => {
            let slot = state.lit_vals_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            let final_val = state.read_reg(builder, val_reg, pc)?;
            builder.ins().store(
                MemFlagsData::trusted(),
                final_val,
                ptr,
                (slot_idx as i32) * 8,
            );
            runtime_ops::emit_object_literal(builder, state, pc, dst, final_shape, count, new_pc)
        }
    }
}

/// Checks whether `arr_hdr` is a dense `FAST_META_ARRAY` or `FAST_META_INLINE_ARRAY`
/// and returns `(is_arr, data_ptr)` without branching.
#[inline]
fn emit_array_tag_and_data_ptr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    arr_hdr: Value,
) -> (Value, Value) {
    let shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), arr_hdr, 0);
    let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
    let inline_tag = builder
        .ins()
        .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
    let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);
    let is_inline = builder.ins().icmp(IntCC::Equal, shape, inline_tag);
    let is_arr = builder.ins().bor(is_vec, is_inline);
    let vec_ptr = builder
        .ins()
        .load(state.ptr_ty, MemFlagsData::trusted(), arr_hdr, 24);
    let inline_ptr = builder.ins().iadd_imm_s(arr_hdr, 16);
    let data_ptr = builder.ins().select(is_inline, inline_ptr, vec_ptr);
    (is_arr, data_ptr)
}

/// Inline fast path for pushing `val_v` onto a dense inline `HeapKind::Array`
/// (`FAST_META_INLINE_ARRAY`, `ARRAY_FLAG_INLINE | EXTENSIBLE`, not frozen or
/// dict-mode) that still has free inline capacity (`len < cap`).
///
/// Branches to `slow_blk` on any guard miss. Returns the new array length (`i32`)
/// in the continuation block after updating the length word and running the write barrier.
fn emit_inline_array_push_fast(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    arr_v: Value,
    val_v: Value,
    slow_blk: Block,
) -> Value {
    let (cell_off, hdr) = emit_arena_kind_hdr(builder, state, arr_v, ARRAY_HANDLE_PREFIX, slow_blk);
    let flags_mem = MemFlagsData::trusted();
    let shape = builder.ins().load(types::I32, flags_mem, hdr, 0);
    let inline_tag = builder
        .ins()
        .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
    let shape_ok = builder.ins().icmp(IntCC::Equal, shape, inline_tag);

    let flag_mask = crate::heap::ARRAY_FLAG_INLINE
        .with(crate::gc::CellFlags::EXTENSIBLE)
        .with(crate::gc::CellFlags::FROZEN)
        .with(crate::gc::CellFlags::DICT_MODE)
        .bits();
    let flag_want = crate::heap::ARRAY_FLAG_INLINE
        .with(crate::gc::CellFlags::EXTENSIBLE)
        .bits();
    let cell_flags = builder.ins().load(types::I8, flags_mem, hdr, 7);
    let mask_v = builder.ins().iconst(types::I8, i64::from(flag_mask));
    let want_v = builder.ins().iconst(types::I8, i64::from(flag_want));
    let masked = builder.ins().band(cell_flags, mask_v);
    let flags_ok = builder.ins().icmp(IntCC::Equal, masked, want_v);

    // Inline array size classes are 0..=3 with word counts [4, 6, 8, 10],
    // giving inline element capacities [2, 4, 6, 8] = (size_class << 1) + 2.
    let sc = builder.ins().load(types::I8, flags_mem, hdr, 6);
    let class_ok = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, sc, 3);

    let hdr_ok = builder.ins().band(shape_ok, flags_ok);
    let hdr_ok = builder.ins().band(hdr_ok, class_ok);
    let cap_blk = builder.create_block();
    builder.ins().brif(hdr_ok, cap_blk, &[], slow_blk, &[]);

    builder.switch_to_block(cap_blk);
    let sc_i32 = builder.ins().uextend(types::I32, sc);
    let sc_x2 = builder.ins().ishl_imm_s(sc_i32, 1);
    let cap = builder.ins().iadd_imm_s(sc_x2, 2);
    let len = builder.ins().load(types::I32, flags_mem, hdr, 12);
    let has_cap = builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);
    let store_blk = builder.create_block();
    builder.ins().brif(has_cap, store_blk, &[], slow_blk, &[]);

    builder.switch_to_block(store_blk);
    let idx_ptr = builder.ins().uextend(state.ptr_ty, len);
    let byte_off = builder.ins().ishl_imm_s(idx_ptr, 3);
    let slot_addr = builder.ins().iadd(hdr, byte_off);
    builder.ins().store(flags_mem, val_v, slot_addr, 16);
    let new_len = builder.ins().iadd_imm_s(len, 1);
    builder.ins().store(flags_mem, new_len, hdr, 12);
    emit_arena_write_barrier(builder, state, cell_off, hdr, val_v);
    new_len
}

fn emit_new_array(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    start: u16,
    count: u16,
) -> Option<bool> {
    if usize::from(count) <= INLINE_ARRAY_CAP {
        let mut vals = Vec::with_capacity(usize::from(count));
        for i in 0..count {
            vals.push(state.read_reg(builder, start + i, pc)?);
        }
        let slow = builder.create_block();
        builder.set_cold_block(slow);
        let done = builder.create_block();
        let fast_val = runtime_ops::emit_inline_array(builder, state, &vals, slow)?;
        builder.def_var(state.tmp_i64, fast_val);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(slow);
        let elems_ptr = if count > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &elem_v) in vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), elem_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        let count_v = builder.ins().iconst(types::I32, i64::from(count));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, new_array));
        let inst = builder.ins().call_indirect(
            state.sigs.new_array,
            fn_ptr,
            &[state.ctx_ptr, elems_ptr, count_v],
        );
        let slow_val = *builder.inst_results(inst).first()?;
        state.check_helper_error(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_val);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(done);
        let val = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, val, pc + 1)?;
        return Some(false);
    }
    let elems_ptr = if count > 0 {
        let slot = state.args_slot?;
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        for i in 0..count {
            let elem_v = state.read_reg(builder, start + i, pc)?;
            builder
                .ins()
                .store(MemFlagsData::trusted(), elem_v, ptr, (i * 8) as i32);
        }
        ptr
    } else {
        builder.ins().iconst(state.ptr_ty, 0)
    };
    state.emit_flush_regs(builder, state.live_mask(pc));
    let count_v = builder.ins().iconst(types::I32, i64::from(count));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, new_array));
    let inst = builder.ins().call_indirect(
        state.sigs.new_array,
        fn_ptr,
        &[state.ctx_ptr, elems_ptr, count_v],
    );
    let val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_typeof(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let val = state.read_reg(builder, src, pc)?;
    let num_blk = builder.create_block();
    let c_bool = builder.create_block();
    let bool_blk = builder.create_block();
    let c_undef = builder.create_block();
    let undef_blk = builder.create_block();
    let c_null = builder.create_block();
    let null_blk = builder.create_block();
    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();
    let out_param = builder.append_block_param(done_blk, types::I64);

    let load_typeof = |b: &mut FunctionBuilder<'_>, idx: usize| {
        b.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (offset_of!(JitContext, typeof_bits) + idx * 8) as i32,
        )
    };

    let is_num = state.is_number(builder, val);
    builder.ins().brif(is_num, num_blk, &[], c_bool, &[]);

    builder.switch_to_block(num_blk);
    let num_ty = load_typeof(builder, 2);
    builder.ins().jump(done_blk, &[num_ty.into()]);

    builder.switch_to_block(c_bool);
    let is_b = state.is_bool(builder, val);
    builder.ins().brif(is_b, bool_blk, &[], c_undef, &[]);

    builder.switch_to_block(bool_blk);
    let bool_ty = load_typeof(builder, 1);
    builder.ins().jump(done_blk, &[bool_ty.into()]);

    builder.switch_to_block(c_undef);
    let is_u = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
    builder.ins().brif(is_u, undef_blk, &[], c_null, &[]);

    builder.switch_to_block(undef_blk);
    let undef_ty = load_typeof(builder, 0);
    builder.ins().jump(done_blk, &[undef_ty.into()]);

    builder.switch_to_block(c_null);
    let is_n = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_NULL);
    builder.ins().brif(is_n, null_blk, &[], slow_blk, &[]);

    builder.switch_to_block(null_blk);
    let null_ty = load_typeof(builder, 7);
    builder.ins().jump(done_blk, &[null_ty.into()]);

    builder.switch_to_block(slow_blk);
    state.emit_flush_regs(builder, state.live_mask(pc));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, typeof_val));
    let inst = builder
        .ins()
        .call_indirect(state.sigs.typeof_val, fn_ptr, &[state.ctx_ptr, val]);
    let ty = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.ins().jump(done_blk, &[ty.into()]);

    builder.switch_to_block(done_blk);
    state.write_reg(builder, dst, out_param, pc + 1)?;
    Some(false)
}

#[cfg(feature = "ic-check")]
fn emit_ic_check_global_hit(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    name_idx: u16,
    hit_val: Value,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_global_hit));
    let proto_v = builder
        .ins()
        .iconst(types::I32, i64::from(state.caller_proto_id));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let kind_v = builder.ins().iconst(types::I32, 0);
    builder.ins().call_indirect(
        state.sigs.ic_check_global_hit,
        fn_ptr,
        &[state.ctx_ptr, proto_v, name_v, hit_val, kind_v],
    );
}

#[cfg(feature = "ic-check")]
fn emit_ic_check_global_var_ptr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    var_cell_ptr: Value,
    name_idx: u16,
    is_write: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_global_var_ptr));
    let proto_v = builder
        .ins()
        .iconst(types::I32, i64::from(state.caller_proto_id));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let write_v = builder.ins().iconst(types::I32, i64::from(is_write));
    builder.ins().call_indirect(
        state.sigs.ic_check_global_var_ptr,
        fn_ptr,
        &[state.ctx_ptr, var_cell_ptr, proto_v, name_v, write_v],
    );
}

#[cfg(feature = "ic-check")]
#[allow(clippy::too_many_arguments)]
fn emit_ic_check_prop_hit(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    obj_v: Value,
    name_idx: u16,
    ic_idx: u16,
    hit_val: Value,
    kind_code: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_prop_hit));
    let proto_v = builder
        .ins()
        .iconst(types::I32, i64::from(state.caller_proto_id));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let kind_v = builder.ins().iconst(types::I32, i64::from(kind_code));
    builder.ins().call_indirect(
        state.sigs.ic_check_prop_hit,
        fn_ptr,
        &[state.ctx_ptr, obj_v, proto_v, name_v, ic_v, hit_val, kind_v],
    );
}

#[cfg(feature = "ic-check")]
#[allow(clippy::too_many_arguments)]
fn emit_ic_check_host_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_v: Value,
    expected_native_id: u32,
    call_ic_idx: u16,
    kind_code: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_host_call));
    let id_v = builder
        .ins()
        .iconst(types::I32, i64::from(expected_native_id));
    let proto_v = builder
        .ins()
        .iconst(types::I32, i64::from(state.caller_proto_id));
    let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
    let kind_v = builder.ins().iconst(types::I32, i64::from(kind_code));
    builder.ins().call_indirect(
        state.sigs.ic_check_host_call,
        fn_ptr,
        &[state.ctx_ptr, callee_v, id_v, proto_v, ic_v, kind_v],
    );
}

#[cfg(feature = "ic-check")]
#[allow(clippy::too_many_arguments)]
fn emit_ic_check_bound_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_v: Value,
    expected_target_v: Value,
    expected_this_v: Value,
    call_ic_idx: u16,
    kind_code: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_bound_call));
    let proto_v = builder
        .ins()
        .iconst(types::I32, i64::from(state.caller_proto_id));
    let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
    let kind_v = builder.ins().iconst(types::I32, i64::from(kind_code));
    builder.ins().call_indirect(
        state.sigs.ic_check_bound_call,
        fn_ptr,
        &[
            state.ctx_ptr,
            callee_v,
            expected_target_v,
            expected_this_v,
            proto_v,
            ic_v,
            kind_v,
        ],
    );
}

fn emit_get_global(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    name_idx: u16,
) -> Option<bool> {
    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let check_lex_block = builder.create_block();
    let lex_probe_block = builder.create_block();
    let lex_hit_block = builder.create_block();
    let check_var_block = builder.create_block();
    let var_hit_block = builder.create_block();
    let check_epoch_block = builder.create_block();
    let check_e1_block = builder.create_block();
    let hit0_block = builder.create_block();
    let hit1_block = builder.create_block();
    let done_block = builder.create_block();

    let ics_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_len) as i32,
    );
    let idx_const = builder.ins().iconst(state.ptr_ty, i64::from(name_idx));
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, idx_const, ics_len);
    builder
        .ins()
        .brif(in_bounds, check_lex_block, &[], slow_block, &[]);

    builder.switch_to_block(check_lex_block);
    let ics_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_ptr) as i32,
    );
    let byte_off = builder.ins().iconst(
        state.ptr_ty,
        (usize::from(name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
    );
    let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
    let lex_slot = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, lex_slot) as i32,
    );
    let is_lex = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
    builder
        .ins()
        .brif(is_lex, lex_probe_block, &[], check_var_block, &[]);

    builder.switch_to_block(lex_probe_block);
    let realm_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, realm_index) as i32,
    );
    let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
    let lex_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_lex_ptr) as i32,
    );
    let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
    let lex_len = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_lex_len) as i32,
    );
    let lex_in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
    let lex_ok = builder.ins().band(is_realm0, lex_ptr_ok);
    let lex_ok = builder.ins().band(lex_ok, lex_in_bounds);
    let lex_cell_check = builder.create_block();
    builder
        .ins()
        .brif(lex_ok, lex_cell_check, &[], slow_block, &[]);

    builder.switch_to_block(lex_cell_check);
    let lex_slot_ext = if state.ptr_ty == types::I32 {
        lex_slot
    } else {
        builder.ins().uextend(state.ptr_ty, lex_slot)
    };
    let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
    let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
    let initialized = builder.ins().load(
        types::I8,
        MemFlagsData::trusted(),
        cell_ptr,
        offset_of!(crate::ic::GlobalLexCell, initialized) as i32,
    );
    let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, initialized, 0);
    builder
        .ins()
        .brif(is_init, lex_hit_block, &[], slow_block, &[]);

    builder.switch_to_block(lex_hit_block);
    let lex_val = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        cell_ptr,
        offset_of!(crate::ic::GlobalLexCell, value_bits) as i32,
    );
    builder.def_var(state.tmp_i64, lex_val);
    builder.ins().jump(done_block, &[]);

    let var_dict_block = builder.create_block();
    let var_dict_addr_block = builder.create_block();
    let var_arena_block = builder.create_block();
    builder.append_block_param(var_hit_block, state.ptr_ty);

    builder.switch_to_block(check_var_block);
    let var_realm_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, realm_index) as i32,
    );
    let var_realm_ok = builder.ins().icmp_imm_s(IntCC::Equal, var_realm_idx, 0);
    let struct_epoch_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_struct_epoch_ptr) as i32,
    );
    let cur_struct_epoch =
        builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
    let var_struct_epoch = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
    );
    let struct_epoch_nz = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
    let struct_epoch_eq = builder
        .ins()
        .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
    let var_guard_ok = builder.ins().band(var_realm_ok, struct_epoch_nz);
    let var_guard_ok = builder.ins().band(var_guard_ok, struct_epoch_eq);
    builder
        .ins()
        .brif(var_guard_ok, var_arena_block, &[], check_epoch_block, &[]);

    builder.switch_to_block(var_arena_block);
    let var_cell_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
    );
    let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
    builder.ins().brif(
        var_ptr_ok,
        var_hit_block,
        &[cranelift_codegen::ir::BlockArg::Value(var_cell_ptr)],
        var_dict_block,
        &[],
    );

    builder.switch_to_block(var_dict_block);
    let var_dict_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_dict_idx) as i32,
    );
    let dict_idx_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, var_dict_idx, i64::from(u32::MAX as i32));
    let dict_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_dict_entries_ptr) as i32,
    );
    let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
    let dict_len = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_dict_entries_len) as i32,
    );
    let dict_in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
    let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
    let dict_ok = builder.ins().band(dict_ok, dict_in_bounds);
    builder
        .ins()
        .brif(dict_ok, var_dict_addr_block, &[], check_epoch_block, &[]);

    builder.switch_to_block(var_dict_addr_block);
    let dict_idx_ext = if state.ptr_ty == types::I32 {
        var_dict_idx
    } else {
        builder.ins().uextend(state.ptr_ty, var_dict_idx)
    };
    let stride = builder.ins().iconst(
        state.ptr_ty,
        crate::heap::DictProperties::ENTRY_STRIDE as i64,
    );
    let entry_off = builder.ins().imul(dict_idx_ext, stride);
    let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
    let dict_val_ptr = builder.ins().iadd_imm_s(
        entry_ptr,
        crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
    );
    builder.ins().jump(
        var_hit_block,
        &[cranelift_codegen::ir::BlockArg::Value(dict_val_ptr)],
    );

    builder.switch_to_block(var_hit_block);
    let resolved_var_ptr = builder.block_params(var_hit_block)[0];
    #[cfg(feature = "ic-check")]
    emit_ic_check_global_var_ptr(builder, state, resolved_var_ptr, name_idx, 0);
    let var_val = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), resolved_var_ptr, 0);
    #[cfg(feature = "ic-check")]
    emit_ic_check_global_hit(builder, state, name_idx, var_val);
    builder.def_var(state.tmp_i64, var_val);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(check_epoch_block);
    let epoch_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_epoch_ptr) as i32,
    );
    let cur_epoch = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), epoch_ptr, 0);
    let e0_epoch = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, epoch)) as i32,
    );
    let nonzero_epoch = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_epoch, 0);
    let same_e0 = builder.ins().icmp(IntCC::Equal, e0_epoch, cur_epoch);
    let hit0 = builder.ins().band(nonzero_epoch, same_e0);
    builder
        .ins()
        .brif(hit0, hit0_block, &[], check_e1_block, &[]);

    builder.switch_to_block(check_e1_block);
    let e1_epoch = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, epoch)) as i32,
    );
    let same_e1 = builder.ins().icmp(IntCC::Equal, e1_epoch, cur_epoch);
    let hit1 = builder.ins().band(nonzero_epoch, same_e1);
    builder.ins().brif(hit1, hit1_block, &[], slow_block, &[]);

    builder.switch_to_block(hit0_block);
    let cached_val0 = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, value)) as i32,
    );
    #[cfg(feature = "ic-check")]
    emit_ic_check_global_hit(builder, state, name_idx, cached_val0);
    builder.def_var(state.tmp_i64, cached_val0);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(hit1_block);
    let cached_val1 = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, value)) as i32,
    );
    #[cfg(feature = "ic-check")]
    emit_ic_check_global_hit(builder, state, name_idx, cached_val1);
    builder.def_var(state.tmp_i64, cached_val1);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(slow_block);
    let allow_missing_for_typeof = matches!(
        state.proto.code.get((pc + 1) as usize),
        Some(OpCode::Typeof { src, .. }) if *src == dst
    );
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_global));
    let idx_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let allow_v = builder
        .ins()
        .iconst(types::I32, i64::from(allow_missing_for_typeof));
    let inst = builder.ins().call_indirect(
        state.sigs.get_global,
        fn_ptr,
        &[state.ctx_ptr, idx_v, allow_v],
    );
    let slow_val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.def_var(state.tmp_i64, slow_val);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    let merged_val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, merged_val, pc + 1)?;
    Some(false)
}

fn emit_set_global(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    name_idx: u16,
    src: u16,
) -> Option<bool> {
    let val = state.read_reg(builder, src, pc)?;
    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let check_lex_block = builder.create_block();
    let lex_probe_block = builder.create_block();
    let lex_cell_check = builder.create_block();
    let lex_store_block = builder.create_block();
    let check_var_block = builder.create_block();
    let var_store_block = builder.create_block();
    let done_block = builder.create_block();

    let ics_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_len) as i32,
    );
    let idx_const = builder.ins().iconst(state.ptr_ty, i64::from(name_idx));
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, idx_const, ics_len);
    builder
        .ins()
        .brif(in_bounds, check_lex_block, &[], slow_block, &[]);

    builder.switch_to_block(check_lex_block);
    let ics_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_ptr) as i32,
    );
    let byte_off = builder.ins().iconst(
        state.ptr_ty,
        (usize::from(name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
    );
    let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
    let lex_slot = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, lex_slot) as i32,
    );
    let is_lex = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
    builder
        .ins()
        .brif(is_lex, lex_probe_block, &[], check_var_block, &[]);

    builder.switch_to_block(lex_probe_block);
    let realm_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, realm_index) as i32,
    );
    let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
    let lex_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_lex_ptr) as i32,
    );
    let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
    let lex_len = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_lex_len) as i32,
    );
    let lex_in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
    let lex_ok = builder.ins().band(is_realm0, lex_ptr_ok);
    let lex_ok = builder.ins().band(lex_ok, lex_in_bounds);
    builder
        .ins()
        .brif(lex_ok, lex_cell_check, &[], slow_block, &[]);

    builder.switch_to_block(lex_cell_check);
    let lex_slot_ext = if state.ptr_ty == types::I32 {
        lex_slot
    } else {
        builder.ins().uextend(state.ptr_ty, lex_slot)
    };
    let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
    let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
    let initialized = builder.ins().load(
        types::I8,
        MemFlagsData::trusted(),
        cell_ptr,
        offset_of!(crate::ic::GlobalLexCell, initialized) as i32,
    );
    let is_const = builder.ins().load(
        types::I8,
        MemFlagsData::trusted(),
        cell_ptr,
        offset_of!(crate::ic::GlobalLexCell, is_const) as i32,
    );
    let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, initialized, 0);
    let not_const = builder.ins().icmp_imm_s(IntCC::Equal, is_const, 0);
    let can_store = builder.ins().band(is_init, not_const);
    builder
        .ins()
        .brif(can_store, lex_store_block, &[], slow_block, &[]);

    builder.switch_to_block(lex_store_block);
    builder.ins().store(
        MemFlagsData::trusted(),
        val,
        cell_ptr,
        offset_of!(crate::ic::GlobalLexCell, value_bits) as i32,
    );
    builder.ins().jump(done_block, &[]);

    let var_dict_block = builder.create_block();
    let var_dict_addr_block = builder.create_block();
    let var_arena_block = builder.create_block();
    builder.append_block_param(var_store_block, state.ptr_ty);

    builder.switch_to_block(check_var_block);
    let var_realm_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, realm_index) as i32,
    );
    let var_realm_ok = builder.ins().icmp_imm_s(IntCC::Equal, var_realm_idx, 0);
    let var_writable = builder.ins().load(
        types::I8,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_writable) as i32,
    );
    let var_writable_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_writable, 0);
    let struct_epoch_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_struct_epoch_ptr) as i32,
    );
    let cur_struct_epoch =
        builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
    let var_struct_epoch = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
    );
    let struct_epoch_nz = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
    let struct_epoch_eq = builder
        .ins()
        .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
    let var_guard_ok = builder.ins().band(var_realm_ok, var_writable_ok);
    let var_guard_ok = builder.ins().band(var_guard_ok, struct_epoch_nz);
    let var_guard_ok = builder.ins().band(var_guard_ok, struct_epoch_eq);
    builder
        .ins()
        .brif(var_guard_ok, var_arena_block, &[], slow_block, &[]);

    builder.switch_to_block(var_arena_block);
    let var_cell_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
    );
    let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
    builder.ins().brif(
        var_ptr_ok,
        var_store_block,
        &[cranelift_codegen::ir::BlockArg::Value(var_cell_ptr)],
        var_dict_block,
        &[],
    );

    builder.switch_to_block(var_dict_block);
    let var_dict_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        slot_ptr,
        offset_of!(GlobalIcSlot, var_dict_idx) as i32,
    );
    let dict_idx_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, var_dict_idx, i64::from(u32::MAX as i32));
    let dict_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_dict_entries_ptr) as i32,
    );
    let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
    let dict_len = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_dict_entries_len) as i32,
    );
    let dict_in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
    let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
    let dict_ok = builder.ins().band(dict_ok, dict_in_bounds);
    builder
        .ins()
        .brif(dict_ok, var_dict_addr_block, &[], slow_block, &[]);

    builder.switch_to_block(var_dict_addr_block);
    let dict_idx_ext = if state.ptr_ty == types::I32 {
        var_dict_idx
    } else {
        builder.ins().uextend(state.ptr_ty, var_dict_idx)
    };
    let stride = builder.ins().iconst(
        state.ptr_ty,
        crate::heap::DictProperties::ENTRY_STRIDE as i64,
    );
    let entry_off = builder.ins().imul(dict_idx_ext, stride);
    let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
    let dict_val_ptr = builder.ins().iadd_imm_s(
        entry_ptr,
        crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
    );
    builder.ins().jump(
        var_store_block,
        &[cranelift_codegen::ir::BlockArg::Value(dict_val_ptr)],
    );

    builder.switch_to_block(var_store_block);
    let resolved_var_ptr = builder.block_params(var_store_block)[0];
    #[cfg(feature = "ic-check")]
    emit_ic_check_global_var_ptr(builder, state, resolved_var_ptr, name_idx, 1);
    builder
        .ins()
        .store(MemFlagsData::trusted(), val, resolved_var_ptr, 0);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(slow_block);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_global));
    let idx_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let _ =
        builder
            .ins()
            .call_indirect(state.sigs.set_global, fn_ptr, &[state.ctx_ptr, idx_v, val]);
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    Some(false)
}

fn emit_load_ctx(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    depth: u16,
    slot: u16,
    checked: bool,
) -> Option<bool> {
    if depth > 16 {
        if checked {
            return emit_single_op_fallback(builder, state, pc, Some(dst));
        }
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, load_ctx));
        let depth_v = builder.ins().iconst(types::I32, i64::from(depth));
        let slot_v = builder.ins().iconst(types::I32, i64::from(slot));
        let inst = builder.ins().call_indirect(
            state.sigs.load_ctx,
            fn_ptr,
            &[state.ctx_ptr, depth_v, slot_v],
        );
        let val = *builder.inst_results(inst).first()?;
        state.check_helper_error(builder, pc + 1);
        state.write_reg(builder, dst, val, pc + 1)?;
        return Some(false);
    }

    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let done_block = builder.create_block();
    if !checked {
        builder.append_block_param(done_block, types::I64);
    }

    let ctx_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, context_bits) as i32,
    );
    let arena_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
    let bits_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ctx_bits, 0);
    let start_ok = builder.ins().band(arena_ok, bits_ok);
    let walk_blk = builder.create_block();
    builder.ins().brif(start_ok, walk_blk, &[], slow_block, &[]);

    builder.switch_to_block(walk_blk);
    let mut cur_off = builder.ins().ireduce(types::I32, ctx_bits);
    let cur_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_off, 0);
    let mut cur_blk = builder.create_block();
    builder.ins().brif(cur_ok, cur_blk, &[], slow_block, &[]);

    for _ in 0..depth {
        builder.switch_to_block(cur_blk);
        let hdr = emit_arena_hdr(builder, state, cur_off);
        let parent_off = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
        let parent_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, parent_off, 0);
        let next_blk = builder.create_block();
        builder
            .ins()
            .brif(parent_ok, next_blk, &[], slow_block, &[]);
        cur_off = parent_off;
        cur_blk = next_blk;
    }

    builder.switch_to_block(cur_blk);
    let ctx_hdr = emit_arena_hdr(builder, state, cur_off);
    let ctx_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
    let slot_ok = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThan, ctx_len, i64::from(slot));
    let hit_blk = builder.create_block();
    builder.ins().brif(slot_ok, hit_blk, &[], slow_block, &[]);

    builder.switch_to_block(hit_blk);
    let raw_val = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        ctx_hdr,
        (16 + u32::from(slot) * 8) as i32,
    );
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, raw_val, TAG_EMPTY);
    if checked {
        let ok_blk = builder.create_block();
        builder.ins().brif(is_empty, slow_block, &[], ok_blk, &[]);

        builder.switch_to_block(ok_blk);
        state.write_reg(builder, dst, raw_val, pc + 1)?;
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(slow_block);
        let _ = emit_single_op_fallback(builder, state, pc, Some(dst))?;
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(done_block);
        return Some(false);
    }

    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let fast_val = builder.ins().select(is_empty, undef_v, raw_val);
    builder.ins().jump(
        done_block,
        &[cranelift_codegen::ir::BlockArg::Value(fast_val)],
    );

    builder.switch_to_block(slow_block);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, load_ctx));
    let depth_v = builder.ins().iconst(types::I32, i64::from(depth));
    let slot_v = builder.ins().iconst(types::I32, i64::from(slot));
    let inst = builder.ins().call_indirect(
        state.sigs.load_ctx,
        fn_ptr,
        &[state.ctx_ptr, depth_v, slot_v],
    );
    let slow_val = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    builder.ins().jump(
        done_block,
        &[cranelift_codegen::ir::BlockArg::Value(slow_val)],
    );

    builder.switch_to_block(done_block);
    let val = builder.block_params(done_block)[0];
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

fn emit_store_ctx(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    depth: u16,
    slot: u16,
    src: u16,
    checked: bool,
) -> Option<bool> {
    if depth > 16 {
        if checked {
            return emit_single_op_fallback(builder, state, pc, None);
        }
        let val = state.read_reg(builder, src, pc)?;
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, store_ctx));
        let depth_v = builder.ins().iconst(types::I32, i64::from(depth));
        let slot_v = builder.ins().iconst(types::I32, i64::from(slot));
        let _ = builder.ins().call_indirect(
            state.sigs.store_ctx,
            fn_ptr,
            &[state.ctx_ptr, depth_v, slot_v, val],
        );
        state.check_helper_error(builder, pc + 1);
        return Some(false);
    }
    let val = state.read_reg(builder, src, pc)?;

    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let done_block = builder.create_block();

    let ctx_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, context_bits) as i32,
    );
    let arena_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
    let bits_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ctx_bits, 0);
    let start_ok = builder.ins().band(arena_ok, bits_ok);
    let walk_blk = builder.create_block();
    builder.ins().brif(start_ok, walk_blk, &[], slow_block, &[]);

    builder.switch_to_block(walk_blk);
    let mut cur_off = builder.ins().ireduce(types::I32, ctx_bits);
    let cur_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_off, 0);
    let mut cur_blk = builder.create_block();
    builder.ins().brif(cur_ok, cur_blk, &[], slow_block, &[]);

    for _ in 0..depth {
        builder.switch_to_block(cur_blk);
        let hdr = emit_arena_hdr(builder, state, cur_off);
        let parent_off = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
        let parent_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, parent_off, 0);
        let next_blk = builder.create_block();
        builder
            .ins()
            .brif(parent_ok, next_blk, &[], slow_block, &[]);
        cur_off = parent_off;
        cur_blk = next_blk;
    }

    builder.switch_to_block(cur_blk);
    let ctx_hdr = emit_arena_hdr(builder, state, cur_off);
    let ctx_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
    let slot_ok = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThan, ctx_len, i64::from(slot));
    let hit_blk = builder.create_block();
    builder.ins().brif(slot_ok, hit_blk, &[], slow_block, &[]);

    builder.switch_to_block(hit_blk);
    if checked {
        let raw_val = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            ctx_hdr,
            (16 + u32::from(slot) * 8) as i32,
        );
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, raw_val, TAG_EMPTY);
        let store_blk = builder.create_block();
        builder
            .ins()
            .brif(is_empty, slow_block, &[], store_blk, &[]);
        builder.switch_to_block(store_blk);
    }
    builder.ins().store(
        MemFlagsData::trusted(),
        val,
        ctx_hdr,
        (16 + u32::from(slot) * 8) as i32,
    );
    emit_arena_write_barrier(builder, state, cur_off, ctx_hdr, val);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(slow_block);
    if checked {
        let _ = emit_single_op_fallback(builder, state, pc, None)?;
    } else {
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, store_ctx));
        let depth_v = builder.ins().iconst(types::I32, i64::from(depth));
        let slot_v = builder.ins().iconst(types::I32, i64::from(slot));
        let _ = builder.ins().call_indirect(
            state.sigs.store_ctx,
            fn_ptr,
            &[state.ctx_ptr, depth_v, slot_v, val],
        );
        state.check_helper_error(builder, pc + 1);
    }
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    Some(false)
}

/// Computes the byte pointer to the arena cell header for a 32-bit cell handle offset.
fn emit_arena_hdr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    cell_off_i32: Value,
) -> Value {
    let off_ptr = if state.ptr_ty == types::I32 {
        cell_off_i32
    } else {
        builder.ins().uextend(state.ptr_ty, cell_off_i32)
    };
    let masked = builder.ins().band(off_ptr, state.arena_mask);
    let byte_off = builder.ins().ishl_imm_s(masked, 3);
    builder.ins().iadd(state.arena_base, byte_off)
}

/// Guards that `arena_base != 0`, `obj_v` carries `OBJECT_HANDLE_PREFIX`, `cell_off != 0`,
/// and none of `forbidden_flags` are set on the arena header.
/// Returns `(cell_off_i32, hdr_ptr, shape_i32)`.
fn emit_arena_object_hdr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    obj_v: Value,
    slow_block: Block,
    forbidden_flags: u8,
) -> (Value, Value, Value) {
    let arena_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
    let shift_32 = builder.ins().iconst(types::I64, 32);
    let prefix = builder.ins().ushr(obj_v, shift_32);
    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
    let cell_off = builder.ins().ireduce(types::I32, obj_v);
    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
    let addr_ok = builder.ins().band(arena_ok, prefix_ok);
    let addr_ok = builder.ins().band(addr_ok, cell_ok);

    let hdr_blk = builder.create_block();
    builder.ins().brif(addr_ok, hdr_blk, &[], slow_block, &[]);

    builder.switch_to_block(hdr_blk);
    let hdr = emit_arena_hdr(builder, state, cell_off);
    let flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), hdr, 7);
    let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden_flags));
    let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
    let ok_blk = builder.create_block();
    builder.ins().brif(flags_ok, ok_blk, &[], slow_block, &[]);

    builder.switch_to_block(ok_blk);
    let shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr, 0);
    (cell_off, hdr, shape)
}

/// Guards that `arena_base != 0`, `val_v` carries `expected_prefix`, and `cell_off != 0`.
/// Returns `(cell_off_i32, hdr_ptr)` in the continuation block.
fn emit_arena_kind_hdr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    val_v: Value,
    expected_prefix: i64,
    slow_block: Block,
) -> (Value, Value) {
    let arena_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
    let shift_32 = builder.ins().iconst(types::I64, 32);
    let prefix = builder.ins().ushr(val_v, shift_32);
    let want_prefix = builder.ins().iconst(types::I64, expected_prefix);
    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
    let cell_off = builder.ins().ireduce(types::I32, val_v);
    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
    let addr_ok = builder.ins().band(arena_ok, prefix_ok);
    let addr_ok = builder.ins().band(addr_ok, cell_ok);

    let hdr_blk = builder.create_block();
    builder.ins().brif(addr_ok, hdr_blk, &[], slow_block, &[]);

    builder.switch_to_block(hdr_blk);
    let hdr = emit_arena_hdr(builder, state, cell_off);
    (cell_off, hdr)
}

/// Resolved slot address in the §3.2 arena layout, paired with the cell that holds it.
struct ArenaSlotAddr {
    cell: Value,
    hdr: Value,
    off: i32,
}

/// Computes the cell handle, header pointer, and byte offset for a plain object slot.
///
/// Inline slots (`slot < INLINE_PROP_SLOTS`) use `owner_cell`/`hdr_ptr` at `16 + slot * 8`;
/// overflow slots dereference `ov = *(u32*)(hdr + 12)`, guard `ov != 0` and
/// `slot - INLINE_PROP_SLOTS < *(u32*)(ov_hdr + 16)`, and return `ov`/`ov_hdr`.
fn emit_arena_slot_addr(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    owner_cell: Value,
    hdr_ptr: Value,
    slot: u32,
    slow_block: Block,
) -> ArenaSlotAddr {
    if (slot as usize) < INLINE_PROP_SLOTS {
        ArenaSlotAddr {
            cell: owner_cell,
            hdr: hdr_ptr,
            off: (16 + slot * 8) as i32,
        }
    } else {
        let ov = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 12);
        let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
        let ov_blk = builder.create_block();
        builder.ins().brif(ov_ok, ov_blk, &[], slow_block, &[]);

        builder.switch_to_block(ov_blk);
        let ov_hdr = emit_arena_hdr(builder, state, ov);
        let ov_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
        let ov_idx = slot - INLINE_PROP_SLOTS as u32;
        let ov_idx_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThan, ov_len, i64::from(ov_idx));
        let ov_hit_blk = builder.create_block();
        builder
            .ins()
            .brif(ov_idx_ok, ov_hit_blk, &[], slow_block, &[]);

        builder.switch_to_block(ov_hit_blk);
        ArenaSlotAddr {
            cell: ov,
            hdr: ov_hdr,
            off: (24 + ov_idx * 8) as i32,
        }
    }
}

/// Emits a sticky-mark write barrier after storing `val_v` into arena cell `cell_off_i32`
/// whose header pointer is `hdr_ptr`.
fn emit_arena_write_barrier(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    cell_off_i32: Value,
    hdr_ptr: Value,
    val_v: Value,
) {
    let hi = builder.ins().ushr_imm_u(val_v, 48);
    let is_handle = builder.ins().icmp_imm_s(IntCC::Equal, hi, 0xfffd);
    let check_state_blk = builder.create_block();
    let slow_wb_blk = builder.create_block();
    builder.set_cold_block(slow_wb_blk);
    let done_wb_blk = builder.create_block();
    builder
        .ins()
        .brif(is_handle, check_state_blk, &[], done_wb_blk, &[]);

    builder.switch_to_block(check_state_blk);
    let st = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 5);
    let is_old = builder.ins().icmp_imm_s(
        IntCC::Equal,
        st,
        i64::from(crate::gc::header::CellState::Old.bits()),
    );
    builder
        .ins()
        .brif(is_old, slow_wb_blk, &[], done_wb_blk, &[]);

    builder.switch_to_block(slow_wb_blk);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, barrier_cell));
    let _ = builder.ins().call_indirect(
        state.sigs.barrier_cell,
        fn_ptr,
        &[state.ctx_ptr, cell_off_i32],
    );
    builder.ins().jump(done_wb_blk, &[]);

    builder.switch_to_block(done_wb_blk);
}

/// Probes the VM-wide direct-mapped megamorphic property cache for an own data property
/// on an already-validated non-dict `HeapKind::Object` with `(hdr_ptr, shape_i32)`.
///
/// Branches to `slow_block` on cache miss or out-of-bounds overflow slot.
/// Returns the loaded `JsValue` bits in the continuation block.
fn emit_mega_prop_get(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    hdr_ptr: Value,
    shape_i32: Value,
    atom_plus_one_i32: Value,
    slow_block: Block,
) -> Value {
    let base_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, mega_prop_cache_ptr) as i32,
    );
    let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
    let shape_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, shape_i32, 0);
    let atom_nz = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, atom_plus_one_i32, 0);
    let pre_ok = builder.ins().band(base_ok, shape_nz);
    let pre_ok = builder.ins().band(pre_ok, atom_nz);
    let probe_blk = builder.create_block();
    builder.ins().brif(pre_ok, probe_blk, &[], slow_block, &[]);

    builder.switch_to_block(probe_blk);
    let hash_mul = builder
        .ins()
        .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
    let h1 = builder.ins().imul(shape_i32, hash_mul);
    let h2 = builder.ins().bxor(h1, atom_plus_one_i32);
    let idx_i32 = builder
        .ins()
        .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK));
    let idx_ptr = if state.ptr_ty == types::I32 {
        idx_i32
    } else {
        builder.ins().uextend(state.ptr_ty, idx_i32)
    };
    let byte_off = builder.ins().ishl_imm_s(idx_ptr, 5);
    let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

    let cached_shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
    let cached_atom = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
    let slot_and_flags = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);
    let slot_idx = builder.ins().band_imm_s(
        slot_and_flags,
        i64::from(crate::vm::MegaPropEntry::SLOT_MASK),
    );
    let flags = builder.ins().ushr_imm_u(
        slot_and_flags,
        i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
    );

    let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, shape_i32);
    let at_ok = builder
        .ins()
        .icmp(IntCC::Equal, cached_atom, atom_plus_one_i32);
    let key_ok = builder.ins().band(sh_ok, at_ok);

    let flag_chk_blk = builder.create_block();
    let proto_chk_blk = builder.create_block();
    let absent_chk_blk = builder.create_block();
    let absent_ver_blk = builder.create_block();
    let proto_ver_blk = builder.create_block();
    let proto_hdr_blk = builder.create_block();
    let load_blk = builder.create_block();
    let target_hdr = builder.append_block_param(load_blk, state.ptr_ty);
    let join_blk = builder.create_block();
    let loaded_param = builder.append_block_param(join_blk, types::I64);
    builder
        .ins()
        .brif(key_ok, flag_chk_blk, &[], slow_block, &[]);

    builder.switch_to_block(flag_chk_blk);
    let own_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_OWN_DATA));
    let is_own = builder.ins().icmp_imm_s(IntCC::NotEqual, own_bit, 0);
    builder.ins().brif(
        is_own,
        load_blk,
        &[BlockArg::Value(hdr_ptr)],
        proto_chk_blk,
        &[],
    );

    builder.switch_to_block(proto_chk_blk);
    let proto_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_PROTO_DATA));
    let is_proto = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_bit, 0);
    let holder_cell = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        entry_ptr,
        offset_of!(crate::vm::MegaPropEntry, holder_cell) as i32,
    );
    let entry_epoch = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        entry_ptr,
        offset_of!(crate::vm::MegaPropEntry, proto_epoch) as i32,
    );
    let ver_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, for_in_ver_ptr) as i32,
    );
    let holder_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_cell, 0);
    let ver_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ver_ptr, 0);
    let proto_pre_ok = builder.ins().band(is_proto, holder_nz);
    let proto_pre_ok = builder.ins().band(proto_pre_ok, ver_ptr_nz);
    builder
        .ins()
        .brif(proto_pre_ok, proto_ver_blk, &[], absent_chk_blk, &[]);

    builder.switch_to_block(absent_chk_blk);
    let abs_bit = builder.ins().band_imm_s(
        flags,
        i64::from(crate::vm::MegaPropEntry::FLAG_CHAIN_ABSENT),
    );
    let is_abs = builder.ins().icmp_imm_s(IntCC::NotEqual, abs_bit, 0);
    let recv_proto = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 8);
    let abs_proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, holder_cell);
    let abs_pre_ok = builder.ins().band(is_abs, abs_proto_ok);
    let abs_pre_ok = builder.ins().band(abs_pre_ok, ver_ptr_nz);
    builder
        .ins()
        .brif(abs_pre_ok, absent_ver_blk, &[], slow_block, &[]);

    builder.switch_to_block(absent_ver_blk);
    let cur_abs_ver = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
    let abs_ver_ok = builder.ins().icmp(IntCC::Equal, entry_epoch, cur_abs_ver);
    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    builder.ins().brif(
        abs_ver_ok,
        join_blk,
        &[BlockArg::Value(undef_v)],
        slow_block,
        &[],
    );

    builder.switch_to_block(proto_ver_blk);
    let cur_ver = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
    let ver_ok = builder.ins().icmp(IntCC::Equal, entry_epoch, cur_ver);
    builder
        .ins()
        .brif(ver_ok, proto_hdr_blk, &[], slow_block, &[]);

    builder.switch_to_block(proto_hdr_blk);
    let holder_hdr = emit_arena_hdr(builder, state, holder_cell);
    let holder_flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
    let bad_holder_flags = builder.ins().band_imm_s(
        holder_flags,
        i64::from(
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        ),
    );
    let holder_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_holder_flags, 0);
    builder.ins().brif(
        holder_ok,
        load_blk,
        &[BlockArg::Value(holder_hdr)],
        slow_block,
        &[],
    );

    builder.switch_to_block(load_blk);
    let is_inline =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, slot_idx, INLINE_PROP_SLOTS as i64);
    let inline_blk = builder.create_block();
    let ov_check_blk = builder.create_block();
    let ov_hdr_blk = builder.create_block();
    let ov_load_blk = builder.create_block();
    builder
        .ins()
        .brif(is_inline, inline_blk, &[], ov_check_blk, &[]);

    // Inline slot: *(u64*)(target_hdr + 16 + slot_idx * 8)
    builder.switch_to_block(inline_blk);
    let in_idx_ptr = if state.ptr_ty == types::I32 {
        slot_idx
    } else {
        builder.ins().uextend(state.ptr_ty, slot_idx)
    };
    let in_off = builder.ins().ishl_imm_s(in_idx_ptr, 3);
    let in_addr = builder.ins().iadd(target_hdr, in_off);
    let in_val = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), in_addr, 16);
    builder.ins().jump(join_blk, &[BlockArg::Value(in_val)]);

    // Overflow slot: ov = *(u32*)(target_hdr + 12); check ov != 0 && ov_idx < ov_len
    builder.switch_to_block(ov_check_blk);
    let ov = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), target_hdr, 12);
    let ov_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
    builder.ins().brif(ov_nz, ov_hdr_blk, &[], slow_block, &[]);

    builder.switch_to_block(ov_hdr_blk);
    let ov_hdr = emit_arena_hdr(builder, state, ov);
    let ov_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
    let inline_cnt = builder.ins().iconst(types::I32, INLINE_PROP_SLOTS as i64);
    let ov_idx = builder.ins().isub(slot_idx, inline_cnt);
    let ov_in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
    builder
        .ins()
        .brif(ov_in_bounds, ov_load_blk, &[], slow_block, &[]);

    builder.switch_to_block(ov_load_blk);
    let ov_idx_ptr = if state.ptr_ty == types::I32 {
        ov_idx
    } else {
        builder.ins().uextend(state.ptr_ty, ov_idx)
    };
    let ov_off = builder.ins().ishl_imm_s(ov_idx_ptr, 3);
    let ov_addr = builder.ins().iadd(ov_hdr, ov_off);
    let ov_val = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), ov_addr, 24);
    builder.ins().jump(join_blk, &[BlockArg::Value(ov_val)]);

    builder.switch_to_block(join_blk);
    loaded_param
}

/// Probes the VM-wide direct-mapped megamorphic property cache for a writable own data
/// property on an already-validated non-dict, non-frozen, non-prototype `HeapKind::Object`.
///
/// Branches to `slow_block` on `globalThis`, cache miss, or out-of-bounds overflow slot.
/// Emits the sticky-mark write barrier on the cell owning the target slot (inline or
/// overflow) and jumps to `done_block` on hit.
#[allow(clippy::too_many_arguments)]
fn emit_mega_prop_set(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    obj_v: Value,
    cell_off: Value,
    hdr_ptr: Value,
    shape_i32: Value,
    atom_plus_one_i32: Value,
    new_val: Value,
    slow_block: Block,
    done_block: Block,
) {
    let global_this = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_this_bits) as i32,
    );
    let not_global = builder.ins().icmp(IntCC::NotEqual, obj_v, global_this);
    let base_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, mega_prop_cache_ptr) as i32,
    );
    let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
    let atom_nz = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, atom_plus_one_i32, 0);
    let pre_ok = builder.ins().band(not_global, base_ok);
    let pre_ok = builder.ins().band(pre_ok, atom_nz);
    let probe_blk = builder.create_block();
    builder.ins().brif(pre_ok, probe_blk, &[], slow_block, &[]);

    builder.switch_to_block(probe_blk);
    let hash_mul = builder
        .ins()
        .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
    let h1 = builder.ins().imul(shape_i32, hash_mul);
    let h2 = builder.ins().bxor(h1, atom_plus_one_i32);
    let idx_i32 = builder
        .ins()
        .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK));
    let idx_ptr = if state.ptr_ty == types::I32 {
        idx_i32
    } else {
        builder.ins().uextend(state.ptr_ty, idx_i32)
    };
    let byte_off = builder.ins().ishl_imm_s(idx_ptr, 5);
    let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

    let cached_shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
    let cached_atom = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
    let slot_and_flags = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);
    let new_shape_id = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 12);
    let slot_idx = builder.ins().band_imm_s(
        slot_and_flags,
        i64::from(crate::vm::MegaPropEntry::SLOT_MASK),
    );
    let flags = builder.ins().ushr_imm_u(
        slot_and_flags,
        i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
    );

    let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, shape_i32);
    let at_ok = builder
        .ins()
        .icmp(IntCC::Equal, cached_atom, atom_plus_one_i32);
    let key_ok = builder.ins().band(sh_ok, at_ok);

    let flag_chk_blk = builder.create_block();
    let trans_chk_blk = builder.create_block();
    let store_blk = builder.create_block();
    let store_new_shape = builder.append_block_param(store_blk, types::I32);
    builder
        .ins()
        .brif(key_ok, flag_chk_blk, &[], slow_block, &[]);

    // Fast path A: existing writable own data property.
    builder.switch_to_block(flag_chk_blk);
    let want_flags =
        crate::vm::MegaPropEntry::FLAG_OWN_DATA | crate::vm::MegaPropEntry::FLAG_WRITABLE;
    let fl_bits = builder.ins().band_imm_s(flags, i64::from(want_flags));
    let fl_ok = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, fl_bits, i64::from(want_flags));
    let zero_i32 = builder.ins().iconst(types::I32, 0);
    builder.ins().brif(
        fl_ok,
        store_blk,
        &[BlockArg::Value(zero_i32)],
        trans_chk_blk,
        &[],
    );

    // Fast path B: shape transition adding a writable own data property on an
    // extensible ordinary object whose direct proto is clean `Object.prototype`.
    builder.switch_to_block(trans_chk_blk);
    let tr_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_TRANSITION));
    let is_tr = builder.ins().icmp_imm_s(IntCC::NotEqual, tr_bit, 0);
    let ns_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, new_shape_id, 0);
    let proto_clean = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, object_proto_clean) as i32,
    );
    let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
    let obj_flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 7);
    let ext_bit = builder.ins().band_imm_s(
        obj_flags,
        i64::from(crate::gc::header::CellFlags::EXTENSIBLE.bits()),
    );
    let ext_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
    let obj_proto = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 8);
    let ctx_obj_proto_u64 = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        (offset_of!(JitContext, alloc)
            + offset_of!(crate::jit::runtime::JitAllocState, object_proto)) as i32,
    );
    let ctx_obj_proto = builder.ins().ireduce(types::I32, ctx_obj_proto_u64);
    let proto_ok = builder.ins().icmp(IntCC::Equal, obj_proto, ctx_obj_proto);
    let tr_ok = builder.ins().band(is_tr, ns_nz);
    let tr_ok = builder.ins().band(tr_ok, clean_ok);
    let tr_ok = builder.ins().band(tr_ok, ext_ok);
    let tr_ok = builder.ins().band(tr_ok, proto_ok);
    builder.ins().brif(
        tr_ok,
        store_blk,
        &[BlockArg::Value(new_shape_id)],
        slow_block,
        &[],
    );

    builder.switch_to_block(store_blk);
    let is_inline =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThan, slot_idx, INLINE_PROP_SLOTS as i64);
    let inline_blk = builder.create_block();
    let ov_check_blk = builder.create_block();
    let ov_hdr_blk = builder.create_block();
    let ov_store_blk = builder.create_block();
    let shape_upd_blk = builder.create_block();
    let shape_done_blk = builder.create_block();
    builder
        .ins()
        .brif(is_inline, inline_blk, &[], ov_check_blk, &[]);

    // Inline slot store + write barrier on object cell.
    builder.switch_to_block(inline_blk);
    let in_idx_ptr = if state.ptr_ty == types::I32 {
        slot_idx
    } else {
        builder.ins().uextend(state.ptr_ty, slot_idx)
    };
    let in_off = builder.ins().ishl_imm_s(in_idx_ptr, 3);
    let in_addr = builder.ins().iadd(hdr_ptr, in_off);
    builder
        .ins()
        .store(MemFlagsData::trusted(), new_val, in_addr, 16);
    emit_arena_write_barrier(builder, state, cell_off, hdr_ptr, new_val);
    let upd_in = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, store_new_shape, 0);
    builder
        .ins()
        .brif(upd_in, shape_upd_blk, &[], shape_done_blk, &[]);

    // Overflow slot store + write barrier on overflow KIND_SLOTS cell.
    // Supports both in-place overwrites (`ov_idx < ov_len`) and in-capacity
    // transitions (`ov_idx == ov_len && ov_idx < ov_cap`).
    builder.switch_to_block(ov_check_blk);
    let ov = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 12);
    let ov_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
    builder.ins().brif(ov_nz, ov_hdr_blk, &[], slow_block, &[]);

    builder.switch_to_block(ov_hdr_blk);
    let ov_hdr = emit_arena_hdr(builder, state, ov);
    let ov_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
    let ov_cap = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ov_hdr, 20);
    let inline_cnt = builder.ins().iconst(types::I32, INLINE_PROP_SLOTS as i64);
    let ov_idx = builder.ins().isub(slot_idx, inline_cnt);
    let is_ov_tr = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, store_new_shape, 0);
    let ov_in_len = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
    let ov_at_len = builder.ins().icmp(IntCC::Equal, ov_idx, ov_len);
    let ov_in_cap = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_cap);
    let ov_tr_ok = builder.ins().band(ov_at_len, ov_in_cap);
    let ov_can_store = builder.ins().select(is_ov_tr, ov_tr_ok, ov_in_len);
    builder
        .ins()
        .brif(ov_can_store, ov_store_blk, &[], slow_block, &[]);

    builder.switch_to_block(ov_store_blk);
    let ov_idx_ptr = if state.ptr_ty == types::I32 {
        ov_idx
    } else {
        builder.ins().uextend(state.ptr_ty, ov_idx)
    };
    let ov_off = builder.ins().ishl_imm_s(ov_idx_ptr, 3);
    let ov_addr = builder.ins().iadd(ov_hdr, ov_off);
    builder
        .ins()
        .store(MemFlagsData::trusted(), new_val, ov_addr, 24);
    emit_arena_write_barrier(builder, state, ov, ov_hdr, new_val);
    let ov_upd_blk = builder.create_block();
    builder
        .ins()
        .brif(is_ov_tr, ov_upd_blk, &[], shape_done_blk, &[]);

    builder.switch_to_block(ov_upd_blk);
    let new_ov_len = builder.ins().iadd_imm_s(ov_idx, 1);
    builder
        .ins()
        .store(MemFlagsData::trusted(), new_ov_len, ov_hdr, 16);
    builder.ins().jump(shape_upd_blk, &[]);

    builder.switch_to_block(shape_upd_blk);
    let new_slot_len = builder.ins().iadd_imm_s(slot_idx, 1);
    builder.ins().store(
        MemFlagsData::trusted(),
        new_slot_len,
        hdr_ptr,
        (16 + INLINE_PROP_SLOTS * 8) as i32,
    );
    builder
        .ins()
        .store(MemFlagsData::trusted(), store_new_shape, hdr_ptr, 0);
    builder.ins().jump(shape_done_blk, &[]);

    builder.switch_to_block(shape_done_blk);
    state.bump_ic_hit(builder);
    builder.ins().jump(done_block, &[]);
}

/// Probes `MegaPropCache` for `hasOwnProperty(obj, key)` on a non-dict ordinary
/// `HeapKind::Object` (excluding `globalThis`) with an interned `HeapKind::String` key.
/// Returns `JsValue::bool` in `hit_done_blk`, or jumps to `slow_blk` on miss/guard fail.
#[allow(clippy::too_many_arguments)]
fn emit_mega_has_own_prop(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    obj_v: Value,
    key_v: Value,
    slow_blk: Block,
    hit_blk_ret: Block,
) {
    let global_this = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_this_bits) as i32,
    );
    let not_global = builder.ins().icmp(IntCC::NotEqual, obj_v, global_this);
    let base_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, mega_prop_cache_ptr) as i32,
    );
    let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
    let pre_ok = builder.ins().band(not_global, base_ok);
    let check_obj_blk = builder.create_block();
    builder
        .ins()
        .brif(pre_ok, check_obj_blk, &[], slow_blk, &[]);

    builder.switch_to_block(check_obj_blk);
    let forbidden = crate::gc::header::CellFlags::DICT_MODE.bits()
        | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
    let (_obj_cell, _obj_hdr, obj_shape) =
        emit_arena_object_hdr(builder, state, obj_v, slow_blk, forbidden);
    let (_key_cell, key_hdr) =
        emit_arena_kind_hdr(builder, state, key_v, STRING_HANDLE_PREFIX, slow_blk);
    let atom_plus_one = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), key_hdr, 8);
    let atom_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, atom_plus_one, 0);
    let probe_blk = builder.create_block();
    builder.ins().brif(atom_nz, probe_blk, &[], slow_blk, &[]);

    builder.switch_to_block(probe_blk);
    let hash_mul = builder
        .ins()
        .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
    let h1 = builder.ins().imul(obj_shape, hash_mul);
    let h2 = builder.ins().bxor(h1, atom_plus_one);
    let idx_i32 = builder
        .ins()
        .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK));
    let idx_ptr = if state.ptr_ty == types::I32 {
        idx_i32
    } else {
        builder.ins().uextend(state.ptr_ty, idx_i32)
    };
    let byte_off = builder.ins().ishl_imm_s(idx_ptr, 5);
    let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

    let cached_shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
    let cached_atom = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
    let slot_and_flags = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);
    let flags = builder.ins().ushr_imm_u(
        slot_and_flags,
        i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
    );

    let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, obj_shape);
    let at_ok = builder.ins().icmp(IntCC::Equal, cached_atom, atom_plus_one);
    let key_ok = builder.ins().band(sh_ok, at_ok);
    let classify_blk = builder.create_block();
    builder.ins().brif(key_ok, classify_blk, &[], slow_blk, &[]);

    builder.switch_to_block(classify_blk);
    let own_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_OWN_DATA));
    let is_own = builder.ins().icmp_imm_s(IntCC::NotEqual, own_bit, 0);
    let absent_mask =
        crate::vm::MegaPropEntry::FLAG_OWN_ABSENT | crate::vm::MegaPropEntry::FLAG_TRANSITION;
    let abs_bit = builder.ins().band_imm_s(flags, i64::from(absent_mask));
    let is_abs = builder.ins().icmp_imm_s(IntCC::NotEqual, abs_bit, 0);

    let true_blk = builder.create_block();
    let false_chk_blk = builder.create_block();
    let false_blk = builder.create_block();
    builder
        .ins()
        .brif(is_own, true_blk, &[], false_chk_blk, &[]);

    builder.switch_to_block(true_blk);
    let true_v = builder
        .ins()
        .iconst(types::I64, JsValue::from_bool(true).to_bits() as i64);
    state.bump_ic_hit(builder);
    builder.ins().jump(hit_blk_ret, &[BlockArg::Value(true_v)]);

    builder.switch_to_block(false_chk_blk);
    builder.ins().brif(is_abs, false_blk, &[], slow_blk, &[]);

    builder.switch_to_block(false_blk);
    let false_v = builder
        .ins()
        .iconst(types::I64, JsValue::from_bool(false).to_bits() as i64);
    state.bump_ic_hit(builder);
    builder.ins().jump(hit_blk_ret, &[BlockArg::Value(false_v)]);
}

const MAX_INLINE_DEPTH: u8 = 4;

/// Returns `true` if `proto` is a small, forward-only leaf function eligible for
/// speculative inline expansion inside a caller (no nested calls).
#[cfg(test)]
fn is_pure_inline_callee(proto: &FunctionProto) -> bool {
    is_pure_inline_callee_inner(proto, &|_| None, 0, &mut Vec::new()).0
}

/// Returns `true` if `proto` is eligible for speculative inline expansion, allowing
/// nested inline calls up to [`MAX_INLINE_DEPTH`] via `lookup_callee`.
fn is_pure_inline_callee_with_lookup<'a>(
    proto: &FunctionProto,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> bool {
    is_pure_inline_callee_inner(proto, lookup_callee, 0, &mut Vec::new()).0
}

/// Returns `(eligible, mutates_heap)` for `proto`.
/// Once `mutates_heap` becomes `true` (after `SetPrivate`, `SetPropIc`, or a mutating nested
/// call), only infallible tail ops are permitted so no deopt can occur after a heap store.
fn is_pure_inline_callee_inner<'a>(
    proto: &FunctionProto,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
    depth: u8,
    visited: &mut Vec<u32>,
) -> (bool, bool) {
    // Inlining a class constructor would skip its "without `new`" TypeError.
    if proto.is_generator
        || proto.is_async
        || proto.is_class_ctor
        || proto.has_rest
        || proto.arguments_reg.is_some()
        || proto.code.is_empty()
        || proto.code.len() > 80
        || proto.reg_count > 24
    {
        return (false, false);
    }
    let len = proto.code.len();
    let mut mutated = false;
    for (pc, op) in proto.code.iter().enumerate() {
        let pc_u32 = pc as u32;
        if mutated {
            let tail_ok = match *op {
                OpCode::LoadUndef { .. }
                | OpCode::LoadNull { .. }
                | OpCode::LoadBool { .. }
                | OpCode::LoadSmi { .. }
                | OpCode::Move { .. }
                | OpCode::Nop
                | OpCode::Return { .. } => true,
                OpCode::LoadThis { .. } => !proto.is_arrow,
                OpCode::LoadConst { idx, .. } => {
                    matches!(proto.constants.get(idx as usize), Some(Constant::Number(_)))
                }
                OpCode::Jump { target } => target > pc_u32 && (target as usize) < len,
                _ => false,
            };
            if !tail_ok {
                return (false, true);
            }
            continue;
        }
        let ok = match *op {
            OpCode::LoadUndef { .. }
            | OpCode::LoadNull { .. }
            | OpCode::LoadBool { .. }
            | OpCode::LoadSmi { .. }
            | OpCode::Move { .. }
            | OpCode::Nop => true,
            OpCode::LoadThis { .. } => !proto.is_arrow,
            OpCode::ThrowTypeError { .. } => true,
            OpCode::LoadConst { idx, .. } => {
                matches!(proto.constants.get(idx as usize), Some(Constant::Number(_)))
            }
            OpCode::LoadCtx { depth, .. } => depth <= 4,
            OpCode::Add { .. }
            | OpCode::Sub { .. }
            | OpCode::Mul { .. }
            | OpCode::Div { .. }
            | OpCode::Mod { .. }
            | OpCode::Neg { .. }
            | OpCode::Pos { .. }
            | OpCode::BitAnd { .. }
            | OpCode::BitOr { .. }
            | OpCode::BitXor { .. }
            | OpCode::BitNot { .. }
            | OpCode::Shl { .. }
            | OpCode::Shr { .. }
            | OpCode::UShr { .. }
            | OpCode::IncLocal { .. }
            | OpCode::DecLocal { .. }
            | OpCode::ToNumeric { .. }
            | OpCode::AddInt { .. }
            | OpCode::EqEq { .. }
            | OpCode::BangEq { .. }
            | OpCode::StrictEq { .. }
            | OpCode::StrictNe { .. }
            | OpCode::Lt { .. }
            | OpCode::LtEq { .. }
            | OpCode::Gt { .. }
            | OpCode::GtEq { .. }
            | OpCode::LessInt { .. }
            | OpCode::Not { .. }
            | OpCode::Typeof { .. }
            | OpCode::GetIndex { .. }
            | OpCode::Return { .. } => true,
            OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => target > pc_u32 && (target as usize) < len,
            OpCode::GetPropIc {
                name_idx, ic_idx, ..
            } => {
                let is_length = matches!(
                    proto.constants.get(name_idx as usize),
                    Some(Constant::String(s)) if s.as_ref() == "length"
                );
                let has_ic = proto.ic_slot(ic_idx as usize).is_some_and(|ic| {
                    !ic.entries().is_empty()
                        || ic.proto_entry().is_some_and(|e| {
                            e.getter.is_none()
                                && matches!(
                                    e.receiver_kind,
                                    crate::value::HeapKind::Object
                                        | crate::value::HeapKind::Array
                                        | crate::value::HeapKind::String
                                )
                                && e.holder_slot
                                    .checked_mul(8)
                                    .and_then(|v| i32::try_from(v).ok())
                                    .is_some()
                        })
                });
                is_length || has_ic
            }
            OpCode::GetSuperPropIc { ic_idx, .. } => {
                proto.ic_slot(ic_idx as usize).is_some_and(|ic| {
                    ic.proto_entry().is_some_and(|e| {
                        e.getter.is_none()
                            && e.receiver_kind == crate::value::HeapKind::Object
                            && e.holder_slot
                                .checked_mul(8)
                                .and_then(|v| i32::try_from(v).ok())
                                .is_some()
                    })
                })
            }
            OpCode::GetPrivate { ic_idx, .. } | OpCode::HasPrivate { ic_idx, .. } => proto
                .ic_slot(ic_idx as usize)
                .is_some_and(|ic| !ic.entries().is_empty()),
            OpCode::SetPrivate { ic_idx, .. } | OpCode::SetPropIc { ic_idx, .. } => {
                let ok = proto
                    .ic_slot(ic_idx as usize)
                    .is_some_and(|ic| !ic.entries().is_empty());
                if ok {
                    mutated = true;
                }
                ok
            }
            OpCode::Call { call_ic_idx, .. } | OpCode::CallMethod { call_ic_idx, .. } => {
                if depth >= MAX_INLINE_DEPTH {
                    false
                } else if let Some(crate::ic::CallTarget::JsProto { proto_id }) =
                    proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target)
                    && !visited.contains(&proto_id)
                    && let Some(view) = lookup_callee(proto_id)
                {
                    visited.push(proto_id);
                    let (nested_ok, nested_mut) =
                        is_pure_inline_callee_inner(view.proto, lookup_callee, depth + 1, visited);
                    visited.pop();
                    if nested_ok && nested_mut {
                        mutated = true;
                    }
                    nested_ok
                } else {
                    false
                }
            }
            _ => false,
        };
        if !ok {
            return (false, mutated);
        }
    }
    (true, mutated)
}

/// Emits a guarded inline expansion of a pure callee into fresh SSA variables.
///
/// Any return stores the result into `state.tmp_i64` and jumps to `done_blk`.
/// Any IC miss, unsupported tag, or overflow jumps directly to `slow_blk` before any
/// caller state is modified.
/// Loads the closure context arena offset (`fn_hdr + 12`) for an inlined getter/setter.
fn emit_inline_callee_ctx_off(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_bits: Value,
    slow_blk: Block,
) -> Value {
    let (_, fn_hdr) = emit_arena_kind_hdr(
        builder,
        state,
        callee_bits,
        FUNCTION_HANDLE_PREFIX,
        slow_blk,
    );
    builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12)
}

#[allow(clippy::too_many_arguments)]
fn emit_inlined_pure_callee(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_view: ProtoView<'_>,
    callee_proto_id: u32,
    call_pc: u32,
    this_v: Value,
    this_fact: Option<KnownObjFact>,
    callee_ctx_off: Option<Value>,
    arg_vals: &[Value],
    slow_blk: Block,
    done_blk: Block,
) {
    let deopt_prefix = [DeoptFrame {
        proto_id: state.caller_proto_id,
        resume_pc: call_pc,
    }];
    let mut visited = vec![callee_proto_id];
    emit_inlined_pure_callee_inner(
        builder,
        state,
        callee_view,
        callee_proto_id,
        this_v,
        this_fact,
        callee_ctx_off,
        arg_vals,
        0,
        &mut visited,
        &deopt_prefix,
        slow_blk,
        done_blk,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_inlined_pure_callee_inner(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_view: ProtoView<'_>,
    callee_proto_id: u32,
    this_v: Value,
    this_fact: Option<KnownObjFact>,
    callee_ctx_off: Option<Value>,
    arg_vals: &[Value],
    inline_depth: u8,
    visited_protos: &mut Vec<u32>,
    deopt_prefix: &[DeoptFrame],
    slow_blk: Block,
    done_blk: Block,
) {
    let callee = callee_view.proto;
    crate::jit::record_embedded_proto_id(
        &mut state.embedded_proto_ids.borrow_mut(),
        callee_proto_id,
    );
    let mut frames = Vec::with_capacity(deopt_prefix.len() + 1);
    frames.extend_from_slice(deopt_prefix);
    frames.push(DeoptFrame {
        proto_id: callee_proto_id,
        resume_pc: 0,
    });
    let inlined_site_id = state.record_deopt_site(frames);
    let orig_slow_blk = slow_blk;
    let inlined_slow_blk = builder.create_block();
    builder.set_cold_block(inlined_slow_blk);
    let slow_blk = inlined_slow_blk;
    let reg_count = callee.reg_count as usize;
    let mut vars = Vec::with_capacity(reg_count);
    for _ in 0..reg_count {
        vars.push(builder.declare_var(types::I64));
    }
    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    for (i, &var) in vars.iter().enumerate() {
        let init = arg_vals.get(i).copied().unwrap_or(undef_v);
        builder.def_var(var, init);
    }

    // Track registers that definitely hold `this_v` across forward-only branch joins.
    let mut sole_this_reg = vec![false; reg_count];
    if this_fact.is_some() {
        let mut seen_branch = false;
        let all_mask = RegSet::fill_all(reg_count);
        let mut uses = RegSet::new(reg_count);
        let mut defs = RegSet::new(reg_count);
        let mut ever_non_this_write = RegSet::new(reg_count);
        for op in callee.code.iter() {
            match *op {
                OpCode::Jump { .. }
                | OpCode::JumpIfFalse { .. }
                | OpCode::JumpIfTrue { .. }
                | OpCode::JumpIfNullish { .. }
                | OpCode::JumpIfUndef { .. } => {
                    seen_branch = true;
                }
                OpCode::LoadThis { dst } if !seen_branch => {
                    if let Some(slot) = sole_this_reg.get_mut(dst as usize) {
                        *slot = true;
                    }
                }
                _ => {
                    uses.clear();
                    defs.clear();
                    op_use_def(*op, &all_mask, &mut uses, &mut defs);
                    ever_non_this_write.union_with(&defs);
                }
            }
        }
        for (r, s) in sole_this_reg.iter_mut().enumerate() {
            if ever_non_this_write.contains(r) {
                *s = false;
            }
        }
    }

    // Create a block for every jump target in the callee.
    let mut target_blocks: Vec<Option<Block>> = vec![None; callee.code.len()];
    for op in callee.code.iter() {
        let target = match *op {
            OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => Some(target as usize),
            _ => None,
        };
        if let Some(t) = target
            && let Some(slot) = target_blocks.get_mut(t)
            && slot.is_none()
        {
            *slot = Some(builder.create_block());
        }
    }

    let read_local = |b: &mut FunctionBuilder<'_>, r: u16| -> Value {
        if let Some(&v) = vars.get(r as usize) {
            b.use_var(v)
        } else {
            b.ins().iconst(types::I64, TAG_UNDEFINED)
        }
    };
    let write_local = |b: &mut FunctionBuilder<'_>, r: u16, val: Value| {
        if let Some(&v) = vars.get(r as usize) {
            b.def_var(v, val);
        }
    };
    let unbox_num_or_slow = |b: &mut FunctionBuilder<'_>, v: Value| -> Value {
        let f_blk = b.create_block();
        let i_blk = b.create_block();
        let join_blk = b.create_block();
        let res_p = b.append_block_param(join_blk, types::F64);
        let _ = res_p;
        let tag_mask = b.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let masked = b.ins().band(v, tag_mask);
        let is_int = b.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
        let not_int_blk = b.create_block();
        b.ins().brif(is_int, i_blk, &[], not_int_blk, &[]);

        b.switch_to_block(i_blk);
        let low = b.ins().ireduce(types::I32, v);
        let fi = b.ins().fcvt_from_sint(types::F64, low);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(fi)]);

        b.switch_to_block(not_int_blk);
        let is_nan_boxed = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, masked, TAG_INT);
        b.ins().brif(is_nan_boxed, slow_blk, &[], f_blk, &[]);

        b.switch_to_block(f_blk);
        let ff = b.ins().bitcast(types::F64, MemFlagsData::new(), v);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(ff)]);

        b.switch_to_block(join_blk);
        b.block_params(join_blk)[0]
    };
    let unbox_i32_or_slow = |b: &mut FunctionBuilder<'_>, v: Value| -> Value {
        let i_blk = b.create_block();
        let f_blk = b.create_block();
        let join_blk = b.create_block();
        b.append_block_param(join_blk, types::I32);
        let tag_mask = b.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let masked = b.ins().band(v, tag_mask);
        let is_int = b.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
        let not_int_blk = b.create_block();
        b.ins().brif(is_int, i_blk, &[], not_int_blk, &[]);

        b.switch_to_block(i_blk);
        let low = b.ins().ireduce(types::I32, v);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(low)]);

        b.switch_to_block(not_int_blk);
        let is_nan_boxed = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, masked, TAG_INT);
        b.ins().brif(is_nan_boxed, slow_blk, &[], f_blk, &[]);

        b.switch_to_block(f_blk);
        let ff = b.ins().bitcast(types::F64, MemFlagsData::new(), v);
        let zero_f = b.ins().f64const(0.0);
        let max_u32_f = b.ins().f64const(4_294_967_295.0);
        let ge_zero = b.ins().fcmp(FloatCC::GreaterThanOrEqual, ff, zero_f);
        let le_max_u32 = b.ins().fcmp(FloatCC::LessThanOrEqual, ff, max_u32_f);
        let in_u32 = b.ins().band(ge_zero, le_max_u32);
        let f_u32_blk = b.create_block();
        let f_slow_blk = b.create_block();
        b.ins().brif(in_u32, f_u32_blk, &[], f_slow_blk, &[]);

        b.switch_to_block(f_u32_blk);
        let u32_bits = b.ins().fcvt_to_uint(types::I32, ff);
        b.ins().jump(
            join_blk,
            &[cranelift_codegen::ir::BlockArg::Value(u32_bits)],
        );

        b.switch_to_block(f_slow_blk);
        let fn_ptr = state.load_helper_fn(b, offset_of!(JitHelpers, to_int32));
        let inst = b.ins().call_indirect(state.sigs.to_int32, fn_ptr, &[ff]);
        let fi = b.inst_results(inst)[0];
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(fi)]);

        b.switch_to_block(join_blk);
        b.block_params(join_blk)[0]
    };
    let box_i32 = |b: &mut FunctionBuilder<'_>, v: Value| -> Value {
        let ext = b.ins().uextend(types::I64, v);
        let tag = b.ins().iconst(types::I64, TAG_INT);
        b.ins().bor(ext, tag)
    };
    let box_f64 = |b: &mut FunctionBuilder<'_>, f: Value| -> Value { state.box_f64(b, f) };
    let box_bool = |b: &mut FunctionBuilder<'_>, cond: Value| -> Value {
        let ext = b.ins().uextend(types::I64, cond);
        let tag = b.ins().iconst(types::I64, TAG_BOOL);
        b.ins().bor(ext, tag)
    };
    let emit_truthy = |b: &mut FunctionBuilder<'_>, v: Value| -> Value {
        let f_blk = b.create_block();
        let i_blk = b.create_block();
        let b_blk = b.create_block();
        let non_f_blk = b.create_block();
        let not_int_blk = b.create_block();
        let not_bool_blk = b.create_block();
        let join_blk = b.create_block();
        b.append_block_param(join_blk, types::I8);

        let tag_mask = b.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let masked = b.ins().band(v, tag_mask);
        let is_int = b.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
        b.ins().brif(is_int, i_blk, &[], not_int_blk, &[]);

        b.switch_to_block(i_blk);
        let low = b.ins().ireduce(types::I32, v);
        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, low, 0);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(nz)]);

        b.switch_to_block(not_int_blk);
        let is_bool = b.ins().icmp_imm_s(IntCC::Equal, masked, TAG_BOOL);
        b.ins().brif(is_bool, b_blk, &[], not_bool_blk, &[]);

        b.switch_to_block(b_blk);
        let low = b.ins().ireduce(types::I32, v);
        let nz = b.ins().icmp_imm_s(IntCC::NotEqual, low, 0);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(nz)]);

        b.switch_to_block(not_bool_blk);
        let is_nullish = b.ins().icmp_imm_s(IntCC::Equal, v, TAG_NULL);
        let is_undef = b.ins().icmp_imm_s(IntCC::Equal, v, TAG_UNDEFINED);
        let null_or_undef = b.ins().bor(is_nullish, is_undef);
        b.ins().brif(null_or_undef, non_f_blk, &[], f_blk, &[]);

        b.switch_to_block(non_f_blk);
        let zero = b.ins().iconst(types::I8, 0);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(zero)]);

        b.switch_to_block(f_blk);
        let is_handle = b
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, masked, TAG_HANDLE);
        let handle_blk = b.create_block();
        let handle_helper = b.create_block();
        let handle_true = b.create_block();
        let num_blk = b.create_block();
        b.ins().brif(is_handle, handle_blk, &[], num_blk, &[]);

        b.switch_to_block(handle_blk);
        let kind = state.handle_kind(b, v);
        let is_str = b.ins().icmp_imm_s(
            IntCC::Equal,
            kind,
            i64::from(crate::value::HeapKind::String as u8),
        );
        let is_bi = b.ins().icmp_imm_s(
            IntCC::Equal,
            kind,
            i64::from(crate::value::HeapKind::BigInt as u8),
        );
        let is_str_or_bigint = b.ins().bor(is_str, is_bi);
        b.ins()
            .brif(is_str_or_bigint, handle_helper, &[], handle_true, &[]);

        b.switch_to_block(handle_true);
        let one = b.ins().iconst(types::I8, 1);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(one)]);

        b.switch_to_block(handle_helper);
        let fn_ptr = state.load_helper_fn(b, offset_of!(JitHelpers, is_truthy));
        let inst = b
            .ins()
            .call_indirect(state.sigs.is_truthy, fn_ptr, &[state.ctx_ptr, v]);
        let res_i32 = b.inst_results(inst)[0];
        let res_b = b.ins().icmp_imm_s(IntCC::NotEqual, res_i32, 0);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(res_b)]);

        b.switch_to_block(num_blk);
        let ff = b.ins().bitcast(types::F64, MemFlagsData::new(), v);
        let zero_f = b.ins().f64const(0.0);
        let ordered = b.ins().fcmp(FloatCC::Ordered, ff, ff);
        let nz = b.ins().fcmp(FloatCC::NotEqual, ff, zero_f);
        let truthy = b.ins().band(ordered, nz);
        b.ins()
            .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(truthy)]);

        b.switch_to_block(join_blk);
        b.block_params(join_blk)[0]
    };

    let mut callee_facts: std::collections::HashMap<Value, KnownObjFact> =
        std::collections::HashMap::new();
    if let Some(tf) = this_fact {
        callee_facts.insert(this_v, tf);
    }
    let lookup_fact = |facts: &std::collections::HashMap<Value, KnownObjFact>,
                       obj_v: Value,
                       obj_reg: u16|
     -> Option<KnownObjFact> {
        facts.get(&obj_v).copied().or_else(|| {
            if sole_this_reg
                .get(obj_reg as usize)
                .copied()
                .unwrap_or(false)
            {
                this_fact
            } else {
                None
            }
        })
    };
    let mut terminated = false;
    for (pc, op) in callee.code.iter().enumerate() {
        if let Some(blk) = target_blocks.get(pc).copied().flatten() {
            if !terminated {
                builder.ins().jump(blk, &[]);
            }
            builder.switch_to_block(blk);
            callee_facts.clear();
            if let Some(tf) = this_fact {
                callee_facts.insert(this_v, tf);
            }
            terminated = false;
        }
        if terminated {
            continue;
        }
        match *op {
            OpCode::Nop => {}
            OpCode::LoadUndef { dst } => {
                let v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                write_local(builder, dst, v);
            }
            OpCode::LoadNull { dst } => {
                let v = builder.ins().iconst(types::I64, TAG_NULL);
                write_local(builder, dst, v);
            }
            OpCode::LoadBool { dst, val } => {
                let bits = if val { TAG_BOOL | 1 } else { TAG_BOOL };
                let v = builder.ins().iconst(types::I64, bits);
                write_local(builder, dst, v);
            }
            OpCode::LoadSmi { dst, val } => {
                let v = builder
                    .ins()
                    .iconst(types::I64, TAG_INT | (u64::from(val as u32) as i64));
                write_local(builder, dst, v);
            }
            OpCode::LoadConst { dst, idx } => {
                if let Some(Constant::Number(n)) = callee.constants.get(idx as usize) {
                    let v = builder.ins().iconst(types::I64, n.to_bits() as i64);
                    write_local(builder, dst, v);
                } else if let Some(Constant::String(_)) = callee.constants.get(idx as usize)
                    && let Some(bits) = callee
                        .const_str_bits
                        .get(idx as usize)
                        .copied()
                        .filter(|&b| b != 0)
                {
                    let v = builder.ins().iconst(types::I64, bits as i64);
                    write_local(builder, dst, v);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                }
            }
            OpCode::LoadThis { dst } => {
                write_local(builder, dst, this_v);
            }
            OpCode::ThrowTypeError { .. } => {
                builder.ins().jump(slow_blk, &[]);
                terminated = true;
            }
            OpCode::LoadCtx { dst, depth, slot } => {
                if let Some(start_off) = callee_ctx_off
                    && depth <= 4
                {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                    let mut cur_off = start_off;
                    let cur_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_off, 0);
                    let start_ok = builder.ins().band(arena_ok, cur_nz);
                    let mut cur_blk = builder.create_block();
                    builder.ins().brif(start_ok, cur_blk, &[], slow_blk, &[]);
                    for _ in 0..depth {
                        builder.switch_to_block(cur_blk);
                        let hdr = emit_arena_hdr(builder, state, cur_off);
                        let parent_off =
                            builder
                                .ins()
                                .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                        let parent_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, parent_off, 0);
                        let next_blk = builder.create_block();
                        builder.ins().brif(parent_ok, next_blk, &[], slow_blk, &[]);
                        cur_off = parent_off;
                        cur_blk = next_blk;
                    }
                    builder.switch_to_block(cur_blk);
                    let ctx_hdr = emit_arena_hdr(builder, state, cur_off);
                    let ctx_len =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                    let slot_ok = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThan,
                        ctx_len,
                        i64::from(slot),
                    );
                    let hit_blk = builder.create_block();
                    builder.ins().brif(slot_ok, hit_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(hit_blk);
                    let raw_val = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        ctx_hdr,
                        (16 + u32::from(slot) * 8) as i32,
                    );
                    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, raw_val, TAG_EMPTY);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(is_empty, slow_blk, &[], ok_blk, &[]);
                    builder.switch_to_block(ok_blk);
                    write_local(builder, dst, raw_val);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                }
            }
            OpCode::Move { dst, src } => {
                let v = read_local(builder, src);
                write_local(builder, dst, v);
            }
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                let va = read_local(builder, a);
                let vb = read_local(builder, b);
                let smi_a = state.is_int(builder, va);
                let smi_b = state.is_int(builder, vb);
                let both_smi = builder.ins().band(smi_a, smi_b);
                let smi_blk = builder.create_block();
                let float_blk = builder.create_block();
                let join_blk = builder.create_block();
                builder.append_block_param(join_blk, types::I64);
                builder.ins().brif(both_smi, smi_blk, &[], float_blk, &[]);

                builder.switch_to_block(smi_blk);
                let ia = builder.ins().ireduce(types::I32, va);
                let ib = builder.ins().ireduce(types::I32, vb);
                let (res, ovf) = builder.ins().sadd_overflow(ia, ib);
                let ok_blk = builder.create_block();
                builder.ins().brif(ovf, float_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let boxed_i = box_i32(builder, res);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_i)]);

                builder.switch_to_block(float_blk);
                let fa = unbox_num_or_slow(builder, va);
                let fb = unbox_num_or_slow(builder, vb);
                let fres = builder.ins().fadd(fa, fb);
                let boxed_f = box_f64(builder, fres);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_f)]);

                builder.switch_to_block(join_blk);
                let out_v = builder.block_params(join_blk)[0];
                write_local(builder, dst, out_v);
            }
            OpCode::Sub { dst, a, b } => {
                let va = read_local(builder, a);
                let vb = read_local(builder, b);
                let smi_a = state.is_int(builder, va);
                let smi_b = state.is_int(builder, vb);
                let both_smi = builder.ins().band(smi_a, smi_b);
                let smi_blk = builder.create_block();
                let float_blk = builder.create_block();
                let join_blk = builder.create_block();
                builder.append_block_param(join_blk, types::I64);
                builder.ins().brif(both_smi, smi_blk, &[], float_blk, &[]);

                builder.switch_to_block(smi_blk);
                let ia = builder.ins().ireduce(types::I32, va);
                let ib = builder.ins().ireduce(types::I32, vb);
                let (res, ovf) = builder.ins().ssub_overflow(ia, ib);
                let ok_blk = builder.create_block();
                builder.ins().brif(ovf, float_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let boxed_i = box_i32(builder, res);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_i)]);

                builder.switch_to_block(float_blk);
                let fa = unbox_num_or_slow(builder, va);
                let fb = unbox_num_or_slow(builder, vb);
                let fres = builder.ins().fsub(fa, fb);
                let boxed_f = box_f64(builder, fres);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_f)]);

                builder.switch_to_block(join_blk);
                let out_v = builder.block_params(join_blk)[0];
                write_local(builder, dst, out_v);
            }
            OpCode::Mul { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let res = builder.ins().fmul(fa, fb);
                let boxed = box_f64(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::Div { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let res = builder.ins().fdiv(fa, fb);
                let boxed = box_f64(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::Mod { dst, a, b } => {
                let va = read_local(builder, a);
                let vb = read_local(builder, b);
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let ma = builder.ins().band(va, tag_mask);
                let mb = builder.ins().band(vb, tag_mask);
                let is_a_int = builder.ins().icmp_imm_s(IntCC::Equal, ma, TAG_INT);
                let is_b_int = builder.ins().icmp_imm_s(IntCC::Equal, mb, TAG_INT);
                let both_int = builder.ins().band(is_a_int, is_b_int);
                let int_blk = builder.create_block();
                builder.ins().brif(both_int, int_blk, &[], slow_blk, &[]);
                builder.switch_to_block(int_blk);
                let ia = builder.ins().ireduce(types::I32, va);
                let ib = builder.ins().ireduce(types::I32, vb);
                let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, ib, 0);
                let is_min = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, ia, i64::from(i32::MIN));
                let is_neg1 = builder.ins().icmp_imm_s(IntCC::Equal, ib, -1);
                let is_overflow = builder.ins().band(is_min, is_neg1);
                let bad = builder.ins().bor(is_zero, is_overflow);
                let ok_blk = builder.create_block();
                builder.ins().brif(bad, slow_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let rem = builder.ins().srem(ia, ib);
                let rem_zero = builder.ins().icmp_imm_s(IntCC::Equal, rem, 0);
                let ia_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, ia, 0);
                let neg_zero = builder.ins().band(rem_zero, ia_neg);
                let box_blk = builder.create_block();
                builder.ins().brif(neg_zero, slow_blk, &[], box_blk, &[]);
                builder.switch_to_block(box_blk);
                let boxed = box_i32(builder, rem);
                write_local(builder, dst, boxed);
            }
            OpCode::Neg { dst, src } => {
                let v = read_local(builder, src);
                let f = unbox_num_or_slow(builder, v);
                let res = builder.ins().fneg(f);
                let boxed = box_f64(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::Pos { dst, src } => {
                let v = read_local(builder, src);
                let f = unbox_num_or_slow(builder, v);
                let boxed = box_f64(builder, f);
                write_local(builder, dst, boxed);
            }
            OpCode::BitAnd { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let res = builder.ins().band(ia, ib);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::BitOr { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let res = builder.ins().bor(ia, ib);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::BitXor { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let res = builder.ins().bxor(ia, ib);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::BitNot { dst, src } => {
                let v = read_local(builder, src);
                let ia = unbox_i32_or_slow(builder, v);
                let res = builder.ins().bnot(ia);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::Shl { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let mask = builder.ins().iconst(types::I32, 31);
                let sh = builder.ins().band(ib, mask);
                let res = builder.ins().ishl(ia, sh);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::Shr { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let mask = builder.ins().iconst(types::I32, 31);
                let sh = builder.ins().band(ib, mask);
                let res = builder.ins().sshr(ia, sh);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::UShr { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let mask = builder.ins().iconst(types::I32, 31);
                let sh = builder.ins().band(ib, mask);
                let res = builder.ins().ushr(ia, sh);
                // Values >= 2^31 have the sign bit set as i32; box them as f64 per ECMA-262.
                let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0);
                let f64_blk = builder.create_block();
                let smi_blk = builder.create_block();
                let join_blk = builder.create_block();
                builder.append_block_param(join_blk, types::I64);
                builder.ins().brif(is_neg, f64_blk, &[], smi_blk, &[]);
                builder.switch_to_block(f64_blk);
                let f = builder.ins().fcvt_from_uint(types::F64, res);
                let boxed_f = box_f64(builder, f);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_f)]);
                builder.switch_to_block(smi_blk);
                let boxed_i = box_i32(builder, res);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(boxed_i)]);
                builder.switch_to_block(join_blk);
                let out_v = builder.block_params(join_blk)[0];
                write_local(builder, dst, out_v);
            }
            OpCode::IncLocal { dst } => {
                let v = read_local(builder, dst);
                let ia = unbox_i32_or_slow(builder, v);
                let one = builder.ins().iconst(types::I32, 1);
                let (res, overflow) = builder.ins().sadd_overflow(ia, one);
                let ok_blk = builder.create_block();
                builder.ins().brif(overflow, slow_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::DecLocal { dst } => {
                let v = read_local(builder, dst);
                let ia = unbox_i32_or_slow(builder, v);
                let one = builder.ins().iconst(types::I32, 1);
                let (res, overflow) = builder.ins().ssub_overflow(ia, one);
                let ok_blk = builder.create_block();
                builder.ins().brif(overflow, slow_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let boxed = box_i32(builder, res);
                write_local(builder, dst, boxed);
            }
            OpCode::ToNumeric { dst, src } => {
                let v = read_local(builder, src);
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let masked = builder.ins().band(v, tag_mask);
                let is_num =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, masked, TAG_INT);
                let ok_blk = builder.create_block();
                builder.ins().brif(is_num, ok_blk, &[], slow_blk, &[]);
                builder.switch_to_block(ok_blk);
                if dst != src {
                    write_local(builder, dst, v);
                }
            }
            OpCode::Lt { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let cond = builder.ins().fcmp(FloatCC::LessThan, fa, fb);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::LtEq { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let cond = builder.ins().fcmp(FloatCC::LessThanOrEqual, fa, fb);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::Gt { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let cond = builder.ins().fcmp(FloatCC::GreaterThan, fa, fb);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::GtEq { dst, a, b } => {
                let va = read_local(builder, a);
                let fa = unbox_num_or_slow(builder, va);
                let vb = read_local(builder, b);
                let fb = unbox_num_or_slow(builder, vb);
                let cond = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, fa, fb);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::LessInt { dst, a, b } => {
                let va = read_local(builder, a);
                let ia = unbox_i32_or_slow(builder, va);
                let vb = read_local(builder, b);
                let ib = unbox_i32_or_slow(builder, vb);
                let cond = builder.ins().icmp(IntCC::SignedLessThan, ia, ib);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::EqEq { dst, a, b } | OpCode::BangEq { dst, a, b } => {
                let is_ne = matches!(*op, OpCode::BangEq { .. });
                let va = read_local(builder, a);
                let vb = read_local(builder, b);
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let ma = builder.ins().band(va, tag_mask);
                let mb = builder.ins().band(vb, tag_mask);
                let a_int = builder.ins().icmp_imm_s(IntCC::Equal, ma, TAG_INT);
                let b_int = builder.ins().icmp_imm_s(IntCC::Equal, mb, TAG_INT);
                let both_int = builder.ins().band(a_int, b_int);
                let int_blk = builder.create_block();
                builder.ins().brif(both_int, int_blk, &[], slow_blk, &[]);
                builder.switch_to_block(int_blk);
                let cc = if is_ne { IntCC::NotEqual } else { IntCC::Equal };
                let cond = builder.ins().icmp(cc, va, vb);
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::StrictEq { dst, a, b } | OpCode::StrictNe { dst, a, b } => {
                let is_ne = matches!(*op, OpCode::StrictNe { .. });
                let va = read_local(builder, a);
                let vb = read_local(builder, b);
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let ma = builder.ins().band(va, tag_mask);
                let mb = builder.ins().band(vb, tag_mask);
                let a_int = builder.ins().icmp_imm_s(IntCC::Equal, ma, TAG_INT);
                let b_int = builder.ins().icmp_imm_s(IntCC::Equal, mb, TAG_INT);
                let both_int = builder.ins().band(a_int, b_int);
                let a_f64 = builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, ma, TAG_INT);
                let b_f64 = builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, mb, TAG_INT);
                let a_num = builder.ins().bor(a_int, a_f64);
                let b_num = builder.ins().bor(b_int, b_f64);
                let both_num = builder.ins().band(a_num, b_num);

                let int_blk = builder.create_block();
                let not_both_int = builder.create_block();
                let num_blk = builder.create_block();
                let non_num_blk = builder.create_block();
                builder.set_cold_block(non_num_blk);
                let bits_eq_blk = builder.create_block();
                let bits_ne_blk = builder.create_block();
                let join_blk = builder.create_block();
                builder.append_block_param(join_blk, types::I8);

                builder
                    .ins()
                    .brif(both_int, int_blk, &[], not_both_int, &[]);

                builder.switch_to_block(int_blk);
                let int_cc = if is_ne { IntCC::NotEqual } else { IntCC::Equal };
                let int_cond = builder.ins().icmp(int_cc, va, vb);
                builder.ins().jump(
                    join_blk,
                    &[cranelift_codegen::ir::BlockArg::Value(int_cond)],
                );

                builder.switch_to_block(not_both_int);
                builder.ins().brif(both_num, num_blk, &[], non_num_blk, &[]);

                builder.switch_to_block(num_blk);
                let fa = unbox_num_or_slow(builder, va);
                let fb = unbox_num_or_slow(builder, vb);
                let eq_f = builder.ins().fcmp(FloatCC::Equal, fa, fb);
                let num_cond = if is_ne {
                    builder.ins().bxor_imm_s(eq_f, 1)
                } else {
                    eq_f
                };
                builder.ins().jump(
                    join_blk,
                    &[cranelift_codegen::ir::BlockArg::Value(num_cond)],
                );

                builder.switch_to_block(non_num_blk);
                let bits_eq = builder.ins().icmp(IntCC::Equal, va, vb);
                builder
                    .ins()
                    .brif(bits_eq, bits_eq_blk, &[], bits_ne_blk, &[]);

                builder.switch_to_block(bits_eq_blk);
                let eq_res = builder.ins().iconst(types::I8, i64::from(!is_ne));
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(eq_res)]);

                builder.switch_to_block(bits_ne_blk);
                let pa = builder.ins().ushr_imm_s(va, 32);
                let pb = builder.ins().ushr_imm_s(vb, 32);
                let a_str = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, pa, STRING_HANDLE_PREFIX);
                let b_str = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, pb, STRING_HANDLE_PREFIX);
                let both_str = builder.ins().band(a_str, b_str);
                let a_bi = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, pa, BIGINT_HANDLE_PREFIX);
                let b_bi = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, pb, BIGINT_HANDLE_PREFIX);
                let both_bi = builder.ins().band(a_bi, b_bi);
                let str_chk_blk = builder.create_block();
                let not_both_str_blk = builder.create_block();
                let ne_ok_blk = builder.create_block();
                builder
                    .ins()
                    .brif(both_str, str_chk_blk, &[], not_both_str_blk, &[]);

                builder.switch_to_block(not_both_str_blk);
                builder.ins().brif(both_bi, slow_blk, &[], ne_ok_blk, &[]);

                builder.switch_to_block(str_chk_blk);
                let (_a_off, a_hdr) =
                    emit_arena_kind_hdr(builder, state, va, STRING_HANDLE_PREFIX, slow_blk);
                let (_b_off, b_hdr) =
                    emit_arena_kind_hdr(builder, state, vb, STRING_HANDLE_PREFIX, slow_blk);
                let len_a = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), a_hdr, 12);
                let len_b = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), b_hdr, 12);
                let same_len = builder.ins().icmp(IntCC::Equal, len_a, len_b);
                let same_len_blk = builder.create_block();
                builder
                    .ins()
                    .brif(same_len, same_len_blk, &[], ne_ok_blk, &[]);

                builder.switch_to_block(same_len_blk);
                let len_zero = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 0);
                let nz_blk = builder.create_block();
                builder.ins().brif(len_zero, bits_eq_blk, &[], nz_blk, &[]);

                builder.switch_to_block(nz_blk);
                emit_inline_flat_ascii_str_eq(
                    builder,
                    state,
                    a_hdr,
                    b_hdr,
                    len_a,
                    bits_eq_blk,
                    ne_ok_blk,
                    slow_blk,
                );

                builder.switch_to_block(ne_ok_blk);
                let ne_res = builder.ins().iconst(types::I8, i64::from(is_ne));
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(ne_res)]);

                builder.switch_to_block(join_blk);
                let cond = builder.block_params(join_blk)[0];
                let boxed = box_bool(builder, cond);
                write_local(builder, dst, boxed);
            }
            OpCode::Not { dst, src } => {
                let v = read_local(builder, src);
                let t = emit_truthy(builder, v);
                let inv = builder.ins().bxor_imm_s(t, 1);
                let boxed = box_bool(builder, inv);
                write_local(builder, dst, boxed);
            }
            OpCode::Typeof { dst, src } => {
                let v = read_local(builder, src);
                let join_blk = builder.create_block();
                builder.append_block_param(join_blk, types::I64);
                let load_typeof = |b: &mut FunctionBuilder<'_>, idx: usize| -> Value {
                    b.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        (offset_of!(JitContext, typeof_bits) + idx * 8) as i32,
                    )
                };
                let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_UNDEFINED);
                let next = builder.create_block();
                let u_blk = builder.create_block();
                builder.ins().brif(is_undef, u_blk, &[], next, &[]);
                builder.switch_to_block(u_blk);
                let uv = load_typeof(builder, 0);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(uv)]);

                builder.switch_to_block(next);
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_NULL);
                let n_blk = builder.create_block();
                let next2 = builder.create_block();
                builder.ins().brif(is_null, n_blk, &[], next2, &[]);
                builder.switch_to_block(n_blk);
                let nv = load_typeof(builder, 7);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(nv)]);

                builder.switch_to_block(next2);
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let masked = builder.ins().band(v, tag_mask);
                let is_bool = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_BOOL);
                let b_blk = builder.create_block();
                let next3 = builder.create_block();
                builder.ins().brif(is_bool, b_blk, &[], next3, &[]);
                builder.switch_to_block(b_blk);
                let bv = load_typeof(builder, 1);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(bv)]);

                builder.switch_to_block(next3);
                let is_int = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
                let is_float = builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThan, masked, TAG_INT);
                let is_num = builder.ins().bor(is_int, is_float);
                let num_blk = builder.create_block();
                let next4 = builder.create_block();
                builder.ins().brif(is_num, num_blk, &[], next4, &[]);
                builder.switch_to_block(num_blk);
                let numv = load_typeof(builder, 2);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(numv)]);

                builder.switch_to_block(next4);
                let shift_32 = builder.ins().iconst(types::I64, 32);
                let prefix = builder.ins().ushr(v, shift_32);
                let is_str = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                let str_blk = builder.create_block();
                let next5 = builder.create_block();
                builder.ins().brif(is_str, str_blk, &[], next5, &[]);
                builder.switch_to_block(str_blk);
                let strv = load_typeof(builder, 3);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(strv)]);

                builder.switch_to_block(next5);
                let is_obj = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, OBJECT_HANDLE_PREFIX);
                let is_arr = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                let is_obj_or_arr = builder.ins().bor(is_obj, is_arr);
                let obj_blk = builder.create_block();
                let next6 = builder.create_block();
                builder.ins().brif(is_obj_or_arr, obj_blk, &[], next6, &[]);
                builder.switch_to_block(obj_blk);
                let objv = load_typeof(builder, 7);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(objv)]);

                builder.switch_to_block(next6);
                let is_fn = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
                let fn_blk = builder.create_block();
                builder.ins().brif(is_fn, fn_blk, &[], slow_blk, &[]);
                builder.switch_to_block(fn_blk);
                let fnv = load_typeof(builder, 6);
                builder
                    .ins()
                    .jump(join_blk, &[cranelift_codegen::ir::BlockArg::Value(fnv)]);

                builder.switch_to_block(join_blk);
                let res = builder.block_params(join_blk)[0];
                write_local(builder, dst, res);
            }
            OpCode::Jump { target } => {
                if let Some(blk) = target_blocks.get(target as usize).copied().flatten() {
                    builder.ins().jump(blk, &[]);
                    terminated = true;
                }
            }
            OpCode::JumpIfFalse { cond, target } => {
                if let Some(t_blk) = target_blocks.get(target as usize).copied().flatten() {
                    let vc = read_local(builder, cond);
                    let t = emit_truthy(builder, vc);
                    let fall = builder.create_block();
                    builder.ins().brif(t, fall, &[], t_blk, &[]);
                    builder.switch_to_block(fall);
                }
            }
            OpCode::JumpIfTrue { cond, target } => {
                if let Some(t_blk) = target_blocks.get(target as usize).copied().flatten() {
                    let vc = read_local(builder, cond);
                    let t = emit_truthy(builder, vc);
                    let fall = builder.create_block();
                    builder.ins().brif(t, t_blk, &[], fall, &[]);
                    builder.switch_to_block(fall);
                }
            }
            OpCode::JumpIfNullish { val, target } => {
                if let Some(t_blk) = target_blocks.get(target as usize).copied().flatten() {
                    let v = read_local(builder, val);
                    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_NULL);
                    let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_UNDEFINED);
                    let is_nullish = builder.ins().bor(is_null, is_undef);
                    let fall = builder.create_block();
                    builder.ins().brif(is_nullish, t_blk, &[], fall, &[]);
                    builder.switch_to_block(fall);
                }
            }
            OpCode::JumpIfUndef { val, target } => {
                if let Some(t_blk) = target_blocks.get(target as usize).copied().flatten() {
                    let v = read_local(builder, val);
                    let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_UNDEFINED);
                    let fall = builder.create_block();
                    builder.ins().brif(is_undef, t_blk, &[], fall, &[]);
                    builder.switch_to_block(fall);
                }
            }
            OpCode::GetPropIc {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let obj_v = read_local(builder, obj);
                let is_length = matches!(
                    callee.constants.get(name_idx as usize),
                    Some(Constant::String(s)) if s.as_ref() == "length"
                );
                let prop_done = builder.create_block();
                builder.append_block_param(prop_done, types::I64);
                if is_length {
                    const TYPEOF_LENGTHS: [i64; 8] = [9, 7, 6, 6, 6, 6, 8, 6];
                    for (idx, &len_val) in TYPEOF_LENGTHS.iter().enumerate() {
                        let tb = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            state.ctx_ptr,
                            (offset_of!(JitContext, typeof_bits) + idx * 8) as i32,
                        );
                        let eq = builder.ins().icmp(IntCC::Equal, obj_v, tb);
                        let hit_b = builder.create_block();
                        let next_b = builder.create_block();
                        builder.ins().brif(eq, hit_b, &[], next_b, &[]);
                        builder.switch_to_block(hit_b);
                        let smi = builder.ins().iconst(types::I64, TAG_INT | len_val);
                        builder
                            .ins()
                            .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(smi)]);
                        builder.switch_to_block(next_b);
                    }
                    let (_arr_off, arr_hdr) =
                        emit_arena_kind_hdr(builder, state, obj_v, ARRAY_HANDLE_PREFIX, slow_blk);
                    let meta_shape =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 0);
                    let meta_len =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
                    let arr_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                    let inline_tag = builder
                        .ins()
                        .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                    let is_vec = builder.ins().icmp(IntCC::Equal, meta_shape, arr_tag);
                    let is_inline = builder.ins().icmp(IntCC::Equal, meta_shape, inline_tag);
                    let is_arr = builder.ins().bor(is_vec, is_inline);
                    let len_ok = builder.ins().icmp_imm_s(
                        IntCC::UnsignedLessThanOrEqual,
                        meta_len,
                        i64::from(i32::MAX),
                    );
                    let arr_ok = builder.ins().band(is_arr, len_ok);
                    let arr_hit = builder.create_block();
                    builder.ins().brif(arr_ok, arr_hit, &[], slow_blk, &[]);
                    builder.switch_to_block(arr_hit);
                    let smi = box_i32(builder, meta_len);
                    builder
                        .ins()
                        .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(smi)]);
                } else if let Some(ic) = callee.ic_slot(ic_idx as usize) {
                    let entries = ic.entries();
                    let proto_ic = ic.proto_entry().filter(|e| {
                        e.getter.is_none()
                            && matches!(
                                e.receiver_kind,
                                crate::value::HeapKind::Object
                                    | crate::value::HeapKind::Array
                                    | crate::value::HeapKind::String
                                    | crate::value::HeapKind::RegExp
                                    | crate::value::HeapKind::DataView
                                    | crate::value::HeapKind::TypedArray
                            )
                            && e.holder_slot
                                .checked_mul(8)
                                .and_then(|v| i32::try_from(v).ok())
                                .is_some()
                    });
                    let proto_b = if !entries.is_empty() && proto_ic.is_some() {
                        Some(builder.create_block())
                    } else {
                        None
                    };
                    let fact_entry = if !entries.is_empty() {
                        lookup_fact(&callee_facts, obj_v, obj).and_then(|fact| {
                            entries
                                .iter()
                                .find(|e| e.shape == fact.shape)
                                .map(|e| (fact, *e))
                        })
                    } else {
                        None
                    };
                    let own_miss = proto_b.unwrap_or(slow_blk);
                    if let Some((fact, entry)) = fact_entry {
                        let slot = emit_arena_slot_addr(
                            builder,
                            state,
                            fact.cell_idx,
                            fact.hdr_ptr,
                            entry.slot,
                            slow_blk,
                        );
                        let val = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            slot.hdr,
                            slot.off,
                        );
                        state.bump_ic_hit(builder);
                        builder
                            .ins()
                            .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(val)]);
                    } else if !entries.is_empty() {
                        let mono_record = entries.len() == 1 && proto_ic.is_none();
                        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
                            builder,
                            state,
                            obj_v,
                            own_miss,
                            crate::gc::header::CellFlags::DICT_MODE.bits()
                                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE
                                    .bits(),
                        );
                        let actual_len = builder.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            hdr_ptr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        for entry in entries {
                            let Some(_byte_off) = entry
                                .slot
                                .checked_mul(8)
                                .and_then(|v| i32::try_from(v).ok())
                            else {
                                continue;
                            };
                            let want_shape =
                                builder.ins().iconst(types::I32, i64::from(entry.shape.0));
                            let slot_const =
                                builder.ins().iconst(types::I32, i64::from(entry.slot));
                            let shape_ok =
                                builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                            let slot_ok =
                                builder
                                    .ins()
                                    .icmp(IntCC::UnsignedLessThan, slot_const, actual_len);
                            let hit = builder.ins().band(shape_ok, slot_ok);
                            let hit_b = builder.create_block();
                            let next_b = builder.create_block();
                            builder.ins().brif(hit, hit_b, &[], next_b, &[]);
                            builder.switch_to_block(hit_b);
                            let slot = emit_arena_slot_addr(
                                builder, state, cell_off, hdr_ptr, entry.slot, own_miss,
                            );
                            let val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                slot.hdr,
                                slot.off,
                            );
                            if mono_record {
                                callee_facts.insert(
                                    obj_v,
                                    KnownObjFact {
                                        shape: entry.shape,
                                        cell_idx: cell_off,
                                        hdr_ptr,
                                        not_proto_frozen: false,
                                    },
                                );
                            }
                            state.bump_ic_hit(builder);
                            builder
                                .ins()
                                .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(val)]);
                            builder.switch_to_block(next_b);
                        }
                        builder.ins().jump(own_miss, &[]);
                    }
                    if let Some(entry) = proto_ic {
                        if let Some(pb) = proto_b {
                            builder.switch_to_block(pb);
                        }
                        let reload_ps = (entry.receiver_kind == crate::value::HeapKind::Object
                            && entry.getter.is_none())
                        .then_some(entry.proto_shape)
                        .flatten();
                        let reload_proto_b = reload_ps.map(|_| builder.create_block());
                        let proto_miss_blk = reload_proto_b.unwrap_or(slow_blk);
                        let live_ic_ptr = (entry.receiver_kind == crate::value::HeapKind::Object)
                            .then(|| callee_view.live_proto_ic_addr(ic_idx))
                            .flatten()
                            .map(|addr| builder.ins().iconst(state.ptr_ty, addr as i64));
                        let ver_ok = if let Some(lp) = live_ic_ptr {
                            let cell_ptr = builder.ins().load(
                                state.ptr_ty,
                                MemFlagsData::trusted(),
                                lp,
                                offset_of!(crate::ic::LiveProtoIc, cell_ptr) as i32,
                            );
                            let cur_ver = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                cell_ptr,
                                0,
                            );
                            let want_ver = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                lp,
                                offset_of!(crate::ic::LiveProtoIc, expected_version) as i32,
                            );
                            builder.ins().icmp(IntCC::Equal, cur_ver, want_ver)
                        } else if let Some(guard) = entry.cell.as_ref() {
                            let cell_ptr = builder
                                .ins()
                                .iconst(state.ptr_ty, guard.version_ptr() as i64);
                            let cur_ver = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                cell_ptr,
                                0,
                            );
                            state.record_validity_cell(guard);
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64)
                        } else {
                            builder.ins().iconst(types::I8, 1)
                        };
                        let recv_b = builder.create_block();
                        builder.ins().brif(ver_ok, recv_b, &[], proto_miss_blk, &[]);
                        builder.switch_to_block(recv_b);
                        let holder_check = builder.create_block();
                        match entry.receiver_kind {
                            crate::value::HeapKind::Object => {
                                let (recv_hdr, recv_shape) = if let Some(fact) =
                                    lookup_fact(&callee_facts, obj_v, obj)
                                {
                                    let fs =
                                        builder.ins().iconst(types::I32, i64::from(fact.shape.0));
                                    (fact.hdr_ptr, fs)
                                } else {
                                    let (_recv_off, hdr, shape) = emit_arena_object_hdr(
                                        builder,
                                        state,
                                        obj_v,
                                        slow_blk,
                                        crate::gc::header::CellFlags::DICT_MODE.bits()
                                            | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE
                                                .bits(),
                                    );
                                    (hdr, shape)
                                };
                                let want_shape = if let Some(lp) = live_ic_ptr {
                                    builder.ins().load(
                                        types::I32,
                                        MemFlagsData::trusted(),
                                        lp,
                                        offset_of!(crate::ic::LiveProtoIc, receiver_shape) as i32,
                                    )
                                } else {
                                    builder
                                        .ins()
                                        .iconst(types::I32, i64::from(entry.receiver_shape.0))
                                };
                                let shape_ok =
                                    builder.ins().icmp(IntCC::Equal, recv_shape, want_shape);
                                let recv_proto = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    recv_hdr,
                                    8,
                                );
                                let want_proto = if let Some(lp) = live_ic_ptr {
                                    let live_want = builder.ins().load(
                                        types::I32,
                                        MemFlagsData::trusted(),
                                        lp,
                                        offset_of!(crate::ic::LiveProtoIc, expected_proto_idx)
                                            as i32,
                                    );
                                    let is_none = builder.ins().icmp_imm_s(
                                        IntCC::Equal,
                                        live_want,
                                        i64::from(FAST_META_NO_PROTO),
                                    );
                                    let zero = builder.ins().iconst(types::I32, 0);
                                    builder.ins().select(is_none, zero, live_want)
                                } else {
                                    let want_proto_idx =
                                        entry.expected_proto.map_or(0, |h| h.index());
                                    builder.ins().iconst(types::I32, i64::from(want_proto_idx))
                                };
                                let proto_ok =
                                    builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                                let ok = builder.ins().band(shape_ok, proto_ok);
                                builder
                                    .ins()
                                    .brif(ok, holder_check, &[], proto_miss_blk, &[]);
                            }
                            crate::value::HeapKind::Array => {
                                let (_off, hdr) = emit_arena_kind_hdr(
                                    builder,
                                    state,
                                    obj_v,
                                    ARRAY_HANDLE_PREFIX,
                                    slow_blk,
                                );
                                let proto =
                                    builder
                                        .ins()
                                        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                                let want_proto = builder.ins().iconst(
                                    types::I32,
                                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                                );
                                let proto_ok = builder.ins().icmp(IntCC::Equal, proto, want_proto);
                                let props_len_ptr = builder.ins().load(
                                    state.ptr_ty,
                                    MemFlagsData::trusted(),
                                    state.ctx_ptr,
                                    offset_of!(JitContext, array_props_len_ptr) as i32,
                                );
                                let props_len = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    props_len_ptr,
                                    0,
                                );
                                let no_props = builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0);
                                let ok = builder.ins().band(proto_ok, no_props);
                                builder.ins().brif(ok, holder_check, &[], slow_blk, &[]);
                            }
                            crate::value::HeapKind::String => {
                                let shift_32 = builder.ins().iconst(types::I64, 32);
                                let prefix = builder.ins().ushr(obj_v, shift_32);
                                let want_prefix =
                                    builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                                let prefix_ok =
                                    builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                                let realm_proto = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    state.ctx_ptr,
                                    offset_of!(JitContext, string_proto_idx) as i32,
                                );
                                let want_proto = builder.ins().iconst(
                                    types::I32,
                                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                                );
                                let proto_ok =
                                    builder.ins().icmp(IntCC::Equal, realm_proto, want_proto);
                                let ok = builder.ins().band(prefix_ok, proto_ok);
                                builder.ins().brif(ok, holder_check, &[], slow_blk, &[]);
                            }
                            crate::value::HeapKind::RegExp | crate::value::HeapKind::DataView => {
                                let want_kind_prefix =
                                    if entry.receiver_kind == crate::value::HeapKind::DataView {
                                        DATA_VIEW_HANDLE_PREFIX
                                    } else {
                                        REGEXP_HANDLE_PREFIX
                                    };
                                let (_off, hdr) = emit_arena_kind_hdr(
                                    builder,
                                    state,
                                    obj_v,
                                    want_kind_prefix,
                                    slow_blk,
                                );
                                let proto =
                                    builder
                                        .ins()
                                        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                                let want_proto = builder.ins().iconst(
                                    types::I32,
                                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                                );
                                let proto_ok = builder.ins().icmp(IntCC::Equal, proto, want_proto);
                                let props_len_ptr = builder.ins().load(
                                    state.ptr_ty,
                                    MemFlagsData::trusted(),
                                    state.ctx_ptr,
                                    offset_of!(JitContext, array_props_len_ptr) as i32,
                                );
                                let props_len = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    props_len_ptr,
                                    0,
                                );
                                let no_props = builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0);
                                let ok = builder.ins().band(proto_ok, no_props);
                                builder.ins().brif(ok, holder_check, &[], slow_blk, &[]);
                            }
                            crate::value::HeapKind::TypedArray => {
                                let (_recv_off, recv_hdr) = emit_arena_kind_hdr(
                                    builder,
                                    state,
                                    obj_v,
                                    TYPED_ARRAY_HANDLE_PREFIX,
                                    slow_blk,
                                );
                                let ta_tag = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    recv_hdr,
                                    0,
                                );
                                let want_tag = builder
                                    .ins()
                                    .iconst(types::I32, i64::from(entry.receiver_shape.0));
                                let tag_ok = builder.ins().icmp(IntCC::Equal, ta_tag, want_tag);
                                let recv_proto = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    recv_hdr,
                                    8,
                                );
                                let want_proto = builder.ins().iconst(
                                    types::I32,
                                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                                );
                                let proto_ok =
                                    builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                                let props_len_ptr = builder.ins().load(
                                    state.ptr_ty,
                                    MemFlagsData::trusted(),
                                    state.ctx_ptr,
                                    offset_of!(JitContext, array_props_len_ptr) as i32,
                                );
                                let props_len = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    props_len_ptr,
                                    0,
                                );
                                let no_props = builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0);
                                let tag_proto_ok = builder.ins().band(tag_ok, proto_ok);
                                let ok = builder.ins().band(tag_proto_ok, no_props);
                                builder.ins().brif(ok, holder_check, &[], slow_blk, &[]);
                            }
                            _ => {
                                builder.ins().jump(slow_blk, &[]);
                            }
                        }
                        builder.switch_to_block(holder_check);
                        if let Some(lp) = live_ic_ptr {
                            let live_gpid = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                lp,
                                offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                            );
                            let not_getter = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                live_gpid,
                                i64::from(u32::MAX as i32),
                            );
                            let holder_idx_check = builder.create_block();
                            builder
                                .ins()
                                .brif(not_getter, holder_idx_check, &[], slow_blk, &[]);

                            builder.switch_to_block(holder_idx_check);
                            let holder_off_i32 = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                lp,
                                offset_of!(crate::ic::LiveProtoIc, holder_idx) as i32,
                            );
                            let arena_ok =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                            let holder_ok_off =
                                builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
                            let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
                            let holder_load = builder.create_block();
                            builder
                                .ins()
                                .brif(holder_addr_ok, holder_load, &[], slow_blk, &[]);

                            builder.switch_to_block(holder_load);
                            let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                            let holder_flags = builder.ins().load(
                                types::I8,
                                MemFlagsData::trusted(),
                                holder_hdr,
                                7,
                            );
                            let dict_bit = builder.ins().band_imm_s(
                                holder_flags,
                                i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                            );
                            let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                            let holder_len = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                holder_hdr,
                                (16 + INLINE_PROP_SLOTS * 8) as i32,
                            );
                            let slot_val = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                lp,
                                offset_of!(crate::ic::LiveProtoIc, holder_slot) as i32,
                            );
                            let slot_ok =
                                builder
                                    .ins()
                                    .icmp(IntCC::UnsignedLessThan, slot_val, holder_len);
                            let holder_ok = builder.ins().band(not_dict, slot_ok);
                            let holder_hit = builder.create_block();
                            builder
                                .ins()
                                .brif(holder_ok, holder_hit, &[], slow_blk, &[]);

                            builder.switch_to_block(holder_hit);
                            let is_inline = builder.ins().icmp_imm_s(
                                IntCC::UnsignedLessThan,
                                slot_val,
                                INLINE_PROP_SLOTS as i64,
                            );
                            let inline_blk = builder.create_block();
                            let overflow_blk = builder.create_block();
                            let loaded_blk = builder.create_block();
                            builder.append_block_param(loaded_blk, types::I64);
                            builder
                                .ins()
                                .brif(is_inline, inline_blk, &[], overflow_blk, &[]);

                            builder.switch_to_block(inline_blk);
                            let slot_off_i32 = builder.ins().ishl_imm_s(slot_val, 3);
                            let slot_off = if state.ptr_ty == types::I32 {
                                slot_off_i32
                            } else {
                                builder.ins().uextend(state.ptr_ty, slot_off_i32)
                            };
                            let inl_ptr = builder.ins().iadd(holder_hdr, slot_off);
                            let inl_val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                inl_ptr,
                                16,
                            );
                            builder.ins().jump(
                                loaded_blk,
                                &[cranelift_codegen::ir::BlockArg::Value(inl_val)],
                            );

                            builder.switch_to_block(overflow_blk);
                            let ov = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                holder_hdr,
                                12,
                            );
                            let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                            let overflow_hdr_blk = builder.create_block();
                            builder
                                .ins()
                                .brif(ov_ok, overflow_hdr_blk, &[], slow_blk, &[]);

                            builder.switch_to_block(overflow_hdr_blk);
                            let ov_hdr = emit_arena_hdr(builder, state, ov);
                            let ov_len =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                            let ov_idx = builder
                                .ins()
                                .iadd_imm_s(slot_val, -(INLINE_PROP_SLOTS as i64));
                            let ov_idx_ok =
                                builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
                            let overflow_load_blk = builder.create_block();
                            builder
                                .ins()
                                .brif(ov_idx_ok, overflow_load_blk, &[], slow_blk, &[]);

                            builder.switch_to_block(overflow_load_blk);
                            let ov_off_i32 = builder.ins().ishl_imm_s(ov_idx, 3);
                            let ov_off = if state.ptr_ty == types::I32 {
                                ov_off_i32
                            } else {
                                builder.ins().uextend(state.ptr_ty, ov_off_i32)
                            };
                            let ov_ptr = builder.ins().iadd(ov_hdr, ov_off);
                            let ov_val =
                                builder
                                    .ins()
                                    .load(types::I64, MemFlagsData::trusted(), ov_ptr, 24);
                            builder.ins().jump(
                                loaded_blk,
                                &[cranelift_codegen::ir::BlockArg::Value(ov_val)],
                            );

                            builder.switch_to_block(loaded_blk);
                            let val = builder.block_params(loaded_blk)[0];
                            state.bump_ic_hit(builder);
                            builder
                                .ins()
                                .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(val)]);
                        } else {
                            let holder_idx_val = entry.holder_handle.index();
                            if holder_idx_val == 0 {
                                builder.ins().jump(proto_miss_blk, &[]);
                            } else {
                                let arena_ok =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                                let holder_load = builder.create_block();
                                builder
                                    .ins()
                                    .brif(arena_ok, holder_load, &[], slow_blk, &[]);
                                builder.switch_to_block(holder_load);
                                let holder_off_i32 =
                                    builder.ins().iconst(types::I32, i64::from(holder_idx_val));
                                let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                                let holder_flags = builder.ins().load(
                                    types::I8,
                                    MemFlagsData::trusted(),
                                    holder_hdr,
                                    7,
                                );
                                let dict_bit = builder.ins().band_imm_s(
                                    holder_flags,
                                    i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                                );
                                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                                let holder_len = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    holder_hdr,
                                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                                );
                                let slot_const = builder
                                    .ins()
                                    .iconst(types::I32, i64::from(entry.holder_slot));
                                let slot_ok = builder.ins().icmp(
                                    IntCC::UnsignedLessThan,
                                    slot_const,
                                    holder_len,
                                );
                                let ok = builder.ins().band(not_dict, slot_ok);
                                let hit_b = builder.create_block();
                                builder.ins().brif(ok, hit_b, &[], slow_blk, &[]);
                                builder.switch_to_block(hit_b);
                                let slot = emit_arena_slot_addr(
                                    builder,
                                    state,
                                    holder_off_i32,
                                    holder_hdr,
                                    entry.holder_slot,
                                    slow_blk,
                                );
                                let val = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    slot.hdr,
                                    slot.off,
                                );
                                state.bump_ic_hit(builder);
                                builder.ins().jump(
                                    prop_done,
                                    &[cranelift_codegen::ir::BlockArg::Value(val)],
                                );
                            }
                        }
                        if let (Some(rp_b), Some(ps)) = (reload_proto_b, reload_ps) {
                            builder.switch_to_block(rp_b);
                            let (_r_off, r_hdr, r_shape) = emit_arena_object_hdr(
                                builder,
                                state,
                                obj_v,
                                slow_blk,
                                crate::gc::header::CellFlags::DICT_MODE.bits()
                                    | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE
                                        .bits(),
                            );
                            let r_shape_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                r_shape,
                                i64::from(entry.receiver_shape.0),
                            );
                            let r_proto =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), r_hdr, 8);
                            let has_proto = builder.ins().icmp_imm_s(IntCC::NotEqual, r_proto, 0);
                            let arena_ok =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                            let rp_ok1 = builder.ins().band(r_shape_ok, has_proto);
                            let rp_ok = builder.ins().band(rp_ok1, arena_ok);
                            let rp_load = builder.create_block();
                            builder.ins().brif(rp_ok, rp_load, &[], slow_blk, &[]);
                            builder.switch_to_block(rp_load);
                            let p_hdr = emit_arena_hdr(builder, state, r_proto);
                            let p_flags =
                                builder
                                    .ins()
                                    .load(types::I8, MemFlagsData::trusted(), p_hdr, 7);
                            let p_dict = builder.ins().band_imm_s(
                                p_flags,
                                i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                            );
                            let p_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, p_dict, 0);
                            let p_shape =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), p_hdr, 0);
                            let p_shape_ok =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::Equal, p_shape, i64::from(ps.0));
                            let p_len = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                p_hdr,
                                (16 + INLINE_PROP_SLOTS * 8) as i32,
                            );
                            let p_slot_ok = builder.ins().icmp_imm_s(
                                IntCC::UnsignedGreaterThan,
                                p_len,
                                i64::from(entry.holder_slot),
                            );
                            let p_ok1 = builder.ins().band(p_not_dict, p_shape_ok);
                            let p_ok = builder.ins().band(p_ok1, p_slot_ok);
                            let rp_hit = builder.create_block();
                            builder.ins().brif(p_ok, rp_hit, &[], slow_blk, &[]);
                            builder.switch_to_block(rp_hit);
                            let slot = emit_arena_slot_addr(
                                builder,
                                state,
                                r_proto,
                                p_hdr,
                                entry.holder_slot,
                                slow_blk,
                            );
                            let val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                slot.hdr,
                                slot.off,
                            );
                            state.bump_ic_hit(builder);
                            builder
                                .ins()
                                .jump(prop_done, &[cranelift_codegen::ir::BlockArg::Value(val)]);
                        }
                    } else if entries.is_empty() {
                        builder.ins().jump(slow_blk, &[]);
                    }
                } else {
                    builder.ins().jump(slow_blk, &[]);
                }
                builder.switch_to_block(prop_done);
                let val = builder.block_params(prop_done)[0];
                write_local(builder, dst, val);
            }
            OpCode::GetIndex { dst, obj, key } => {
                let obj_v = read_local(builder, obj);
                let key_v = read_local(builder, key);
                let (_arr_off, arr_hdr) =
                    emit_arena_kind_hdr(builder, state, obj_v, ARRAY_HANDLE_PREFIX, slow_blk);
                let len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
                let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
                let len_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, len, i64::from(u32::MAX as i32));
                let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
                let key_tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let key_masked = builder.ins().band(key_v, key_tag_mask);
                let is_int = builder.ins().icmp_imm_s(IntCC::Equal, key_masked, TAG_INT);
                let idx_i32 = builder.ins().ireduce(types::I32, key_v);
                let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, idx_i32, len);
                let ok1 = builder.ins().band(is_arr, is_int);
                let ok2 = builder.ins().band(ok1, len_ok);
                let ok3 = builder.ins().band(ok2, ptr_ok);
                let ok = builder.ins().band(ok3, in_bounds);
                let hit_b = builder.create_block();
                builder.ins().brif(ok, hit_b, &[], slow_blk, &[]);
                builder.switch_to_block(hit_b);
                let idx_ext = builder.ins().uextend(state.ptr_ty, idx_i32);
                let byte_off = builder.ins().ishl_imm_s(idx_ext, 3);
                let elem_ptr = builder.ins().iadd(data_ptr, byte_off);
                let val = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_EMPTY);
                let done_idx = builder.create_block();
                builder.ins().brif(is_empty, slow_blk, &[], done_idx, &[]);
                builder.switch_to_block(done_idx);
                write_local(builder, dst, val);
            }
            OpCode::GetPrivate {
                dst, obj, ic_idx, ..
            } => {
                let entries = callee
                    .ic_slot(ic_idx as usize)
                    .map(|ic| ic.entries())
                    .unwrap_or(&[]);
                if entries.is_empty() {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                } else {
                    let obj_v = read_local(builder, obj);
                    if let Some(fact) = lookup_fact(&callee_facts, obj_v, obj)
                        && let Some(entry) = entries.iter().find(|e| e.shape == fact.shape)
                    {
                        let val = if (entry.slot as usize) < INLINE_PROP_SLOTS {
                            builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                fact.hdr_ptr,
                                (16 + entry.slot * 8) as i32,
                            )
                        } else {
                            let slot = emit_arena_slot_addr(
                                builder,
                                state,
                                fact.cell_idx,
                                fact.hdr_ptr,
                                entry.slot,
                                slow_blk,
                            );
                            builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                slot.hdr,
                                slot.off,
                            )
                        };
                        state.bump_ic_hit(builder);
                        write_local(builder, dst, val);
                    } else {
                        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
                            builder,
                            state,
                            obj_v,
                            slow_blk,
                            crate::gc::header::CellFlags::DICT_MODE.bits(),
                        );
                        let slot_len = builder.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            hdr_ptr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        let priv_done = builder.create_block();
                        builder.append_block_param(priv_done, types::I64);
                        for entry in entries {
                            let shape_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                actual_shape,
                                i64::from(entry.shape.0 as i32),
                            );
                            let in_range = builder.ins().icmp_imm_s(
                                IntCC::UnsignedGreaterThan,
                                slot_len,
                                i64::from(entry.slot),
                            );
                            let hit = builder.ins().band(shape_ok, in_range);
                            let hit_b = builder.create_block();
                            let next_b = builder.create_block();
                            builder.ins().brif(hit, hit_b, &[], next_b, &[]);
                            builder.switch_to_block(hit_b);
                            let slot = emit_arena_slot_addr(
                                builder, state, cell_off, hdr_ptr, entry.slot, slow_blk,
                            );
                            let val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                slot.hdr,
                                slot.off,
                            );
                            state.bump_ic_hit(builder);
                            builder
                                .ins()
                                .jump(priv_done, &[cranelift_codegen::ir::BlockArg::Value(val)]);
                            builder.switch_to_block(next_b);
                        }
                        builder.ins().jump(slow_blk, &[]);
                        builder.switch_to_block(priv_done);
                        let val = builder.block_params(priv_done)[0];
                        write_local(builder, dst, val);
                    }
                }
            }
            OpCode::HasPrivate {
                dst, obj, ic_idx, ..
            } => {
                let entries = callee
                    .ic_slot(ic_idx as usize)
                    .map(|ic| ic.entries())
                    .unwrap_or(&[]);
                if entries.is_empty() {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                } else {
                    let obj_v = read_local(builder, obj);
                    if let Some(fact) = lookup_fact(&callee_facts, obj_v, obj)
                        && let Some(entry) = entries.iter().find(|e| e.shape == fact.shape)
                    {
                        let present = builder.ins().iconst(
                            types::I64,
                            crate::value::JsValue::from_bool(entry.slot != u32::MAX).to_bits()
                                as i64,
                        );
                        state.bump_ic_hit(builder);
                        write_local(builder, dst, present);
                    } else {
                        let (_cell_off, _hdr_ptr, actual_shape) = emit_arena_object_hdr(
                            builder,
                            state,
                            obj_v,
                            slow_blk,
                            crate::gc::header::CellFlags::DICT_MODE.bits(),
                        );
                        let has_done = builder.create_block();
                        builder.append_block_param(has_done, types::I64);
                        for entry in entries {
                            let shape_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                actual_shape,
                                i64::from(entry.shape.0 as i32),
                            );
                            let hit_b = builder.create_block();
                            let next_b = builder.create_block();
                            builder.ins().brif(shape_ok, hit_b, &[], next_b, &[]);
                            builder.switch_to_block(hit_b);
                            let present = builder.ins().iconst(
                                types::I64,
                                crate::value::JsValue::from_bool(entry.slot != u32::MAX).to_bits()
                                    as i64,
                            );
                            state.bump_ic_hit(builder);
                            builder
                                .ins()
                                .jump(has_done, &[cranelift_codegen::ir::BlockArg::Value(present)]);
                            builder.switch_to_block(next_b);
                        }
                        builder.ins().jump(slow_blk, &[]);
                        builder.switch_to_block(has_done);
                        let val = builder.block_params(has_done)[0];
                        write_local(builder, dst, val);
                    }
                }
            }
            OpCode::SetPrivate {
                obj, val, ic_idx, ..
            } => {
                let entries = callee
                    .ic_slot(ic_idx as usize)
                    .map(|ic| ic.entries())
                    .unwrap_or(&[]);
                if entries.is_empty() {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                } else {
                    let obj_v = read_local(builder, obj);
                    let val_v = read_local(builder, val);
                    if let Some(fact) = lookup_fact(&callee_facts, obj_v, obj)
                        && let Some(entry) = entries.iter().find(|e| e.shape == fact.shape)
                    {
                        if (entry.slot as usize) < INLINE_PROP_SLOTS {
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                val_v,
                                fact.hdr_ptr,
                                (16 + entry.slot * 8) as i32,
                            );
                            emit_arena_write_barrier(
                                builder,
                                state,
                                fact.cell_idx,
                                fact.hdr_ptr,
                                val_v,
                            );
                        } else {
                            let slot = emit_arena_slot_addr(
                                builder,
                                state,
                                fact.cell_idx,
                                fact.hdr_ptr,
                                entry.slot,
                                slow_blk,
                            );
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
                            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
                        }
                        state.bump_ic_hit(builder);
                    } else {
                        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
                            builder,
                            state,
                            obj_v,
                            slow_blk,
                            crate::gc::header::CellFlags::DICT_MODE.bits(),
                        );
                        let slot_len = builder.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            hdr_ptr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        let set_done = builder.create_block();
                        for entry in entries {
                            let shape_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                actual_shape,
                                i64::from(entry.shape.0 as i32),
                            );
                            let in_range = builder.ins().icmp_imm_s(
                                IntCC::UnsignedGreaterThan,
                                slot_len,
                                i64::from(entry.slot),
                            );
                            let hit = builder.ins().band(shape_ok, in_range);
                            let hit_b = builder.create_block();
                            let next_b = builder.create_block();
                            builder.ins().brif(hit, hit_b, &[], next_b, &[]);
                            builder.switch_to_block(hit_b);
                            let slot = emit_arena_slot_addr(
                                builder, state, cell_off, hdr_ptr, entry.slot, slow_blk,
                            );
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
                            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
                            state.bump_ic_hit(builder);
                            builder.ins().jump(set_done, &[]);
                            builder.switch_to_block(next_b);
                        }
                        builder.ins().jump(slow_blk, &[]);
                        builder.switch_to_block(set_done);
                    }
                }
            }
            OpCode::SetPropIc {
                obj, val, ic_idx, ..
            } => {
                let entries = callee
                    .ic_slot(ic_idx as usize)
                    .map(|ic| ic.entries())
                    .unwrap_or(&[]);
                if entries.is_empty() {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                } else {
                    let obj_v = read_local(builder, obj);
                    let val_v = read_local(builder, val);
                    let forbidden = crate::gc::header::CellFlags::DICT_MODE.bits()
                        | crate::gc::header::CellFlags::IS_PROTOTYPE.bits()
                        | crate::gc::header::CellFlags::FROZEN.bits()
                        | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                    if let Some(fact) = lookup_fact(&callee_facts, obj_v, obj)
                        && let Some(entry) = entries.iter().find(|e| e.shape == fact.shape)
                    {
                        if !fact.not_proto_frozen {
                            let flags = builder.ins().load(
                                types::I8,
                                MemFlagsData::trusted(),
                                fact.hdr_ptr,
                                7,
                            );
                            let extra_bits = builder.ins().band_imm_s(
                                flags,
                                i64::from(
                                    crate::gc::header::CellFlags::IS_PROTOTYPE.bits()
                                        | crate::gc::header::CellFlags::FROZEN.bits(),
                                ),
                            );
                            let ok = builder.ins().icmp_imm_s(IntCC::Equal, extra_bits, 0);
                            let store_b = builder.create_block();
                            builder.ins().brif(ok, store_b, &[], slow_blk, &[]);
                            builder.switch_to_block(store_b);
                        }
                        if (entry.slot as usize) < INLINE_PROP_SLOTS {
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                val_v,
                                fact.hdr_ptr,
                                (16 + entry.slot * 8) as i32,
                            );
                            emit_arena_write_barrier(
                                builder,
                                state,
                                fact.cell_idx,
                                fact.hdr_ptr,
                                val_v,
                            );
                        } else {
                            let slot = emit_arena_slot_addr(
                                builder,
                                state,
                                fact.cell_idx,
                                fact.hdr_ptr,
                                entry.slot,
                                slow_blk,
                            );
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
                            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
                        }
                        state.bump_ic_hit(builder);
                    } else {
                        let (cell_off, hdr_ptr, actual_shape) =
                            emit_arena_object_hdr(builder, state, obj_v, slow_blk, forbidden);
                        let slot_len = builder.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            hdr_ptr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        let set_done = builder.create_block();
                        for entry in entries {
                            let shape_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                actual_shape,
                                i64::from(entry.shape.0 as i32),
                            );
                            let in_range = builder.ins().icmp_imm_s(
                                IntCC::UnsignedGreaterThan,
                                slot_len,
                                i64::from(entry.slot),
                            );
                            let hit = builder.ins().band(shape_ok, in_range);
                            let hit_b = builder.create_block();
                            let next_b = builder.create_block();
                            builder.ins().brif(hit, hit_b, &[], next_b, &[]);
                            builder.switch_to_block(hit_b);
                            let slot = emit_arena_slot_addr(
                                builder, state, cell_off, hdr_ptr, entry.slot, slow_blk,
                            );
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
                            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
                            state.bump_ic_hit(builder);
                            builder.ins().jump(set_done, &[]);
                            builder.switch_to_block(next_b);
                        }
                        builder.ins().jump(slow_blk, &[]);
                        builder.switch_to_block(set_done);
                    }
                }
            }
            OpCode::GetSuperPropIc {
                dst, home, ic_idx, ..
            } => {
                let entry_opt = callee
                    .ic_slot(ic_idx as usize)
                    .and_then(|ic| ic.proto_entry())
                    .filter(|e| {
                        e.getter.is_none()
                            && e.receiver_kind == crate::value::HeapKind::Object
                            && e.holder_slot
                                .checked_mul(8)
                                .and_then(|v| i32::try_from(v).ok())
                                .is_some()
                    });
                let live_ic_addr = callee_view.live_proto_ic_addr(ic_idx);
                if let (Some(entry), Some(live_addr)) = (entry_opt, live_ic_addr) {
                    let home_v = read_local(builder, home);
                    let lp = builder.ins().iconst(state.ptr_ty, live_addr as i64);
                    let cell_ptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, cell_ptr) as i32,
                    );
                    let cur_ver =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                    let want_ver = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, expected_version) as i32,
                    );
                    let ver_ok = builder.ins().icmp(IntCC::Equal, cur_ver, want_ver);
                    let recv_check = builder.create_block();
                    builder.ins().brif(ver_ok, recv_check, &[], slow_blk, &[]);

                    builder.switch_to_block(recv_check);
                    let (_home_off, home_hdr, home_shape) = emit_arena_object_hdr(
                        builder,
                        state,
                        home_v,
                        slow_blk,
                        crate::gc::header::CellFlags::DICT_MODE.bits(),
                    );
                    let want_shape = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, receiver_shape) as i32,
                    );
                    let shape_ok = builder.ins().icmp(IntCC::Equal, home_shape, want_shape);
                    let home_proto =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), home_hdr, 8);
                    let live_want = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, expected_proto_idx) as i32,
                    );
                    let is_none = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        live_want,
                        i64::from(FAST_META_NO_PROTO),
                    );
                    let zero = builder.ins().iconst(types::I32, 0);
                    let want_proto = builder.ins().select(is_none, zero, live_want);
                    let proto_ok = builder.ins().icmp(IntCC::Equal, home_proto, want_proto);
                    let home_ok = builder.ins().band(shape_ok, proto_ok);
                    let getter_check = builder.create_block();
                    builder
                        .ins()
                        .brif(home_ok, getter_check, &[], slow_blk, &[]);

                    builder.switch_to_block(getter_check);
                    let live_gpid = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                    );
                    let not_getter = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        live_gpid,
                        i64::from(u32::MAX as i32),
                    );
                    let holder_idx_check = builder.create_block();
                    builder
                        .ins()
                        .brif(not_getter, holder_idx_check, &[], slow_blk, &[]);

                    builder.switch_to_block(holder_idx_check);
                    let holder_off_i32 = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, holder_idx) as i32,
                    );
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                    let holder_ok_off =
                        builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
                    let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
                    let holder_load = builder.create_block();
                    builder
                        .ins()
                        .brif(holder_addr_ok, holder_load, &[], slow_blk, &[]);

                    builder.switch_to_block(holder_load);
                    let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                    let holder_flags =
                        builder
                            .ins()
                            .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
                    let dict_bit = builder.ins().band_imm_s(
                        holder_flags,
                        i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                    );
                    let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                    let holder_len = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        holder_hdr,
                        (16 + INLINE_PROP_SLOTS * 8) as i32,
                    );
                    let slot_val = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, holder_slot) as i32,
                    );
                    let slot_ok = builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, slot_val, holder_len);
                    let same_slot = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        slot_val,
                        i64::from(entry.holder_slot),
                    );
                    let holder_ok = builder.ins().band(not_dict, slot_ok);
                    let holder_ok = builder.ins().band(holder_ok, same_slot);
                    let holder_hit = builder.create_block();
                    builder
                        .ins()
                        .brif(holder_ok, holder_hit, &[], slow_blk, &[]);

                    builder.switch_to_block(holder_hit);
                    let slot = emit_arena_slot_addr(
                        builder,
                        state,
                        holder_off_i32,
                        holder_hdr,
                        entry.holder_slot,
                        slow_blk,
                    );
                    let loaded_val =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                    state.bump_ic_hit(builder);
                    write_local(builder, dst, loaded_val);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                }
            }
            OpCode::Call {
                dst,
                callee: callee_reg,
                base,
                argc,
                call_ic_idx,
            }
            | OpCode::CallMethod {
                dst,
                callee: callee_reg,
                base,
                argc,
                call_ic_idx,
                ..
            } => {
                let this_reg_opt = match *op {
                    OpCode::CallMethod { this_reg, .. } => Some(this_reg),
                    _ => None,
                };
                let target_pid_opt =
                    callee
                        .call_ics
                        .get(call_ic_idx as usize)
                        .and_then(|ic| match ic.target {
                            crate::ic::CallTarget::JsProto { proto_id } => Some(proto_id),
                            _ => None,
                        });
                if inline_depth < MAX_INLINE_DEPTH
                    && let Some(target_pid) = target_pid_opt
                    && !visited_protos.contains(&target_pid)
                    && let Some(nested_view) = (state.lookup_callee)(target_pid)
                    && {
                        visited_protos.push(target_pid);
                        let ok = is_pure_inline_callee_inner(
                            nested_view.proto,
                            state.lookup_callee,
                            inline_depth + 1,
                            visited_protos,
                        )
                        .0;
                        visited_protos.pop();
                        ok
                    }
                {
                    let nested_callee_v = read_local(builder, callee_reg);
                    let (_fn_off, fn_hdr) = emit_arena_kind_hdr(
                        builder,
                        state,
                        nested_callee_v,
                        FUNCTION_HANDLE_PREFIX,
                        slow_blk,
                    );
                    let actual_pid =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
                    let fn_flags =
                        builder
                            .ins()
                            .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
                    let direct_bit = builder
                        .ins()
                        .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
                    let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
                    let pid_ok =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, actual_pid, i64::from(target_pid));
                    let fn_state = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        fn_hdr,
                        FN_STATE_OFFSET,
                    );
                    let fn_realm_idx = builder
                        .ins()
                        .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
                    let ctx_realm_idx = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, realm_index) as i32,
                    );
                    let same_realm = builder
                        .ins()
                        .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
                    let fn_ok = builder.ins().band(is_direct, pid_ok);
                    let fn_ok = builder.ins().band(fn_ok, same_realm);
                    let nested_body_blk = builder.create_block();
                    let nested_done_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(fn_ok, nested_body_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(nested_body_blk);
                    let nested_ctx_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
                    let (nested_this_raw, nested_this_fact) = if let Some(t_reg) = this_reg_opt {
                        let tv = read_local(builder, t_reg);
                        let tf = lookup_fact(&callee_facts, tv, t_reg);
                        (tv, tf)
                    } else {
                        (builder.ins().iconst(types::I64, TAG_UNDEFINED), None)
                    };
                    let nested_effective_this = if nested_view.proto.is_strict {
                        nested_this_raw
                    } else {
                        let is_undef =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, nested_this_raw, TAG_UNDEFINED);
                        let is_null =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, nested_this_raw, TAG_NULL);
                        let is_nullish = builder.ins().bor(is_undef, is_null);
                        let global_this_bits = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            state.ctx_ptr,
                            offset_of!(JitContext, global_this_bits) as i32,
                        );
                        let has_global = builder.ins().icmp_imm_s(
                            IntCC::NotEqual,
                            global_this_bits,
                            TAG_UNDEFINED,
                        );
                        let coerce_this = builder.ins().band(is_nullish, has_global);
                        builder
                            .ins()
                            .select(coerce_this, global_this_bits, nested_this_raw)
                    };
                    let mut nested_args = Vec::with_capacity(usize::from(argc));
                    for i in 0..argc {
                        nested_args.push(read_local(builder, base + i));
                    }
                    let mut nested_prefix = Vec::with_capacity(deopt_prefix.len() + 1);
                    nested_prefix.extend_from_slice(deopt_prefix);
                    nested_prefix.push(DeoptFrame {
                        proto_id: callee_proto_id,
                        resume_pc: pc as u32,
                    });
                    visited_protos.push(target_pid);
                    emit_inlined_pure_callee_inner(
                        builder,
                        state,
                        nested_view,
                        target_pid,
                        nested_effective_this,
                        nested_this_fact,
                        Some(nested_ctx_off),
                        &nested_args,
                        inline_depth + 1,
                        visited_protos,
                        &nested_prefix,
                        slow_blk,
                        nested_done_blk,
                    );
                    visited_protos.pop();
                    builder.switch_to_block(nested_done_blk);
                    let nested_res = builder.use_var(state.tmp_i64);
                    write_local(builder, dst, nested_res);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                    terminated = true;
                }
            }
            OpCode::Return { src } => {
                let ret_v = read_local(builder, src);
                builder.def_var(state.tmp_i64, ret_v);
                builder.ins().jump(done_blk, &[]);
                terminated = true;
            }
            _ => {
                builder.ins().jump(slow_blk, &[]);
                terminated = true;
            }
        }
    }
    if !terminated {
        let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
        builder.def_var(state.tmp_i64, undef);
        builder.ins().jump(done_blk, &[]);
    }
    builder.switch_to_block(inlined_slow_blk);
    let site_id_v = builder.ins().iconst(types::I32, i64::from(inlined_site_id));
    builder.ins().store(
        MemFlagsData::trusted(),
        site_id_v,
        state.ctx_ptr,
        offset_of!(JitContext, deopt_site_id) as i32,
    );
    builder.ins().jump(orig_slow_blk, &[]);
}

/// Guards `arr_v` is a dense `FAST_META_ARRAY` with `len <= 8` and no `TAG_EMPTY`
/// holes, copies its elements into a fresh 64-byte stack slot, and returns
/// `(slot_ptr, len_i32)`.
///
/// Branches to `slow_blk` on any guard failure. When `check_iter_intact` is true,
/// also guards `(iteration_intact & ITER_INTACT_ARRAY) != 0` and
/// `array_props_len == 0`.
fn emit_load_dense_array_args(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    arr_v: Value,
    check_iter_intact: bool,
    slow_blk: Block,
) -> (Value, Value) {
    if check_iter_intact {
        let intact_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, iteration_intact_ptr) as i32,
        );
        let intact = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), intact_ptr, 0);
        let intact_bit = builder
            .ins()
            .band_imm_s(intact, i64::from(crate::vm::Vm::ITER_INTACT_ARRAY));
        let arr_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, intact_bit, 0);
        let next_blk = builder.create_block();
        builder.ins().brif(arr_intact, next_blk, &[], slow_blk, &[]);
        builder.switch_to_block(next_blk);
    }

    let (_arr_off, arr_hdr) =
        emit_arena_kind_hdr(builder, state, arr_v, ARRAY_HANDLE_PREFIX, slow_blk);
    let arr_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
    let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
    let len_ok = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, arr_len, 8);
    let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
    let ok1 = builder.ins().band(is_arr, len_ok);
    let mut ok2 = builder.ins().band(ok1, ptr_ok);
    if check_iter_intact {
        // Compare Header::proto directly against the active realm's Array.prototype;
        // one compare covers realm, `Object.setPrototypeOf`, null-proto, and subclasses.
        let arr_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 8);
        let expected_arr_proto_64 = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, alloc) as i32
                + offset_of!(crate::jit::JitAllocState, array_proto) as i32,
        );
        let expected_arr_proto = builder.ins().ireduce(types::I32, expected_arr_proto_64);
        let default_proto = builder
            .ins()
            .icmp(IntCC::Equal, arr_proto, expected_arr_proto);
        ok2 = builder.ins().band(ok2, default_proto);
    }
    let copy_blk = builder.create_block();
    builder.ins().brif(ok2, copy_blk, &[], slow_blk, &[]);

    builder.switch_to_block(copy_blk);
    let slot =
        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8 * 8, 3));
    let slot_ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
    let idx_var = builder.declare_var(types::I32);
    let zero_i32 = builder.ins().iconst(types::I32, 0);
    let one_i32 = builder.ins().iconst(types::I32, 1);
    let eight_ptr = builder.ins().iconst(state.ptr_ty, 8);
    builder.def_var(idx_var, zero_i32);
    let loop_hdr = builder.create_block();
    let loop_body = builder.create_block();
    let loop_store = builder.create_block();
    let loop_done = builder.create_block();
    builder.ins().jump(loop_hdr, &[]);

    builder.switch_to_block(loop_hdr);
    let i = builder.use_var(idx_var);
    let more = builder.ins().icmp(IntCC::UnsignedLessThan, i, arr_len);
    builder.ins().brif(more, loop_body, &[], loop_done, &[]);

    builder.switch_to_block(loop_body);
    let i_ptr = if state.ptr_ty == types::I32 {
        i
    } else {
        builder.ins().uextend(state.ptr_ty, i)
    };
    let elem_off = builder.ins().imul(i_ptr, eight_ptr);
    let src_addr = builder.ins().iadd(data_ptr, elem_off);
    let elem = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), src_addr, 0);
    let is_hole = builder.ins().icmp_imm_s(IntCC::Equal, elem, TAG_EMPTY);
    builder.ins().brif(is_hole, slow_blk, &[], loop_store, &[]);

    builder.switch_to_block(loop_store);
    let dst_addr = builder.ins().iadd(slot_ptr, elem_off);
    builder
        .ins()
        .store(MemFlagsData::trusted(), elem, dst_addr, 0);
    let next_i = builder.ins().iadd(i, one_i32);
    builder.def_var(idx_var, next_i);
    builder.ins().jump(loop_hdr, &[]);

    builder.switch_to_block(loop_done);
    (slot_ptr, arr_len)
}

/// Emits an inline check returning `1` when `val` is a JS object/function whose
/// return value overrides `this` in `new C(...)` (per `is_constructor_object_override`).
fn emit_is_ctor_object_override(builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
    // Handle layout: bits 48..=63 = 0xfffd (TAG_HANDLE), bits 40..=47 = 0, bits 32..=39 = kind.
    let tag_hi = builder.ins().ushr_imm_u(val, 40);
    let is_handle = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, tag_hi, 0x00ff_fd00_i64);
    let prefix = builder.ins().ushr_imm_u(val, 32);
    let kind = builder.ins().band_imm_s(prefix, 0xff);
    let in_range = builder.ins().icmp_imm_s(IntCC::UnsignedLessThan, kind, 64);
    let mask = builder.ins().iconst(
        types::I64,
        crate::gc::header::CTOR_OBJECT_OVERRIDE_KIND_MASK as i64,
    );
    let shifted = builder.ins().ushr(mask, kind);
    let bit = builder.ins().band_imm_s(shifted, 1);
    let is_override_kind = builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
    let handle_in_range = builder.ins().band(is_handle, in_range);
    builder.ins().band(handle_in_range, is_override_kind)
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_call_sequence(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    callee_v: Value,
    this_v: Value,
    arg_vals: &[Value],
    expected_proto_id: Option<u32>,
    count_ic_hit: bool,
    slow_blk: Block,
    done_blk: Block,
) -> Option<()> {
    emit_direct_call_sequence_ext(
        builder,
        state,
        pc,
        callee_v,
        this_v,
        arg_vals,
        None,
        expected_proto_id,
        count_ic_hit,
        false,
        false,
        slow_blk,
        done_blk,
    )
}

#[allow(clippy::too_many_arguments)]
fn emit_direct_call_sequence_ext(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    callee_v: Value,
    this_v: Value,
    arg_vals: &[Value],
    dyn_args: Option<(Value, Value)>,
    expected_proto_id: Option<u32>,
    count_ic_hit: bool,
    is_construct: bool,
    is_derived_construct: bool,
    slow_blk: Block,
    done_blk: Block,
) -> Option<()> {
    use crate::jit::runtime::{DirectCallTarget, JitFrame};
    use crate::vm::FrameStackRaw;

    let known_callee = expected_proto_id
        .and_then(|pid| (state.lookup_callee)(pid))
        .map(|v| v.proto);
    let callee_has_rest = known_callee.map(|p| p.has_rest);
    let callee_is_strict = known_callee.map(|p| p.is_strict);
    let callee_uses_new_target = known_callee.and_then(|p| {
        if (p.call_flags & crate::bytecode::CALL_FLAG_ARROW) != 0 || p.eval_allow_super_call {
            None
        } else {
            Some((p.call_flags & crate::bytecode::CALL_FLAG_USES_NEW_TARGET) != 0)
        }
    });
    let callee_unescaped_args =
        known_callee.map(|p| (p.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0);
    let static_argc_fits = dyn_args.is_none()
        && known_callee.is_some_and(|p| arg_vals.len() <= usize::from(p.reg_count));

    let argc_v32 = match dyn_args {
        Some((_, a)) => a,
        None => builder.ins().iconst(types::I32, arg_vals.len() as i64),
    };

    // 1. Guard callee is a direct-callable Function handle (and matches
    //    `expected_proto_id` when monomorphic).
    let (_fn_off, fn_hdr) =
        emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
    let actual_proto_id = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
    let fn_flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
    let direct_bit = builder
        .ins()
        .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
    let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
    let fn_state = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
    let fn_realm_idx = builder
        .ins()
        .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
    let ctx_realm_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, realm_index) as i32,
    );
    let same_realm = builder
        .ins()
        .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
    let realm_ok_blk = builder.create_block();
    builder
        .ins()
        .brif(same_realm, realm_ok_blk, &[], slow_blk, &[]);
    builder.switch_to_block(realm_ok_blk);
    builder.seal_block(realm_ok_blk);
    let arrow_bits = builder
        .ins()
        .band_imm_s(fn_state, i64::from(FN_STATE_ARROW_MASK));
    let is_bound_arrow =
        builder
            .ins()
            .icmp_imm_s(IntCC::Equal, arrow_bits, i64::from(FN_STATE_BOUND_THIS));
    let nt_ok = if callee_uses_new_target == Some(false) {
        None
    } else {
        let bound_nt = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            fn_hdr,
            FN_BOUND_NEW_TARGET_OFFSET,
        );
        let nt_none = builder.ins().icmp_imm_s(IntCC::Equal, bound_nt, 0);
        let nt_undef = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, bound_nt, TAG_UNDEFINED);
        Some(builder.ins().bor(nt_none, nt_undef))
    };
    // Allow bound-this arrows unconditionally past the header check; `nt_ok` is
    // enforced after loading `target_ptr` only when `target.uses_new_target != 0`.
    let callable = builder.ins().bor(is_direct, is_bound_arrow);
    let fn_ok = if let Some(target_proto_id) = expected_proto_id {
        crate::jit::record_embedded_proto_id(
            &mut state.embedded_proto_ids.borrow_mut(),
            target_proto_id,
        );
        let proto_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_proto_id, i64::from(target_proto_id));
        builder.ins().band(callable, proto_ok)
    } else {
        callable
    };
    let guard_target_blk = builder.create_block();
    builder
        .ins()
        .brif(fn_ok, guard_target_blk, &[], slow_blk, &[]);

    // 2. Guard `target_proto_id < direct_targets_len` and `target.fn_ptr != null`.
    builder.switch_to_block(guard_target_blk);
    let dt_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, direct_targets_len) as i32,
    );
    let proto_idx_v = if let Some(target_proto_id) = expected_proto_id {
        builder
            .ins()
            .iconst(state.ptr_ty, i64::from(target_proto_id))
    } else if state.ptr_ty == types::I32 {
        actual_proto_id
    } else {
        builder.ins().uextend(state.ptr_ty, actual_proto_id)
    };
    let dt_in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
    let load_target_blk = builder.create_block();
    builder
        .ins()
        .brif(dt_in_bounds, load_target_blk, &[], slow_blk, &[]);

    builder.switch_to_block(load_target_blk);
    let dt_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, direct_targets_ptr) as i32,
    );
    let dt_stride = builder
        .ins()
        .iconst(state.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
    let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
    let target_ptr = builder.ins().iadd(dt_ptr, dt_off);
    let target_fn_ptr_off = if is_construct {
        offset_of!(DirectCallTarget, construct_fn_ptr)
    } else {
        offset_of!(DirectCallTarget, fn_ptr)
    };
    let target_fn_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        target_ptr,
        target_fn_ptr_off as i32,
    );
    let fn_ptr_non_null = builder.ins().icmp_imm_s(IntCC::NotEqual, target_fn_ptr, 0);
    let target_ok = if let Some(nt_ok) = nt_ok {
        let arrow_nt_ok = if callee_uses_new_target == Some(true) {
            nt_ok
        } else {
            let uses_nt = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                target_ptr,
                offset_of!(DirectCallTarget, uses_new_target) as i32,
            );
            let no_nt_use = builder.ins().icmp_imm_s(IntCC::Equal, uses_nt, 0);
            builder.ins().bor(nt_ok, no_nt_use)
        };
        let bound_arrow_ok = builder.ins().band(is_bound_arrow, arrow_nt_ok);
        let target_callable = builder.ins().bor(is_direct, bound_arrow_ok);
        builder.ins().band(fn_ptr_non_null, target_callable)
    } else {
        fn_ptr_non_null
    };
    let guard_depth_blk = builder.create_block();
    builder
        .ins()
        .brif(target_ok, guard_depth_blk, &[], slow_blk, &[]);

    // 3. Guard `frames.len < frames.cap`, `caller_top + reg_count <= reg_stack_cap`,
    //    and `argc <= reg_count`.
    builder.switch_to_block(guard_depth_blk);
    let frame_stack = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, frame_stack) as i32,
    );
    let jf_len_ptr = builder
        .ins()
        .iadd_imm_s(frame_stack, offset_of!(FrameStackRaw, len) as i64);
    let old_jf_len = builder
        .ins()
        .load(state.ptr_ty, MemFlagsData::trusted(), jf_len_ptr, 0);
    let jf_cap = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        frame_stack,
        offset_of!(FrameStackRaw, cap) as i32,
    );
    let depth_ok_len = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, old_jf_len, jf_cap);
    let stack_limit = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, native_stack_limit) as i32,
    );
    let probe_slot =
        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
    let cur_sp = builder.ins().stack_addr(state.ptr_ty, probe_slot, 0);
    let stack_ok = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_sp, stack_limit);
    let depth_ok = builder.ins().band(depth_ok_len, stack_ok);
    let (target_reg_count_32, target_reg_count) = if let Some(kc) = known_callee {
        let rc32 = builder.ins().iconst(types::I32, i64::from(kc.reg_count));
        let rc_ptr = if state.ptr_ty == types::I32 {
            rc32
        } else {
            builder.ins().iconst(state.ptr_ty, i64::from(kc.reg_count))
        };
        (rc32, rc_ptr)
    } else {
        let rc32 = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, reg_count) as i32,
        );
        let rc_ptr = if state.ptr_ty == types::I32 {
            rc32
        } else {
            builder.ins().uextend(state.ptr_ty, rc32)
        };
        (rc32, rc_ptr)
    };
    let reg_top_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_top_ptr) as i32,
    );
    let caller_top = builder
        .ins()
        .load(state.ptr_ty, MemFlagsData::trusted(), reg_top_ptr, 0);
    let reg_stack_cap = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_stack_cap) as i32,
    );
    let need_rest_flags =
        callee_has_rest != Some(false) || callee_unescaped_args != Some(false) || !static_argc_fits;
    let target_has_rest_flags = if need_rest_flags {
        Some(builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, has_rest) as i32,
        ))
    } else {
        None
    };
    let (is_unescaped_args, zero_ptr_guard) = match callee_unescaped_args {
        Some(false) => (None, None),
        _ => {
            let flags = target_has_rest_flags?;
            let bit = builder.ins().band_imm_s(
                flags,
                i64::from(crate::jit::runtime::DT_FLAG_UNESCAPED_ARGS),
            );
            let flag = builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
            let zero = builder.ins().iconst(state.ptr_ty, 0);
            (Some(flag), Some(zero))
        }
    };
    let frame_end = if let Some(kc) = known_callee {
        builder
            .ins()
            .iadd_imm_s(caller_top, i64::from(kc.reg_count))
    } else {
        builder.ins().iadd(caller_top, target_reg_count)
    };
    let new_top = if let (Some(uargs_flag), Some(zero)) = (is_unescaped_args, zero_ptr_guard) {
        let argc_ptr_guard = if state.ptr_ty == types::I32 {
            argc_v32
        } else {
            builder.ins().uextend(state.ptr_ty, argc_v32)
        };
        let extra_args_slots = builder.ins().select(uargs_flag, argc_ptr_guard, zero);
        builder.ins().iadd(frame_end, extra_args_slots)
    } else {
        frame_end
    };
    let no_wrap = builder
        .ins()
        .icmp(IntCC::UnsignedGreaterThanOrEqual, new_top, caller_top);
    let fits_stack = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, new_top, reg_stack_cap);
    let argc_fits = if !static_argc_fits && (dyn_args.is_some() || !arg_vals.is_empty()) {
        Some(builder.ins().icmp(
            IntCC::UnsignedGreaterThanOrEqual,
            target_reg_count_32,
            argc_v32,
        ))
    } else {
        None
    };
    let ok1 = builder.ins().band(depth_ok, no_wrap);
    let ok2 = if static_argc_fits {
        fits_stack
    } else if let (Some(af), Some(flags)) = (argc_fits, target_has_rest_flags) {
        let no_rest_or_args = builder.ins().icmp_imm_s(IntCC::Equal, flags, 0);
        let argc_ok = builder.ins().bor(af, no_rest_or_args);
        builder.ins().band(fits_stack, argc_ok)
    } else {
        fits_stack
    };
    let mut all_ok = builder.ins().band(ok1, ok2);
    let strict_flag = match callee_is_strict {
        Some(true) => None,
        Some(false) => {
            let mut this_ok = builder.ins().icmp_imm_s(IntCC::Equal, this_v, TAG_NULL);
            let is_undef = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, this_v, TAG_UNDEFINED);
            this_ok = builder.ins().bor(this_ok, is_undef);
            let this_prefix = builder.ins().ushr_imm_u(this_v, 32);
            for prefix in [
                OBJECT_HANDLE_PREFIX,
                FUNCTION_HANDLE_PREFIX,
                ARRAY_HANDLE_PREFIX,
            ] {
                let eq = builder.ins().icmp_imm_s(IntCC::Equal, this_prefix, prefix);
                this_ok = builder.ins().bor(this_ok, eq);
            }
            all_ok = builder.ins().band(all_ok, this_ok);
            None
        }
        None => {
            let flag = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                target_ptr,
                offset_of!(DirectCallTarget, is_strict) as i32,
            );
            let mut this_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, flag, 0);
            for bits in [TAG_NULL, TAG_UNDEFINED] {
                let eq = builder.ins().icmp_imm_s(IntCC::Equal, this_v, bits);
                this_ok = builder.ins().bor(this_ok, eq);
            }
            let this_prefix = builder.ins().ushr_imm_u(this_v, 32);
            for prefix in [
                OBJECT_HANDLE_PREFIX,
                FUNCTION_HANDLE_PREFIX,
                ARRAY_HANDLE_PREFIX,
            ] {
                let eq = builder.ins().icmp_imm_s(IntCC::Equal, this_prefix, prefix);
                this_ok = builder.ins().bor(this_ok, eq);
            }
            all_ok = builder.ins().band(all_ok, this_ok);
            Some(flag)
        }
    };
    if state.has_fuel_limit {
        let fuel = builder.use_var(state.fuel_var);
        let has_fuel = builder.ins().icmp_imm_s(IntCC::NotEqual, fuel, 0);
        all_ok = builder.ins().band(all_ok, has_fuel);
    }
    let fast_blk = builder.create_block();
    builder.ins().brif(all_ok, fast_blk, &[], slow_blk, &[]);

    // Fast path: direct native-to-native call.
    builder.switch_to_block(fast_blk);
    if count_ic_hit {
        state.bump_ic_hit(builder);
    }
    state.emit_flush_regs(builder, state.live_mask(pc));
    if state.has_fuel_limit {
        let fuel = builder.use_var(state.fuel_var);
        let next_fuel = builder.ins().iadd_imm_s(fuel, -1);
        builder.def_var(state.fuel_var, next_fuel);
    }

    let callee_ctx = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
    let has_ctx = builder.ins().icmp_imm_s(IntCC::NotEqual, callee_ctx, 0);
    let no_context = builder
        .ins()
        .iconst(types::I32, i64::from(crate::vm::NO_CONTEXT as i32));
    let frame_context = builder.ins().select(has_ctx, callee_ctx, no_context);
    let ctx_wide = builder.ins().uextend(types::I64, callee_ctx);
    let ctx_tag = JsValue::from_handle(Handle::new(HeapKind::Context, 0)).to_bits();
    let ctx_tag_v = builder.ins().iconst(types::I64, ctx_tag as i64);
    let tagged_ctx = builder.ins().bor(ctx_wide, ctx_tag_v);
    let no_ctx_bits = builder.ins().iconst(types::I64, 0);
    let child_context_bits = builder.ins().select(has_ctx, tagged_ctx, no_ctx_bits);

    let coerced_this = if callee_is_strict == Some(true) {
        this_v
    } else {
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, this_v, TAG_NULL);
        let is_undef = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, this_v, TAG_UNDEFINED);
        let is_nullish = builder.ins().bor(is_null, is_undef);
        let global_this_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, global_this_bits) as i32,
        );
        let gt_defined = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, global_this_bits, TAG_UNDEFINED);
        let coerce_this = if let Some(flag) = strict_flag {
            let is_sloppy = builder.ins().icmp_imm_s(IntCC::Equal, flag, 0);
            let c = builder.ins().band(is_sloppy, is_nullish);
            builder.ins().band(c, gt_defined)
        } else {
            builder.ins().band(is_nullish, gt_defined)
        };
        builder.ins().select(coerce_this, global_this_bits, this_v)
    };
    let bound_bit = builder
        .ins()
        .band_imm_s(fn_state, i64::from(FN_STATE_BOUND_THIS));
    let has_bound_this = builder.ins().icmp_imm_s(IntCC::NotEqual, bound_bit, 0);
    let bound_this = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        fn_hdr,
        FN_BOUND_THIS_OFFSET,
    );
    let effective_this = builder
        .ins()
        .select(has_bound_this, bound_this, coerced_this);

    let rs_base = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_stack_base_ptr) as i32,
    );
    let eight = builder.ins().iconst(state.ptr_ty, 8);
    let caller_top_bytes = builder.ins().imul(caller_top, eight);
    let callee_regs_ptr = builder.ins().iadd(rs_base, caller_top_bytes);

    let argc_ptr = if state.ptr_ty == types::I32 {
        argc_v32
    } else {
        builder.ins().uextend(state.ptr_ty, argc_v32)
    };
    let one = builder.ins().iconst(state.ptr_ty, 1);
    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let inline_all_args = dyn_args.is_none()
        && static_argc_fits
        && known_callee
            .is_some_and(|kc| usize::from(kc.reg_count).saturating_sub(arg_vals.len()) <= 4);
    if inline_all_args && let Some(kc) = known_callee {
        for (i, &arg_v) in arg_vals.iter().enumerate() {
            builder.ins().store(
                MemFlagsData::trusted(),
                arg_v,
                callee_regs_ptr,
                (i * 8) as i32,
            );
        }
        for i in arg_vals.len()..usize::from(kc.reg_count) {
            builder.ins().store(
                MemFlagsData::trusted(),
                undef_v,
                callee_regs_ptr,
                (i * 8) as i32,
            );
        }
    } else {
        let fill_idx_var = builder.declare_var(state.ptr_ty);
        builder.def_var(fill_idx_var, argc_ptr);
        let fill_hdr = builder.create_block();
        let fill_body = builder.create_block();
        let fill_done = builder.create_block();
        if let Some((src_args_ptr, _)) = dyn_args {
            let af = argc_fits?;
            let copy_argc_ptr = builder.ins().select(af, argc_ptr, target_reg_count);
            let copy_idx_var = builder.declare_var(state.ptr_ty);
            let zero_ptr_c = builder.ins().iconst(state.ptr_ty, 0);
            builder.def_var(copy_idx_var, zero_ptr_c);
            let copy_hdr = builder.create_block();
            let copy_body = builder.create_block();
            let copy_done = builder.create_block();
            builder.ins().jump(copy_hdr, &[]);
            builder.switch_to_block(copy_hdr);
            let ci = builder.use_var(copy_idx_var);
            let more_copy = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, ci, copy_argc_ptr);
            builder
                .ins()
                .brif(more_copy, copy_body, &[], copy_done, &[]);
            builder.switch_to_block(copy_body);
            let c_off = builder.ins().imul(ci, eight);
            let c_src = builder.ins().iadd(src_args_ptr, c_off);
            let c_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), c_src, 0);
            let c_dst = builder.ins().iadd(callee_regs_ptr, c_off);
            builder
                .ins()
                .store(MemFlagsData::trusted(), c_val, c_dst, 0);
            let next_ci = builder.ins().iadd(ci, one);
            builder.def_var(copy_idx_var, next_ci);
            builder.ins().jump(copy_hdr, &[]);
            builder.switch_to_block(copy_done);
            builder.ins().jump(fill_hdr, &[]);
        } else if !arg_vals.is_empty() && static_argc_fits {
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder.ins().store(
                    MemFlagsData::trusted(),
                    arg_v,
                    callee_regs_ptr,
                    (i * 8) as i32,
                );
            }
            builder.ins().jump(fill_hdr, &[]);
        } else if !arg_vals.is_empty() {
            let af = argc_fits?;
            let store_fit_blk = builder.create_block();
            let store_trunc_blk = builder.create_block();
            builder.set_cold_block(store_trunc_blk);
            builder
                .ins()
                .brif(af, store_fit_blk, &[], store_trunc_blk, &[]);
            builder.switch_to_block(store_fit_blk);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder.ins().store(
                    MemFlagsData::trusted(),
                    arg_v,
                    callee_regs_ptr,
                    (i * 8) as i32,
                );
            }
            builder.ins().jump(fill_hdr, &[]);
            builder.switch_to_block(store_trunc_blk);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                let store_blk = builder.create_block();
                let has_slot = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    target_reg_count_32,
                    i as i64,
                );
                builder.ins().brif(has_slot, store_blk, &[], fill_done, &[]);
                builder.switch_to_block(store_blk);
                builder.ins().store(
                    MemFlagsData::trusted(),
                    arg_v,
                    callee_regs_ptr,
                    (i * 8) as i32,
                );
            }
            builder.ins().jump(fill_done, &[]);
        } else {
            builder.ins().jump(fill_hdr, &[]);
        }
        builder.switch_to_block(fill_hdr);
        let cur_fill = builder.use_var(fill_idx_var);
        let more_fill = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, cur_fill, target_reg_count);
        builder
            .ins()
            .brif(more_fill, fill_body, &[], fill_done, &[]);
        builder.switch_to_block(fill_body);
        let fill_off = builder.ins().imul(cur_fill, eight);
        let fill_addr = builder.ins().iadd(callee_regs_ptr, fill_off);
        builder
            .ins()
            .store(MemFlagsData::trusted(), undef_v, fill_addr, 0);
        let next_fill = builder.ins().iadd(cur_fill, one);
        builder.def_var(fill_idx_var, next_fill);
        builder.ins().jump(fill_hdr, &[]);
        builder.switch_to_block(fill_done);
    }

    let jf_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        frame_stack,
        offset_of!(FrameStackRaw, ptr) as i32,
    );
    let jf_stride = builder
        .ins()
        .iconst(state.ptr_ty, std::mem::size_of::<JitFrame>() as i64);
    let jf_off = builder.ins().imul(old_jf_len, jf_stride);
    let jf_entry = builder.ins().iadd(jf_ptr, jf_off);
    let target_proto_v32 = if let Some(target_proto_id) = expected_proto_id {
        builder.ins().iconst(types::I32, i64::from(target_proto_id))
    } else {
        actual_proto_id
    };
    builder.ins().store(
        MemFlagsData::trusted(),
        target_proto_v32,
        jf_entry,
        offset_of!(JitFrame, proto_id) as i32,
    );
    let flags_bits = if is_derived_construct {
        i64::from(
            crate::vm::FRAME_JIT
                | crate::vm::FRAME_DERIVED_CTOR
                | crate::vm::FRAME_NEW_TARGET_IS_CALLEE,
        )
    } else {
        i64::from(crate::vm::FRAME_JIT)
    };
    let flags_v = builder.ins().iconst(types::I16, flags_bits);
    builder.ins().store(
        MemFlagsData::trusted(),
        flags_v,
        jf_entry,
        offset_of!(JitFrame, flags) as i32,
    );
    let argc_v16 = builder.ins().ireduce(types::I16, argc_v32);
    builder.ins().store(
        MemFlagsData::trusted(),
        argc_v16,
        jf_entry,
        offset_of!(JitFrame, argc) as i32,
    );
    let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
    builder.ins().store(
        MemFlagsData::trusted(),
        zero_ptr,
        jf_entry,
        offset_of!(JitFrame, ip) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        caller_top,
        jf_entry,
        offset_of!(JitFrame, reg_base) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        target_reg_count,
        jf_entry,
        offset_of!(JitFrame, reg_count) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        effective_this,
        jf_entry,
        offset_of!(JitFrame, this_val) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        callee_v,
        jf_entry,
        offset_of!(JitFrame, callee) as i32,
    );
    let no_extras_v = builder.ins().iconst(types::I32, i64::from(u32::MAX));
    builder.ins().store(
        MemFlagsData::trusted(),
        no_extras_v,
        jf_entry,
        offset_of!(JitFrame, extras) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        frame_context,
        jf_entry,
        offset_of!(JitFrame, context) as i32,
    );
    let new_jf_len = builder.ins().iadd(old_jf_len, one);
    builder
        .ins()
        .store(MemFlagsData::trusted(), new_jf_len, jf_len_ptr, 0);
    builder
        .ins()
        .store(MemFlagsData::trusted(), new_top, reg_top_ptr, 0);

    // Build rest-parameter array when `target.has_rest != 0`. At this point the
    // callee frame and its copied argument slots are live GC roots on the VM stack.
    let callee_regs_ptr = if callee_has_rest == Some(false) {
        callee_regs_ptr
    } else {
        let after_rest_blk = builder.create_block();
        let callee_regs_ptr_var = builder.declare_var(state.ptr_ty);
        builder.def_var(callee_regs_ptr_var, callee_regs_ptr);
        if callee_has_rest.is_none() {
            let flags = target_has_rest_flags?;
            let target_has_rest_bit = builder
                .ins()
                .band_imm_s(flags, i64::from(crate::jit::runtime::DT_FLAG_HAS_REST));
            let is_rest = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, target_has_rest_bit, 0);
            let rest_blk = builder.create_block();
            builder.set_cold_block(rest_blk);
            builder
                .ins()
                .brif(is_rest, rest_blk, &[], after_rest_blk, &[]);
            builder.switch_to_block(rest_blk);
        }
        let param_count_32 = if let Some(kc) = known_callee {
            builder.ins().iconst(types::I32, i64::from(kc.param_count))
        } else {
            builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                target_ptr,
                offset_of!(DirectCallTarget, param_count) as i32,
            )
        };
        let has_trailing = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThan, argc_v32, param_count_32);
        let diff_rest = builder.ins().isub(argc_v32, param_count_32);
        let zero_rest = builder.ins().iconst(types::I32, 0);
        let rest_count_32 = builder.ins().select(has_trailing, diff_rest, zero_rest);
        let param_count_ptr = if state.ptr_ty == types::I32 {
            param_count_32
        } else {
            builder.ins().uextend(state.ptr_ty, param_count_32)
        };
        let rest_off_bytes = builder.ins().imul(param_count_ptr, eight);
        let rest_src_ptr = builder.ins().iadd(callee_regs_ptr, rest_off_bytes);
        let rest_arr_var = builder.declare_var(types::I64);
        let rest_ok_blk = builder.create_block();
        let rest_helper_blk = builder.create_block();
        builder.set_cold_block(rest_helper_blk);

        // Always use the compact `alloc_rest_array` helper instead of emitting
        // ~300 lines of inline nursery bump allocation at every rest call site.
        builder.ins().jump(rest_helper_blk, &[]);

        builder.switch_to_block(rest_helper_blk);
        let rest_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, alloc_rest_array));
        let rest_inst = builder.ins().call_indirect(
            state.sigs.alloc_rest_array,
            rest_fn,
            &[state.ctx_ptr, rest_src_ptr, rest_count_32],
        );
        let rest_arr_val = *builder.inst_results(rest_inst).first()?;
        state.reload_fast_meta(builder);
        let post_rest_rs_base = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let post_rest_callee_regs = builder.ins().iadd(post_rest_rs_base, caller_top_bytes);
        builder.def_var(callee_regs_ptr_var, post_rest_callee_regs);
        let rest_failed = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, rest_arr_val, TAG_EMPTY);
        let rest_err_blk = builder.create_block();
        builder.set_cold_block(rest_err_blk);
        let rest_helper_ok_blk = builder.create_block();
        builder
            .ins()
            .brif(rest_failed, rest_err_blk, &[], rest_helper_ok_blk, &[]);
        builder.switch_to_block(rest_err_blk);
        builder
            .ins()
            .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
        state.check_helper_error(builder, pc);
        let oom_val = builder.ins().iconst(types::I64, TAG_UNDEFINED);
        builder.def_var(state.tmp_i64, oom_val);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(rest_helper_ok_blk);
        builder.def_var(rest_arr_var, rest_arr_val);
        builder.ins().jump(rest_ok_blk, &[]);

        builder.switch_to_block(rest_ok_blk);
        let cur_callee_regs = builder.use_var(callee_regs_ptr_var);
        let cur_rest_arr = builder.use_var(rest_arr_var);
        let rest_dst_addr = builder.ins().iadd(cur_callee_regs, rest_off_bytes);
        builder
            .ins()
            .store(MemFlagsData::trusted(), cur_rest_arr, rest_dst_addr, 0);
        // Clear any extra trailing argument slots past `param_count + 1`.
        let rfill_idx_var = builder.declare_var(state.ptr_ty);
        let rest_end_start = builder.ins().iadd(param_count_ptr, one);
        builder.def_var(rfill_idx_var, rest_end_start);
        let rfill_hdr = builder.create_block();
        let rfill_body = builder.create_block();
        builder.ins().jump(rfill_hdr, &[]);
        builder.switch_to_block(rfill_hdr);
        let rf = builder.use_var(rfill_idx_var);
        let more_rf = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, rf, target_reg_count);
        builder
            .ins()
            .brif(more_rf, rfill_body, &[], after_rest_blk, &[]);
        builder.switch_to_block(rfill_body);
        let rf_off = builder.ins().imul(rf, eight);
        let rf_addr = builder.ins().iadd(cur_callee_regs, rf_off);
        builder
            .ins()
            .store(MemFlagsData::trusted(), undef_v, rf_addr, 0);
        let next_rf = builder.ins().iadd(rf, one);
        builder.def_var(rfill_idx_var, next_rf);
        builder.ins().jump(rfill_hdr, &[]);

        builder.switch_to_block(after_rest_blk);
        builder.use_var(callee_regs_ptr_var)
    };

    // Populate the callee's unescaped-arguments tail (`reg_base + reg_count .. +argc`)
    // when `DT_FLAG_UNESCAPED_ARGS` is set.
    if let (Some(uargs_flag), Some(zero_ptr)) = (is_unescaped_args, zero_ptr_guard) {
        let after_uargs_blk = builder.create_block();
        if callee_unescaped_args.is_none() {
            let uargs_blk = builder.create_block();
            builder.set_cold_block(uargs_blk);
            builder
                .ins()
                .brif(uargs_flag, uargs_blk, &[], after_uargs_blk, &[]);
            builder.switch_to_block(uargs_blk);
        }
        let uargs_off = builder.ins().imul(target_reg_count, eight);
        let uargs_dst_ptr = builder.ins().iadd(callee_regs_ptr, uargs_off);
        if let Some((dyn_src_ptr, _)) = dyn_args {
            let u_idx_var = builder.declare_var(state.ptr_ty);
            builder.def_var(u_idx_var, zero_ptr);
            let u_hdr = builder.create_block();
            let u_body = builder.create_block();
            let u_done = builder.create_block();
            builder.ins().jump(u_hdr, &[]);
            builder.switch_to_block(u_hdr);
            let ui = builder.use_var(u_idx_var);
            let u_more = builder.ins().icmp(IntCC::UnsignedLessThan, ui, argc_ptr);
            builder.ins().brif(u_more, u_body, &[], u_done, &[]);
            builder.switch_to_block(u_body);
            let u_off = builder.ins().imul(ui, eight);
            let u_src = builder.ins().iadd(dyn_src_ptr, u_off);
            let u_dst = builder.ins().iadd(uargs_dst_ptr, u_off);
            let u_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), u_src, 0);
            builder
                .ins()
                .store(MemFlagsData::trusted(), u_val, u_dst, 0);
            let u_next = builder.ins().iadd(ui, one);
            builder.def_var(u_idx_var, u_next);
            builder.ins().jump(u_hdr, &[]);
            builder.switch_to_block(u_done);
        } else {
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, uargs_dst_ptr, (i * 8) as i32);
            }
        }
        builder.ins().jump(after_uargs_blk, &[]);
        builder.switch_to_block(after_uargs_blk);
    }

    // Save caller's dynamic per-frame fields in SSA values before reusing `state.ctx_ptr`.
    // `proto_id` and `reg_count` are compile-time constants of this function (except standalone
    // unit-test compilations where `caller_proto_id == u32::MAX`).
    let saved_caller_proto = if state.caller_proto_id == u32::MAX {
        Some(builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        ))
    } else {
        None
    };
    let caller_frame_idx = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, frame_idx) as i32,
    );
    let caller_context_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, context_bits) as i32,
    );
    let caller_this_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    let caller_reg_base = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_base) as i32,
    );
    let save_cur_args = !(callee_has_rest == Some(false)
        && callee_unescaped_args == Some(false)
        && known_callee.is_some_and(|p| p.arguments_reg.is_none()));
    let saved_cur_args = if save_cur_args {
        let base = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, cur_args_base) as i32,
        );
        let argc = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, cur_argc) as i32,
        );
        let (child_base, child_argc) = if let Some(uargs_flag) = is_unescaped_args {
            (
                builder.ins().select(uargs_flag, frame_end, base),
                builder.ins().select(uargs_flag, argc_v32, argc),
            )
        } else {
            (base, argc)
        };
        Some((base, argc, child_base, child_argc))
    } else {
        None
    };
    let caller_gics_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_ptr) as i32,
    );
    let caller_gics_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_len) as i32,
    );

    // Flush shared live registers into the shared `JitContext`.
    state.flush_exit_state(builder);

    // Write only callee's dynamic per-frame fields into the shared `JitContext`.
    // `proto_id` and `reg_count` are written by the callee prologue.
    let shadow_frame_idx = builder.ins().iconst(state.ptr_ty, -1i64);
    let target_gics_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        target_ptr,
        offset_of!(DirectCallTarget, global_ics_ptr) as i32,
    );
    let target_gics_len = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        target_ptr,
        offset_of!(DirectCallTarget, global_ics_len) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        shadow_frame_idx,
        state.ctx_ptr,
        offset_of!(JitContext, frame_idx) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        child_context_bits,
        state.ctx_ptr,
        offset_of!(JitContext, context_bits) as i32,
    );
    if let Some((_, _, child_cur_args_base, child_cur_argc)) = saved_cur_args {
        builder.ins().store(
            MemFlagsData::trusted(),
            child_cur_args_base,
            state.ctx_ptr,
            offset_of!(JitContext, cur_args_base) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            child_cur_argc,
            state.ctx_ptr,
            offset_of!(JitContext, cur_argc) as i32,
        );
    }
    builder.ins().store(
        MemFlagsData::trusted(),
        effective_this,
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        caller_top,
        state.ctx_ptr,
        offset_of!(JitContext, reg_base) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        callee_regs_ptr,
        state.ctx_ptr,
        offset_of!(JitContext, regs_ptr) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        target_gics_ptr,
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_ptr) as i32,
    );
    builder.ins().store(
        MemFlagsData::trusted(),
        target_gics_len,
        state.ctx_ptr,
        offset_of!(JitContext, global_ics_len) as i32,
    );

    // Count direct calls on the already-hot `DirectCallTarget` cache line.
    let prev_runs = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        target_ptr,
        offset_of!(DirectCallTarget, runs) as i32,
    );
    let next_runs = builder.ins().iadd_imm_s(prev_runs, 1);
    builder.ins().store(
        MemFlagsData::trusted(),
        next_runs,
        target_ptr,
        offset_of!(DirectCallTarget, runs) as i32,
    );
    let run_limit = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        target_ptr,
        offset_of!(DirectCallTarget, run_limit) as i32,
    );
    let hit_run_limit = builder.ins().icmp(IntCC::Equal, next_runs, run_limit);
    let report_hot_blk = builder.create_block();
    builder.set_cold_block(report_hot_blk);
    let after_runs_blk = builder.create_block();
    builder
        .ins()
        .brif(hit_run_limit, report_hot_blk, &[], after_runs_blk, &[]);
    builder.switch_to_block(report_hot_blk);
    builder.seal_block(report_hot_blk);
    // `jit_report_direct_call_hot` never allocates, GCs, throws, or mutates `ctx` / regs;
    // reuse `barrier_cell` signature `(*mut JitContext, u32) -> ()`.
    let report_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, report_direct_call_hot));
    let hot_proto_id = if let Some(target_proto_id) = expected_proto_id {
        builder.ins().iconst(types::I32, i64::from(target_proto_id))
    } else {
        actual_proto_id
    };
    builder.ins().call_indirect(
        state.sigs.barrier_cell,
        report_fn,
        &[state.ctx_ptr, hot_proto_id],
    );
    builder.ins().jump(after_runs_blk, &[]);
    builder.switch_to_block(after_runs_blk);
    builder.seal_block(after_runs_blk);

    let call_inst =
        builder
            .ins()
            .call_indirect(state.sigs.direct_fn, target_fn_ptr, &[state.ctx_ptr]);
    let status = *builder.inst_results(call_inst).first()?;

    let caller_proto_const = saved_caller_proto.unwrap_or_else(|| {
        builder
            .ins()
            .iconst(types::I32, i64::from(state.caller_proto_id))
    });
    let caller_reg_count_const = builder
        .ins()
        .iconst(state.ptr_ty, i64::from(state.proto.reg_count));
    let is_ok = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(JIT_STATUS_OK_INT));
    let ok_blk = builder.create_block();
    let capture_child_blk = builder.create_block();
    builder.set_cold_block(capture_child_blk);
    let after_restore_blk = builder.create_block();
    builder.append_block_param(after_restore_blk, types::I64);
    builder
        .ins()
        .brif(is_ok, ok_blk, &[], capture_child_blk, &[]);

    let emit_restore_caller_ctx = |builder: &mut FunctionBuilder<'_>| {
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_proto_const,
            state.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_reg_count_const,
            state.ctx_ptr,
            offset_of!(JitContext, reg_count) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_frame_idx,
            state.ctx_ptr,
            offset_of!(JitContext, frame_idx) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_context_bits,
            state.ctx_ptr,
            offset_of!(JitContext, context_bits) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_this_bits,
            state.ctx_ptr,
            offset_of!(JitContext, this_bits) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_reg_base,
            state.ctx_ptr,
            offset_of!(JitContext, reg_base) as i32,
        );
        if let Some((caller_cur_args_base, caller_cur_argc, _, _)) = saved_cur_args {
            builder.ins().store(
                MemFlagsData::trusted(),
                caller_cur_args_base,
                state.ctx_ptr,
                offset_of!(JitContext, cur_args_base) as i32,
            );
            builder.ins().store(
                MemFlagsData::trusted(),
                caller_cur_argc,
                state.ctx_ptr,
                offset_of!(JitContext, cur_argc) as i32,
            );
        }
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_gics_ptr,
            state.ctx_ptr,
            offset_of!(JitContext, global_ics_ptr) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_gics_len,
            state.ctx_ptr,
            offset_of!(JitContext, global_ics_len) as i32,
        );
    };

    // Fast path: normal return. Shared pointers were updated in place by the callee.
    builder.switch_to_block(ok_blk);
    emit_restore_caller_ctx(builder);
    let ok_jf_ptr_chk = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        frame_stack,
        offset_of!(FrameStackRaw, ptr) as i32,
    );
    let ok_jf_entry_chk = builder.ins().iadd(ok_jf_ptr_chk, jf_off);
    let ok_extras = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        ok_jf_entry_chk,
        offset_of!(JitFrame, extras) as i32,
    );
    let no_extras = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, ok_extras, i64::from(u32::MAX as i32));
    let release_extras_blk = builder.create_block();
    builder.set_cold_block(release_extras_blk);
    let after_release_blk = builder.create_block();
    builder
        .ins()
        .brif(no_extras, after_release_blk, &[], release_extras_blk, &[]);
    builder.switch_to_block(release_extras_blk);
    let rel_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, release_frame_extras));
    builder.ins().call_indirect(
        state.sigs.release_frame_extras,
        rel_fn,
        &[state.ctx_ptr, old_jf_len],
    );
    builder.ins().jump(after_release_blk, &[]);
    builder.switch_to_block(after_release_blk);
    builder
        .ins()
        .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
    builder
        .ins()
        .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
    // Recompute `regs_ptr` from the live `reg_stack_base_ptr` in case the callee grew `reg_stack`.
    let new_rs_base = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_stack_base_ptr) as i32,
    );
    let p_reg_off = builder.ins().imul(caller_reg_base, eight);
    let p_regs_ptr = builder.ins().iadd(new_rs_base, p_reg_off);
    builder.ins().store(
        MemFlagsData::trusted(),
        p_regs_ptr,
        state.ctx_ptr,
        offset_of!(JitContext, regs_ptr) as i32,
    );
    let out_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, out_bits) as i32,
    );
    builder
        .ins()
        .jump(after_restore_blk, &[BlockArg::Value(out_bits)]);

    // Cold path: capture child identity BEFORE restoring caller fields on `state.ctx_ptr`.
    // Keep `frames.len` and `reg_top` elevated while `jit_resume_child_in_place` runs
    // so `resume_direct_child_bailout` sees the child's `FRAME_JIT` record on top.
    builder.switch_to_block(capture_child_blk);
    let child_proto_id = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, proto_id) as i32,
    );
    let child_reg_base = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_base) as i32,
    );
    let child_reg_count = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, reg_count) as i32,
    );
    let child_this_bits = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, this_bits) as i32,
    );
    emit_restore_caller_ctx(builder);
    let resume_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, resume_child_in_place));
    let resume_inst = builder.ins().call_indirect(
        state.sigs.resume_child_in_place,
        resume_fn,
        &[
            state.ctx_ptr,
            status,
            child_proto_id,
            child_reg_base,
            child_reg_count,
            child_this_bits,
        ],
    );
    let resume_ret = *builder.inst_results(resume_inst).first()?;
    builder
        .ins()
        .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
    builder
        .ins()
        .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
    state.check_helper_error_flushed(builder, pc + 1);
    builder
        .ins()
        .jump(after_restore_blk, &[BlockArg::Value(resume_ret)]);

    builder.switch_to_block(after_restore_blk);
    let raw_ret_bits = *builder.block_params(after_restore_blk).first()?;
    state.reload_fuel(builder);
    state.reload_fast_meta(builder);
    let final_ret_bits = if is_construct {
        let jf_ptr_ret = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, ptr) as i32,
        );
        let jf_entry_ret = builder.ins().iadd(jf_ptr_ret, jf_off);
        let saved_this = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            jf_entry_ret,
            offset_of!(JitFrame, this_val) as i32,
        );
        let overrides = emit_is_ctor_object_override(builder, raw_ret_bits);
        builder.ins().select(overrides, raw_ret_bits, saved_this)
    } else {
        raw_ret_bits
    };
    builder.def_var(state.tmp_i64, final_ret_bits);
    builder.ins().jump(done_blk, &[]);
    Some(())
}

const MAX_INLINE_POLY_ARMS: usize = 4;
const TINY_INLINE_MAX_OPS: usize = 16;
const MAX_TINY_INLINES_NO_OPT: u32 = 12;

fn emit_get_prop(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    name_idx: u16,
    ic_idx: u16,
) -> Option<bool> {
    if let Some(slot) = state.fast_iter(obj)
        && matches!(
            state.proto.constants.get(name_idx as usize),
            Some(Constant::String(s)) if s.as_ref() == "return"
        )
    {
        return runtime_ops::emit_fast_iter_get_return(
            builder, state, pc, dst, obj, name_idx, ic_idx, slot,
        );
    }
    let obj_v = state.read_reg(builder, obj, pc)?;
    let ic = state.proto.ic_slot(ic_idx as usize);
    let raw_ic_entries = ic.map(|ic| ic.entries()).unwrap_or(&[]);
    let ic_entries = if state.is_large_fn && !state.optimize {
        &raw_ic_entries[..raw_ic_entries.len().min(1)]
    } else {
        &raw_ic_entries[..raw_ic_entries.len().min(MAX_INLINE_POLY_ARMS)]
    };
    let ic_own_truncated = raw_ic_entries.len() > ic_entries.len();
    let mut poly_proto_entries: Vec<crate::ic::ProtoIcEntry> = Vec::new();
    if let Some(ic) = ic.and_then(|s| s.as_full()) {
        let count = ic.proto_count();
        for slot in &ic.proto_entries()[..count] {
            let Some(e) = slot.as_ref() else { continue };
            if !e.is_cell_valid() {
                continue;
            }
            let e = e.clone();
            let kind_ok = matches!(
                e.receiver_kind,
                crate::value::HeapKind::Object
                    | crate::value::HeapKind::Array
                    | crate::value::HeapKind::String
                    | crate::value::HeapKind::RegExp
                    | crate::value::HeapKind::DataView
                    | crate::value::HeapKind::TypedArray
                    | crate::value::HeapKind::Map
                    | crate::value::HeapKind::Set
                    | crate::value::HeapKind::Promise
                    | crate::value::HeapKind::WeakMap
                    | crate::value::HeapKind::WeakSet
                    | crate::value::HeapKind::WeakRef
                    | crate::value::HeapKind::FinalizationRegistry
                    | crate::value::HeapKind::ArrayBuffer
                    | crate::value::HeapKind::SharedArrayBuffer
                    | crate::value::HeapKind::Symbol
                    | crate::value::HeapKind::Function
            );
            if !kind_ok {
                continue;
            }
            let eligible = if e.getter.is_none() {
                e.holder_slot
                    .checked_mul(8)
                    .is_some_and(|v| i32::try_from(v).is_ok())
            } else {
                e.fast_getter_id.is_some()
                    || (!(state.is_large_fn && !state.optimize)
                        && e.getter_proto_id
                            .and_then(|pid| (state.lookup_callee)(pid))
                            .is_some_and(|v| {
                                is_pure_inline_callee_with_lookup(v.proto, state.lookup_callee)
                            }))
                    || e.getter_proto_id.is_some()
            };
            if eligible {
                poly_proto_entries.push(e);
                if poly_proto_entries.len() >= MAX_INLINE_POLY_ARMS {
                    break;
                }
            }
        }
    }
    let has_poly_proto = !poly_proto_entries.is_empty();
    let use_poly_proto = if poly_proto_entries.len() >= 2 {
        poly_proto_entries
            .iter()
            .all(|e| e.receiver_kind == crate::value::HeapKind::Object)
    } else {
        poly_proto_entries.first().is_some_and(|e| {
            e.receiver_kind == crate::value::HeapKind::Object
                && e.getter.is_some()
                && e.fast_getter_id.is_none()
                && ((state.is_large_fn && !state.optimize)
                    || !e
                        .getter_proto_id
                        .and_then(|pid| (state.lookup_callee)(pid))
                        .is_some_and(|v| {
                            is_pure_inline_callee_with_lookup(v.proto, state.lookup_callee)
                        }))
        })
    };
    let proto_ic = if use_poly_proto {
        None
    } else {
        poly_proto_entries.first().cloned()
    };
    let has_any_proto = proto_ic.is_some() || use_poly_proto;

    let is_length = matches!(
        state.proto.constants.get(name_idx as usize),
        Some(crate::bytecode::Constant::String(s)) if s.as_ref() == "length"
    );
    let is_prototype = matches!(
        state.proto.constants.get(name_idx as usize),
        Some(crate::bytecode::Constant::String(s)) if s.as_ref() == "prototype"
    );

    // Reuse an existing shape fact to skip tag, kind, header, flags, len, and shape checks.
    if !is_length
        && !is_prototype
        && !ic_entries.is_empty()
        && let Some(fact) = state.get_shape_fact(obj_v)
        && let Some(entry) = ic_entries.iter().find(|e| e.shape == fact.shape)
    {
        if (entry.slot as usize) < INLINE_PROP_SLOTS {
            let val = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                fact.hdr_ptr,
                (16 + entry.slot * 8) as i32,
            );
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 0);
            state.bump_ic_hit(builder);
            state.write_reg(builder, dst, val, pc + 1)?;
            return Some(false);
        } else if state.caller_proto_id != u32::MAX {
            let miss_block = builder.create_block();
            builder.set_cold_block(miss_block);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                fact.cell_idx,
                fact.hdr_ptr,
                entry.slot,
                miss_block,
            );
            let val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
            let hit_cont = builder.create_block();
            builder.ins().jump(hit_cont, &[]);
            builder.switch_to_block(miss_block);
            state.jump_deopt(builder, pc);
            builder.switch_to_block(hit_cont);
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 0);
            state.bump_ic_hit(builder);
            state.write_reg(builder, dst, val, pc + 1)?;
            return Some(false);
        }
    }

    // For a monomorphic own-data IC followed by another access to the same register in the
    // same basic block, deopt on miss so the shape fact stays live without a 2-pred join.
    if !is_length
        && !is_prototype
        && !has_any_proto
        && ic_entries.len() == 1
        && state.caller_proto_id != u32::MAX
        && has_later_prop_access_in_block(state.proto, (pc + 1) as usize, obj, &state.block_starts)
        && let Some(entry) = ic_entries.first()
    {
        let miss_block = builder.create_block();
        builder.set_cold_block(miss_block);
        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            miss_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let actual_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );
        let want_shape = builder.ins().iconst(types::I32, i64::from(entry.shape.0));
        let slot_const = builder.ins().iconst(types::I32, i64::from(entry.slot));
        let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
        let slot_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, slot_const, actual_len);
        let hit = builder.ins().band(shape_ok, slot_ok);
        let hit_block = builder.create_block();
        builder.ins().brif(hit, hit_block, &[], miss_block, &[]);

        builder.switch_to_block(hit_block);
        let slot = emit_arena_slot_addr(builder, state, cell_off, hdr_ptr, entry.slot, miss_block);
        let val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
        let hit_cont = builder.create_block();
        builder.ins().jump(hit_cont, &[]);

        builder.switch_to_block(miss_block);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(hit_cont);
        #[cfg(feature = "ic-check")]
        emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 0);
        state.record_shape_fact(
            obj_v,
            KnownObjFact {
                shape: entry.shape,
                cell_idx: cell_off,
                hdr_ptr,
                not_proto_frozen: false,
            },
        );
        state.bump_ic_hit(builder);
        state.write_reg(builder, dst, val, pc + 1)?;
        return Some(false);
    }

    if !is_length
        && !is_prototype
        && ic_entries.is_empty()
        && !has_any_proto
        && let Some(dict_ic) = state
            .proto
            .dict_read_ic(u32::from(ic_idx))
            .filter(|ic| ic.is_valid())
        && let Some(byte_off) = (dict_ic.slot as usize)
            .checked_mul(crate::heap::DictProperties::ENTRY_STRIDE)
            .and_then(|o| o.checked_add(crate::heap::DictProperties::ENTRY_VALUE_OFFSET))
            .and_then(|o| i32::try_from(o).ok())
    {
        let slow_block = builder.create_block();
        builder.set_cold_block(slow_block);
        let check_ver_blk = builder.create_block();
        let hit_blk = builder.create_block();
        let done_block = builder.create_block();
        builder.append_block_param(done_block, types::I64);

        let expected_obj = builder.ins().iconst(types::I64, dict_ic.obj_bits as i64);
        let obj_ok = builder.ins().icmp(IntCC::Equal, obj_v, expected_obj);
        builder
            .ins()
            .brif(obj_ok, check_ver_blk, &[], slow_block, &[]);

        builder.switch_to_block(check_ver_blk);
        let dict_ptr = builder.ins().iconst(state.ptr_ty, dict_ic.dict_ptr as i64);
        let cur_ver = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            dict_ptr,
            crate::heap::DictProperties::VERSION_OFFSET as i32,
        );
        let expected_ver = builder.ins().iconst(types::I64, dict_ic.version as i64);
        let ver_ok = builder.ins().icmp(IntCC::Equal, cur_ver, expected_ver);
        builder.ins().brif(ver_ok, hit_blk, &[], slow_block, &[]);

        builder.switch_to_block(hit_blk);
        let entries_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            dict_ptr,
            crate::heap::DictProperties::ENTRIES_PTR_OFFSET as i32,
        );
        let val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), entries_ptr, byte_off);
        #[cfg(feature = "ic-check")]
        emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 5);
        state.bump_ic_hit(builder);
        builder.ins().jump(done_block, &[BlockArg::Value(val)]);

        builder.switch_to_block(slow_block);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
        let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
        let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
        let inst = builder.ins().call_indirect(
            state.sigs.get_prop,
            fn_ptr,
            &[state.ctx_ptr, obj_v, name_v, ic_v],
        );
        let slow_val = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.ins().jump(done_block, &[BlockArg::Value(slow_val)]);

        builder.switch_to_block(done_block);
        state.clear_shape_facts();
        let res = builder.block_params(done_block)[0];
        state.write_reg(builder, dst, res, pc + 1)?;
        return Some(false);
    }

    if !is_length && !is_prototype && ic_entries.is_empty() && !has_any_proto {
        if ic.is_some_and(|s| s.state() == crate::ic::IcState::Megamorphic)
            && let Some(Some(crate::atom::PropertyKey::String(atom))) =
                state.proto.const_keys.get(name_idx as usize)
            && atom.0 < u32::MAX
        {
            let slow_block = builder.create_block();
            builder.set_cold_block(slow_block);
            let done_block = builder.create_block();
            let _res_param = builder.append_block_param(done_block, types::I64);
            let (_cell_off, obj_hdr, obj_shape) = emit_arena_object_hdr(
                builder,
                state,
                obj_v,
                slow_block,
                crate::gc::header::CellFlags::DICT_MODE.bits()
                    | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
            );
            let atom_v = builder.ins().iconst(types::I32, i64::from(atom.0 + 1));
            let hit_val =
                emit_mega_prop_get(builder, state, obj_hdr, obj_shape, atom_v, slow_block);
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, hit_val, 0);
            state.bump_ic_hit(builder);
            builder.ins().jump(done_block, &[BlockArg::Value(hit_val)]);

            builder.switch_to_block(slow_block);
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
            let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
            let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
            let inst = builder.ins().call_indirect(
                state.sigs.get_prop,
                fn_ptr,
                &[state.ctx_ptr, obj_v, name_v, ic_v],
            );
            let slow_val = *builder.inst_results(inst).first()?;
            state.reload_fuel(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            state.reload_fast_meta(builder);
            builder.ins().jump(done_block, &[BlockArg::Value(slow_val)]);

            builder.switch_to_block(done_block);
            state.clear_shape_facts();
            let res = builder.block_params(done_block)[0];
            state.write_reg(builder, dst, res, pc + 1)?;
            return Some(false);
        }
        if let Some(hc_ic) = state.proto.lookup_hc_named_ic(ic_idx) {
            let slow_block = builder.create_block();
            builder.set_cold_block(slow_block);
            let done_block = builder.create_block();
            let _res_param = builder.append_block_param(done_block, types::I64);

            if !hc_ic.override_builtins
                && let Some(guard) = &hc_ic.proto_cell
            {
                let cell_ptr = builder
                    .ins()
                    .iconst(state.ptr_ty, guard.version_ptr() as i64);
                let cur_ver = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                let ver_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
                let recv_blk = builder.create_block();
                builder.ins().brif(ver_ok, recv_blk, &[], slow_block, &[]);
                builder.switch_to_block(recv_blk);
                state.record_validity_cell(guard);
            }

            let (_cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
                builder,
                state,
                obj_v,
                slow_block,
                crate::gc::header::CellFlags::DICT_MODE.bits(),
            );
            let flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 7);
            let host_bit = builder.ins().band_imm_s(
                flags,
                i64::from(crate::gc::header::CellFlags::HAS_HOST_DATA.bits()),
            );
            let has_host = builder.ins().icmp_imm_s(IntCC::NotEqual, host_bit, 0);
            let ovr_bit = builder.ins().band_imm_s(
                flags,
                i64::from(crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits()),
            );
            let ovr_ok = if hc_ic.override_builtins {
                builder.ins().icmp_imm_s(IntCC::NotEqual, ovr_bit, 0)
            } else {
                builder.ins().icmp_imm_s(IntCC::Equal, ovr_bit, 0)
            };
            let shape_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, actual_shape, i64::from(hc_ic.shape));
            let ok = builder.ins().band(has_host, ovr_ok);
            let ok = builder.ins().band(ok, shape_ok);
            let ok = if !hc_ic.override_builtins {
                let actual_proto =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 8);
                let proto_ok = builder.ins().icmp_imm_s(
                    IntCC::Equal,
                    actual_proto,
                    i64::from(hc_ic.proto_idx),
                );
                builder.ins().band(ok, proto_ok)
            } else {
                ok
            };

            let hit_blk = builder.create_block();
            builder.ins().brif(ok, hit_blk, &[], slow_block, &[]);

            builder.switch_to_block(hit_blk);
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let hc_fn =
                state.load_helper_fn(builder, offset_of!(JitHelpers, host_collection_get_named));
            let proto_id_v = builder
                .ins()
                .iconst(types::I32, i64::from(state.caller_proto_id));
            let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
            let hc_inst = builder.ins().call_indirect(
                state.sigs.host_collection_get_named,
                hc_fn,
                &[state.ctx_ptr, obj_v, proto_id_v, name_v],
            );
            let hc_val = *builder.inst_results(hc_inst).first()?;
            state.reload_fuel(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            state.reload_fast_meta(builder);
            state.bump_ic_hit(builder);
            builder.ins().jump(done_block, &[BlockArg::Value(hc_val)]);

            builder.switch_to_block(slow_block);
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
            let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
            let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
            let inst = builder.ins().call_indirect(
                state.sigs.get_prop,
                fn_ptr,
                &[state.ctx_ptr, obj_v, name_v, ic_v],
            );
            let slow_val = *builder.inst_results(inst).first()?;
            state.reload_fuel(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            state.reload_fast_meta(builder);
            builder.ins().jump(done_block, &[BlockArg::Value(slow_val)]);

            builder.switch_to_block(done_block);
            state.clear_shape_facts();
            let res = builder.block_params(done_block)[0];
            state.write_reg(builder, dst, res, pc + 1)?;
            return Some(false);
        }
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
        let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
        let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
        let inst = builder.ins().call_indirect(
            state.sigs.get_prop,
            fn_ptr,
            &[state.ctx_ptr, obj_v, name_v, ic_v],
        );
        let val = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        state.clear_shape_facts();
        state.write_reg(builder, dst, val, pc + 1)?;
        return Some(false);
    }

    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let done_block = builder.create_block();
    let proto_block = if !ic_entries.is_empty() && has_any_proto {
        Some(builder.create_block())
    } else {
        None
    };
    let own_miss_block = proto_block.unwrap_or(slow_block);

    if is_length {
        let len_miss = builder.create_block();
        let (_str_off, str_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, STRING_HANDLE_PREFIX, len_miss);
        let str_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
        let str_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, str_len, i64::from(i32::MAX));
        let str_hit = builder.create_block();
        builder.ins().brif(str_ok, str_hit, &[], len_miss, &[]);

        builder.switch_to_block(str_hit);
        let boxed = state.box_i32(builder, str_len);
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(len_miss);
        let arr_miss = builder.create_block();
        let (_arr_off, arr_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, ARRAY_HANDLE_PREFIX, arr_miss);
        let arr_tag = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 0);
        let arr_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
        let want_arr_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
        let want_inline_tag = builder
            .ins()
            .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
        let is_vec_tag = builder.ins().icmp(IntCC::Equal, arr_tag, want_arr_tag);
        let is_inline_tag = builder.ins().icmp(IntCC::Equal, arr_tag, want_inline_tag);
        let arr_tag_ok = builder.ins().bor(is_vec_tag, is_inline_tag);
        let arr_len_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, arr_len, i64::from(i32::MAX));
        let arr_ok = builder.ins().band(arr_tag_ok, arr_len_ok);
        let arr_hit = builder.create_block();
        builder.ins().brif(arr_ok, arr_hit, &[], arr_miss, &[]);

        builder.switch_to_block(arr_hit);
        let boxed = state.box_i32(builder, arr_len);
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(arr_miss);
        let ta_miss = builder.create_block();
        let (_ta_off, ta_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, TYPED_ARRAY_HANDLE_PREFIX, ta_miss);
        let ta_tag = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ta_hdr, 0);
        let ta_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ta_hdr, 12);
        let ta_data_ptr = builder
            .ins()
            .load(state.ptr_ty, MemFlagsData::trusted(), ta_hdr, 24);
        let min_ta = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_I8));
        let max_ta = builder
            .ins()
            .iconst(types::I32, i64::from(FAST_META_TA_F32));
        let ge_min = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, ta_tag, min_ta);
        let le_max = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, ta_tag, max_ta);
        let ta_tag_ok = builder.ins().band(ge_min, le_max);
        let ta_len_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, ta_len, i64::from(i32::MAX));
        let ta_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ta_data_ptr, 0);
        let ta_ok = builder.ins().band(ta_tag_ok, ta_len_ok);
        let ta_ok = builder.ins().band(ta_ok, ta_ptr_ok);
        let ta_hit = builder.create_block();
        builder.ins().brif(ta_ok, ta_hit, &[], ta_miss, &[]);

        builder.switch_to_block(ta_hit);
        let boxed = state.box_i32(builder, ta_len);
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(ta_miss);
        let hc_miss = builder.create_block();
        let (_hc_off, hc_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, OBJECT_HANDLE_PREFIX, hc_miss);
        let hc_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hc_hdr, 7);
        let hc_bit = builder.ins().band_imm_s(
            hc_flags,
            i64::from(crate::gc::header::CellFlags::HAS_HOST_DATA.bits()),
        );
        let is_hc = builder.ins().icmp_imm_s(IntCC::NotEqual, hc_bit, 0);
        let hc_hit = builder.create_block();
        builder.set_cold_block(hc_hit);
        builder.ins().brif(is_hc, hc_hit, &[], hc_miss, &[]);

        builder.switch_to_block(hc_hit);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let hc_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, host_collection_length));
        let hc_inst = builder.ins().call_indirect(
            state.sigs.host_collection_length,
            hc_fn,
            &[state.ctx_ptr, obj_v],
        );
        let hc_val = *builder.inst_results(hc_inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, hc_val);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(hc_miss);
        if ic_entries.is_empty() && !has_any_proto {
            builder.ins().jump(slow_block, &[]);
        }
    }

    if is_prototype {
        let proto_miss = builder.create_block();
        let (_fn_off, fn_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, FUNCTION_HANDLE_PREFIX, proto_miss);
        let props_idx = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 20);
        let fn_prototype_idx = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 16);
        let no_props = builder.ins().icmp_imm_s(IntCC::Equal, props_idx, 0);
        let has_proto = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, fn_prototype_idx, 0);
        let fn_proto_ok = builder.ins().band(no_props, has_proto);
        let fn_proto_hit = builder.create_block();
        builder
            .ins()
            .brif(fn_proto_ok, fn_proto_hit, &[], proto_miss, &[]);

        builder.switch_to_block(fn_proto_hit);
        let proto_u64 = builder.ins().uextend(types::I64, fn_prototype_idx);
        let prefix_bits = builder
            .ins()
            .iconst(types::I64, ((OBJECT_HANDLE_PREFIX as u64) << 32) as i64);
        let val = builder.ins().bor(prefix_bits, proto_u64);
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, val);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(proto_miss);
        if ic_entries.is_empty() && !has_any_proto {
            builder.ins().jump(slow_block, &[]);
        }
    }

    if !ic_entries.is_empty() {
        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            own_miss_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let actual_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );

        for entry in ic_entries {
            let Some(_byte_off) = entry
                .slot
                .checked_mul(8)
                .and_then(|v| i32::try_from(v).ok())
            else {
                continue;
            };
            let want_shape = builder.ins().iconst(types::I32, i64::from(entry.shape.0));
            let slot_const = builder.ins().iconst(types::I32, i64::from(entry.slot));
            let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
            let slot_ok = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, slot_const, actual_len);
            let hit = builder.ins().band(shape_ok, slot_ok);

            let hit_block = builder.create_block();
            let next_check = builder.create_block();
            builder.ins().brif(hit, hit_block, &[], next_check, &[]);

            builder.switch_to_block(hit_block);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                cell_off,
                hdr_ptr,
                entry.slot,
                own_miss_block,
            );
            let val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 0);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done_block, &[]);

            builder.switch_to_block(next_check);
        }
        if ic_own_truncated
            && let Some(Some(crate::atom::PropertyKey::String(atom))) =
                state.proto.const_keys.get(name_idx as usize)
            && atom.0 < u32::MAX
        {
            let atom_v = builder.ins().iconst(types::I32, i64::from(atom.0 + 1));
            let mega_val = emit_mega_prop_get(
                builder,
                state,
                hdr_ptr,
                actual_shape,
                atom_v,
                own_miss_block,
            );
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, mega_val, 0);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, mega_val);
            builder.ins().jump(done_block, &[]);
        } else {
            builder.ins().jump(own_miss_block, &[]);
        }
    }

    if use_poly_proto && has_poly_proto {
        if let Some(pb) = proto_block {
            builder.switch_to_block(pb);
        }
        // 1. Check deduplicated validity cells for all cached entries.
        let mut cell_ok = builder.ins().iconst(types::I8, 1);
        let mut checked_cells: Vec<crate::vm::ValidityCellGuard> = Vec::new();
        for e in &poly_proto_entries {
            if let Some(guard) = e.cell.as_ref()
                && !checked_cells.iter().any(|g| {
                    std::sync::Arc::ptr_eq(&g.cell, &guard.cell) && g.version == guard.version
                })
            {
                let cell_ptr = builder
                    .ins()
                    .iconst(state.ptr_ty, guard.version_ptr() as i64);
                let cur_ver = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                let eq = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
                cell_ok = builder.ins().band(cell_ok, eq);
                state.record_validity_cell(guard);
                checked_cells.push(guard.clone());
            }
        }
        let recv_check = builder.create_block();
        builder
            .ins()
            .brif(cell_ok, recv_check, &[], slow_block, &[]);

        builder.switch_to_block(recv_check);
        let (recv_off, recv_hdr, recv_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            slow_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let recv_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), recv_hdr, 8);

        for entry in &poly_proto_entries {
            let want_shape = builder
                .ins()
                .iconst(types::I32, i64::from(entry.receiver_shape.0));
            let want_proto_idx = entry.expected_proto.map_or(0, |h| h.index());
            let want_proto = builder.ins().iconst(types::I32, i64::from(want_proto_idx));
            let shape_ok = builder.ins().icmp(IntCC::Equal, recv_shape, want_shape);
            let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
            let match_ok = builder.ins().band(shape_ok, proto_ok);

            let hit_blk = builder.create_block();
            let next_blk = builder.create_block();
            builder.ins().brif(match_ok, hit_blk, &[], next_blk, &[]);

            builder.switch_to_block(hit_blk);
            if entry.getter.is_some()
                && let Some(fg_id) = entry.fast_getter_id
            {
                let fg_id_v = builder.ins().iconst(types::I32, i64::from(fg_id));
                let fn_ptr =
                    state.load_helper_fn(builder, offset_of!(JitHelpers, call_fast_getter));
                let inst = builder.ins().call_indirect(
                    state.sigs.call_fast_getter,
                    fn_ptr,
                    &[state.ctx_ptr, fg_id_v, obj_v],
                );
                let fast_ret = *builder.inst_results(inst).first()?;
                let status = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, fast_status) as i32,
                );
                let ok = builder.ins().icmp_imm_s(IntCC::Equal, status, 0);
                let fg_hit_blk = builder.create_block();
                builder.ins().brif(ok, fg_hit_blk, &[], slow_block, &[]);
                builder.switch_to_block(fg_hit_blk);
                state.bump_ic_hit(builder);
                builder.def_var(state.tmp_i64, fast_ret);
                builder.ins().jump(done_block, &[]);
            } else if let Some(getter_val) = entry.getter
                && !(state.is_large_fn && !state.optimize)
                && let Some(g_pid) = entry.getter_proto_id
                && let Some(getter_view) = (state.lookup_callee)(g_pid)
                && is_pure_inline_callee_with_lookup(getter_view.proto, state.lookup_callee)
            {
                let callee_v = builder
                    .ins()
                    .iconst(types::I64, getter_val.to_bits() as i64);
                let g_ctx_off = emit_inline_callee_ctx_off(builder, state, callee_v, slow_block);
                state.bump_ic_hit(builder);
                emit_inlined_pure_callee(
                    builder,
                    state,
                    getter_view,
                    g_pid,
                    pc,
                    obj_v,
                    Some(KnownObjFact {
                        shape: entry.receiver_shape,
                        cell_idx: recv_off,
                        hdr_ptr: recv_hdr,
                        not_proto_frozen: false,
                    }),
                    Some(g_ctx_off),
                    &[],
                    slow_block,
                    done_block,
                );
            } else if let Some(getter_val) = entry.getter
                && let Some(g_pid) = entry.getter_proto_id
            {
                let callee_v = builder
                    .ins()
                    .iconst(types::I64, getter_val.to_bits() as i64);
                emit_direct_call_sequence(
                    builder,
                    state,
                    pc,
                    callee_v,
                    obj_v,
                    &[],
                    Some(g_pid),
                    true,
                    slow_block,
                    done_block,
                )?;
            } else if entry.getter.is_none() {
                let holder_off_i32 = builder
                    .ins()
                    .iconst(types::I32, i64::from(entry.holder_handle.index()));
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                let holder_ok_off = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
                let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
                let holder_load = builder.create_block();
                builder
                    .ins()
                    .brif(holder_addr_ok, holder_load, &[], slow_block, &[]);

                builder.switch_to_block(holder_load);
                let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                let holder_flags =
                    builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
                let dict_bit = builder.ins().band_imm_s(
                    holder_flags,
                    i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                );
                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                let holder_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    holder_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let slot_const = builder
                    .ins()
                    .iconst(types::I32, i64::from(entry.holder_slot));
                let slot_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, slot_const, holder_len);
                let holder_ok = builder.ins().band(not_dict, slot_ok);
                let holder_hit = builder.create_block();
                builder
                    .ins()
                    .brif(holder_ok, holder_hit, &[], slow_block, &[]);

                builder.switch_to_block(holder_hit);
                let slot = emit_arena_slot_addr(
                    builder,
                    state,
                    holder_off_i32,
                    holder_hdr,
                    entry.holder_slot,
                    slow_block,
                );
                let loaded_val =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                #[cfg(feature = "ic-check")]
                emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, loaded_val, 1);
                state.bump_ic_hit(builder);
                builder.def_var(state.tmp_i64, loaded_val);
                builder.ins().jump(done_block, &[]);
            } else {
                builder.ins().jump(slow_block, &[]);
            }

            builder.switch_to_block(next_blk);
        }

        let live_ic_ptr = ProtoView {
            proto: state.proto,
            live_proto_ics_base: state.live_proto_ics_base,
            live_proto_ics_len: state.live_proto_ics_len,
        }
        .live_proto_ic_addr(ic_idx)
        .map(|addr| builder.ins().iconst(state.ptr_ty, addr as i64));

        if let Some(lp) = live_ic_ptr {
            let live_cell_ptr = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, cell_ptr) as i32,
            );
            let live_cur_ver =
                builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), live_cell_ptr, 0);
            let live_exp_ver = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, expected_version) as i32,
            );
            let live_epoch_ok = builder.ins().icmp(IntCC::Equal, live_cur_ver, live_exp_ver);
            let live_shape = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, receiver_shape) as i32,
            );
            let live_shape_ok = builder.ins().icmp(IntCC::Equal, recv_shape, live_shape);
            let live_want_proto = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, expected_proto_idx) as i32,
            );
            let live_is_none = builder.ins().icmp_imm_s(
                IntCC::Equal,
                live_want_proto,
                i64::from(FAST_META_NO_PROTO),
            );
            let zero_i32 = builder.ins().iconst(types::I32, 0);
            let live_proto = builder
                .ins()
                .select(live_is_none, zero_i32, live_want_proto);
            let live_proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, live_proto);
            let live_ep_sh = builder.ins().band(live_epoch_ok, live_shape_ok);
            let live_match = builder.ins().band(live_ep_sh, live_proto_ok);
            let live_holder_blk = builder.create_block();
            builder
                .ins()
                .brif(live_match, live_holder_blk, &[], slow_block, &[]);

            builder.switch_to_block(live_holder_blk);
            let pure_getter = poly_proto_entries.iter().find_map(|e| {
                if e.getter.is_some()
                    && !(state.is_large_fn && !state.optimize)
                    && let Some(g_pid) = e.getter_proto_id
                    && let Some(view) = (state.lookup_callee)(g_pid)
                    && is_pure_inline_callee_with_lookup(view.proto, state.lookup_callee)
                {
                    Some((g_pid, view))
                } else {
                    None
                }
            });
            let fast_getter = poly_proto_entries.iter().find_map(|e| {
                if e.getter.is_some() {
                    e.fast_getter_id
                } else {
                    None
                }
            });
            let direct_getter = poly_proto_entries
                .iter()
                .find_map(|e| e.getter.zip(e.getter_proto_id));
            if let Some((g_pid, getter_view)) = pure_getter {
                let live_gpid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                );
                let gpid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(g_pid));
                let g_ok_blk = builder.create_block();
                builder.ins().brif(gpid_ok, g_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(g_ok_blk);
                let live_gbits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_bits) as i32,
                );
                let g_ctx_off = emit_inline_callee_ctx_off(builder, state, live_gbits, slow_block);
                state.bump_ic_hit(builder);
                emit_inlined_pure_callee(
                    builder,
                    state,
                    getter_view,
                    g_pid,
                    pc,
                    obj_v,
                    None,
                    Some(g_ctx_off),
                    &[],
                    slow_block,
                    done_block,
                );
            } else if let Some(fg_id) = fast_getter {
                let live_fgid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, fast_getter_id) as i32,
                );
                let fgid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_fgid, i64::from(fg_id));
                let fg_ok_blk = builder.create_block();
                builder.ins().brif(fgid_ok, fg_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(fg_ok_blk);
                let fg_id_v = builder.ins().iconst(types::I32, i64::from(fg_id));
                let fn_ptr =
                    state.load_helper_fn(builder, offset_of!(JitHelpers, call_fast_getter));
                let inst = builder.ins().call_indirect(
                    state.sigs.call_fast_getter,
                    fn_ptr,
                    &[state.ctx_ptr, fg_id_v, obj_v],
                );
                let fast_ret = *builder.inst_results(inst).first()?;
                let status = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, fast_status) as i32,
                );
                let ok = builder.ins().icmp_imm_s(IntCC::Equal, status, 0);
                let fg_hit_blk = builder.create_block();
                builder.ins().brif(ok, fg_hit_blk, &[], slow_block, &[]);
                builder.switch_to_block(fg_hit_blk);
                state.bump_ic_hit(builder);
                builder.def_var(state.tmp_i64, fast_ret);
                builder.ins().jump(done_block, &[]);
            } else if let Some((_getter_val, g_pid)) = direct_getter {
                let live_gpid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                );
                let gpid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(g_pid));
                let g_ok_blk = builder.create_block();
                builder.ins().brif(gpid_ok, g_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(g_ok_blk);
                let callee_v = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_bits) as i32,
                );
                let callee_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, callee_v, 0);
                let call_blk = builder.create_block();
                builder
                    .ins()
                    .brif(callee_nz, call_blk, &[], slow_block, &[]);
                builder.switch_to_block(call_blk);
                emit_direct_call_sequence(
                    builder,
                    state,
                    pc,
                    callee_v,
                    obj_v,
                    &[],
                    Some(g_pid),
                    true,
                    slow_block,
                    done_block,
                )?;
            } else {
                let live_gpid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                );
                let live_fgid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, fast_getter_id) as i32,
                );
                let not_getter =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(u32::MAX as i32));
                let not_fast_getter =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, live_fgid, i64::from(u32::MAX as i32));
                let is_data = builder.ins().band(not_getter, not_fast_getter);
                let holder_idx_check = builder.create_block();
                builder
                    .ins()
                    .brif(is_data, holder_idx_check, &[], slow_block, &[]);

                builder.switch_to_block(holder_idx_check);
                let holder_off_i32 = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, holder_idx) as i32,
                );
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                let holder_ok_off = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
                let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
                let holder_load = builder.create_block();
                builder
                    .ins()
                    .brif(holder_addr_ok, holder_load, &[], slow_block, &[]);

                builder.switch_to_block(holder_load);
                let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                let holder_flags =
                    builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
                let dict_bit = builder.ins().band_imm_s(
                    holder_flags,
                    i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                );
                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                let holder_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    holder_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let slot_val = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, holder_slot) as i32,
                );
                let slot_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, slot_val, holder_len);
                let holder_ok = builder.ins().band(not_dict, slot_ok);
                let holder_hit = builder.create_block();
                builder
                    .ins()
                    .brif(holder_ok, holder_hit, &[], slow_block, &[]);

                builder.switch_to_block(holder_hit);
                let is_inline = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThan,
                    slot_val,
                    INLINE_PROP_SLOTS as i64,
                );
                let inline_blk = builder.create_block();
                let overflow_blk = builder.create_block();
                let loaded_blk = builder.create_block();
                builder.append_block_param(loaded_blk, types::I64);
                builder
                    .ins()
                    .brif(is_inline, inline_blk, &[], overflow_blk, &[]);

                builder.switch_to_block(inline_blk);
                let slot_off_i32 = builder.ins().ishl_imm_s(slot_val, 3);
                let slot_off = if state.ptr_ty == types::I32 {
                    slot_off_i32
                } else {
                    builder.ins().uextend(state.ptr_ty, slot_off_i32)
                };
                let inl_ptr = builder.ins().iadd(holder_hdr, slot_off);
                let inl_val = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), inl_ptr, 16);
                builder.ins().jump(
                    loaded_blk,
                    &[cranelift_codegen::ir::BlockArg::Value(inl_val)],
                );

                builder.switch_to_block(overflow_blk);
                let ov = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), holder_hdr, 12);
                let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                let overflow_hdr_blk = builder.create_block();
                builder
                    .ins()
                    .brif(ov_ok, overflow_hdr_blk, &[], slow_block, &[]);

                builder.switch_to_block(overflow_hdr_blk);
                let ov_hdr = emit_arena_hdr(builder, state, ov);
                let ov_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                let ov_idx = builder
                    .ins()
                    .iadd_imm_s(slot_val, -(INLINE_PROP_SLOTS as i64));
                let ov_idx_ok = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
                let overflow_load_blk = builder.create_block();
                builder
                    .ins()
                    .brif(ov_idx_ok, overflow_load_blk, &[], slow_block, &[]);

                builder.switch_to_block(overflow_load_blk);
                let ov_off_i32 = builder.ins().ishl_imm_s(ov_idx, 3);
                let ov_off = if state.ptr_ty == types::I32 {
                    ov_off_i32
                } else {
                    builder.ins().uextend(state.ptr_ty, ov_off_i32)
                };
                let ov_ptr = builder.ins().iadd(ov_hdr, ov_off);
                let ov_val = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ov_ptr, 24);
                builder.ins().jump(
                    loaded_blk,
                    &[cranelift_codegen::ir::BlockArg::Value(ov_val)],
                );

                builder.switch_to_block(loaded_blk);
                let val = builder.block_params(loaded_blk)[0];
                #[cfg(feature = "ic-check")]
                emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 1);
                state.bump_ic_hit(builder);
                builder.def_var(state.tmp_i64, val);
                builder.ins().jump(done_block, &[]);
            }
        } else {
            builder.ins().jump(slow_block, &[]);
        }
    }

    if let Some(entry) = proto_ic {
        if let Some(pb) = proto_block {
            builder.switch_to_block(pb);
        }
        let reload_ps = (entry.receiver_kind == crate::value::HeapKind::Object
            && entry.getter.is_none())
        .then_some(entry.proto_shape)
        .flatten();
        let reload_proto_b = reload_ps.map(|_| builder.create_block());
        let proto_miss_blk = reload_proto_b.unwrap_or(slow_block);
        let live_ic_ptr = (entry.receiver_kind == crate::value::HeapKind::Object)
            .then(|| {
                ProtoView {
                    proto: state.proto,
                    live_proto_ics_base: state.live_proto_ics_base,
                    live_proto_ics_len: state.live_proto_ics_len,
                }
                .live_proto_ic_addr(ic_idx)
            })
            .flatten()
            .map(|addr| builder.ins().iconst(state.ptr_ty, addr as i64));

        // 1. Check validity cell version (via LiveProtoIc or baked cell pointer).
        let ver_ok = if let Some(lp) = live_ic_ptr {
            let cell_ptr = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, cell_ptr) as i32,
            );
            let cur_ver = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
            let want_ver = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, expected_version) as i32,
            );
            builder.ins().icmp(IntCC::Equal, cur_ver, want_ver)
        } else if let Some(guard) = entry.cell.as_ref() {
            let cell_ptr = builder
                .ins()
                .iconst(state.ptr_ty, guard.version_ptr() as i64);
            let cur_ver = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
            state.record_validity_cell(guard);
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64)
        } else {
            builder.ins().iconst(types::I8, 1)
        };
        let recv_check = builder.create_block();
        builder
            .ins()
            .brif(ver_ok, recv_check, &[], proto_miss_blk, &[]);

        builder.switch_to_block(recv_check);
        let holder_check = builder.create_block();

        let fn_own_bag = entry.receiver_kind == crate::value::HeapKind::Function
            && entry.holder_handle.kind() == crate::value::HeapKind::Function
            && entry.getter.is_none();

        // 2. Receiver shape/kind/proto guard.
        let mut mono_recv_fact: Option<KnownObjFact> = None;
        match entry.receiver_kind {
            crate::value::HeapKind::Object => {
                let (recv_off, recv_hdr, recv_shape) = emit_arena_object_hdr(
                    builder,
                    state,
                    obj_v,
                    slow_block,
                    crate::gc::header::CellFlags::DICT_MODE.bits()
                        | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
                );
                mono_recv_fact = Some(KnownObjFact {
                    shape: entry.receiver_shape,
                    cell_idx: recv_off,
                    hdr_ptr: recv_hdr,
                    not_proto_frozen: false,
                });
                let want_shape = if let Some(lp) = live_ic_ptr {
                    builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, receiver_shape) as i32,
                    )
                } else {
                    builder
                        .ins()
                        .iconst(types::I32, i64::from(entry.receiver_shape.0))
                };
                let shape_ok = builder.ins().icmp(IntCC::Equal, recv_shape, want_shape);
                let recv_proto =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), recv_hdr, 8);
                let want_proto = if let Some(lp) = live_ic_ptr {
                    let live_want = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        lp,
                        offset_of!(crate::ic::LiveProtoIc, expected_proto_idx) as i32,
                    );
                    let is_none = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        live_want,
                        i64::from(FAST_META_NO_PROTO),
                    );
                    let zero = builder.ins().iconst(types::I32, 0);
                    builder.ins().select(is_none, zero, live_want)
                } else {
                    let want_proto_idx = entry.expected_proto.map_or(0, |h| h.index());
                    builder.ins().iconst(types::I32, i64::from(want_proto_idx))
                };
                let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                let recv_ok = builder.ins().band(shape_ok, proto_ok);
                builder
                    .ins()
                    .brif(recv_ok, holder_check, &[], proto_miss_blk, &[]);
            }
            crate::value::HeapKind::String => {
                let shift_32 = builder.ins().iconst(types::I64, 32);
                let prefix = builder.ins().ushr(obj_v, shift_32);
                let want_prefix = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let realm_proto = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, string_proto_idx) as i32,
                );
                let want_proto = builder.ins().iconst(
                    types::I32,
                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                );
                let proto_ok = builder.ins().icmp(IntCC::Equal, realm_proto, want_proto);
                let recv_ok = builder.ins().band(prefix_ok, proto_ok);
                builder
                    .ins()
                    .brif(recv_ok, holder_check, &[], slow_block, &[]);
            }
            crate::value::HeapKind::Symbol => {
                let shift_32 = builder.ins().iconst(types::I64, 32);
                let prefix = builder.ins().ushr(obj_v, shift_32);
                let want_prefix = builder.ins().iconst(
                    types::I64,
                    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::Symbol as u8 as i64),
                );
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let realm_proto = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, symbol_proto_idx) as i32,
                );
                let want_proto = builder.ins().iconst(
                    types::I32,
                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                );
                let proto_ok = builder.ins().icmp(IntCC::Equal, realm_proto, want_proto);
                let recv_ok = builder.ins().band(prefix_ok, proto_ok);
                builder
                    .ins()
                    .brif(recv_ok, holder_check, &[], slow_block, &[]);
            }
            crate::value::HeapKind::Function => {
                let (_fn_off, fn_hdr) =
                    emit_arena_kind_hdr(builder, state, obj_v, FUNCTION_HANDLE_PREFIX, slow_block);
                let props_idx = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 20);
                if fn_own_bag {
                    let has_bag = builder.ins().icmp_imm_s(IntCC::NotEqual, props_idx, 0);
                    builder
                        .ins()
                        .brif(has_bag, holder_check, &[], slow_block, &[]);
                } else {
                    let fn_proto =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 8);
                    let fn_state = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        fn_hdr,
                        FN_STATE_OFFSET,
                    );
                    let masked_state = builder.ins().band_imm_s(fn_state, 0b11);
                    let is_plain = builder.ins().icmp_imm_s(IntCC::Equal, masked_state, 0);
                    let is_default = builder.ins().icmp_imm_s(IntCC::Equal, fn_proto, 0);
                    let use_realm_proto = builder.ins().band(is_default, is_plain);
                    let realm_fn_proto = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, function_proto_idx) as i32,
                    );
                    let eff_proto = builder
                        .ins()
                        .select(use_realm_proto, realm_fn_proto, fn_proto);
                    let want_proto_idx = entry.expected_proto.map_or(0, Handle::index);
                    let want_proto = builder.ins().iconst(types::I32, i64::from(want_proto_idx));
                    let eff_nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, eff_proto, 0);
                    let proto_eq = builder.ins().icmp(IntCC::Equal, eff_proto, want_proto);
                    let proto_ok = builder.ins().band(eff_nonzero, proto_eq);
                    let no_props = builder.ins().icmp_imm_s(IntCC::Equal, props_idx, 0);
                    let recv_ok = builder.ins().band(proto_ok, no_props);
                    builder
                        .ins()
                        .brif(recv_ok, holder_check, &[], slow_block, &[]);
                }
            }
            crate::value::HeapKind::TypedArray => {
                let (_recv_off, recv_hdr) = emit_arena_kind_hdr(
                    builder,
                    state,
                    obj_v,
                    TYPED_ARRAY_HANDLE_PREFIX,
                    slow_block,
                );
                let ta_tag = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), recv_hdr, 0);
                let want_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(entry.receiver_shape.0));
                let tag_ok = builder.ins().icmp(IntCC::Equal, ta_tag, want_tag);
                let recv_proto =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), recv_hdr, 8);
                let want_proto = builder.ins().iconst(
                    types::I32,
                    i64::from(entry.expected_proto.map_or(0, Handle::index)),
                );
                let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                let props_len_ptr = builder.ins().load(
                    state.ptr_ty,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, array_props_len_ptr) as i32,
                );
                let props_len =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), props_len_ptr, 0);
                let no_array_props = builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0);
                let tag_proto_ok = builder.ins().band(tag_ok, proto_ok);
                let recv_ok = builder.ins().band(tag_proto_ok, no_array_props);
                builder
                    .ins()
                    .brif(recv_ok, holder_check, &[], slow_block, &[]);
            }
            kind => {
                if let Some(want_kind_prefix) = builtin_proto_handle_prefix(kind) {
                    let (_recv_off, recv_hdr) =
                        emit_arena_kind_hdr(builder, state, obj_v, want_kind_prefix, slow_block);
                    let recv_proto =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), recv_hdr, 8);
                    let want_proto = builder.ins().iconst(
                        types::I32,
                        i64::from(entry.expected_proto.map_or(0, Handle::index)),
                    );
                    let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                    let props_len_ptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, array_props_len_ptr) as i32,
                    );
                    let props_len =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), props_len_ptr, 0);
                    let no_array_props = builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0);
                    let recv_ok = builder.ins().band(proto_ok, no_array_props);
                    builder
                        .ins()
                        .brif(recv_ok, holder_check, &[], slow_block, &[]);
                } else {
                    builder.ins().jump(slow_block, &[]);
                }
            }
        }

        // 3. Either read a function own-bag slot, invoke a fast host getter, inline a pure
        // prototype getter, or load a plain data slot from the cached holder.
        builder.switch_to_block(holder_check);
        if fn_own_bag {
            let fn_off = builder.ins().ireduce(types::I32, obj_v);
            let fn_hdr = emit_arena_hdr(builder, state, fn_off);
            let props_idx = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, 20);
            let bag_hdr = emit_arena_hdr(builder, state, props_idx);
            let bag_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), bag_hdr, 7);
            let dict_bit = builder.ins().band_imm_s(
                bag_flags,
                i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
            );
            let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
            let bag_shape = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), bag_hdr, 0);
            let want_shape = builder
                .ins()
                .iconst(types::I32, i64::from(entry.receiver_shape.0));
            let shape_ok = builder.ins().icmp(IntCC::Equal, bag_shape, want_shape);
            let bag_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                bag_hdr,
                (16 + INLINE_PROP_SLOTS * 8) as i32,
            );
            let slot_const = builder
                .ins()
                .iconst(types::I32, i64::from(entry.holder_slot));
            let slot_ok = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, slot_const, bag_len);
            let ok1 = builder.ins().band(not_dict, shape_ok);
            let bag_ok = builder.ins().band(ok1, slot_ok);
            let bag_hit = builder.create_block();
            builder.ins().brif(bag_ok, bag_hit, &[], slow_block, &[]);

            builder.switch_to_block(bag_hit);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                props_idx,
                bag_hdr,
                entry.holder_slot,
                slow_block,
            );
            let loaded_val =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, loaded_val, 0);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, loaded_val);
            builder.ins().jump(done_block, &[]);
        } else if entry.getter.is_some()
            && let Some(fg_id) = entry.fast_getter_id
        {
            if let Some(lp) = live_ic_ptr {
                let live_fgid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, fast_getter_id) as i32,
                );
                let fgid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_fgid, i64::from(fg_id));
                let fg_ok_blk = builder.create_block();
                builder.ins().brif(fgid_ok, fg_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(fg_ok_blk);
            }
            let fg_id_v = builder.ins().iconst(types::I32, i64::from(fg_id));
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call_fast_getter));
            let inst = builder.ins().call_indirect(
                state.sigs.call_fast_getter,
                fn_ptr,
                &[state.ctx_ptr, fg_id_v, obj_v],
            );
            let fast_ret = *builder.inst_results(inst).first()?;
            let status = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, fast_status) as i32,
            );
            let ok = builder.ins().icmp_imm_s(IntCC::Equal, status, 0);
            let fg_hit_blk = builder.create_block();
            builder.ins().brif(ok, fg_hit_blk, &[], slow_block, &[]);
            builder.switch_to_block(fg_hit_blk);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, fast_ret);
            builder.ins().jump(done_block, &[]);
        } else if entry.getter.is_some()
            && !(state.is_large_fn && !state.optimize)
            && let Some(g_pid) = entry.getter_proto_id
            && let Some(getter_view) = (state.lookup_callee)(g_pid)
            && is_pure_inline_callee_with_lookup(getter_view.proto, state.lookup_callee)
        {
            if let Some(lp) = live_ic_ptr {
                let live_gpid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                );
                let gpid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(g_pid));
                let getter_ok_blk = builder.create_block();
                builder
                    .ins()
                    .brif(gpid_ok, getter_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(getter_ok_blk);
            }
            let g_bits = if let Some(lp) = live_ic_ptr {
                builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_bits) as i32,
                )
            } else {
                builder
                    .ins()
                    .iconst(types::I64, entry.getter.map_or(0, |v| v.to_bits() as i64))
            };
            let g_ctx_off = emit_inline_callee_ctx_off(builder, state, g_bits, slow_block);
            state.bump_ic_hit(builder);
            emit_inlined_pure_callee(
                builder,
                state,
                getter_view,
                g_pid,
                pc,
                obj_v,
                mono_recv_fact,
                Some(g_ctx_off),
                &[],
                slow_block,
                done_block,
            );
        } else if let Some(getter_val) = entry.getter
            && let Some(g_pid) = entry.getter_proto_id
        {
            let callee_v = if let Some(lp) = live_ic_ptr {
                let live_gpid = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
                );
                let gpid_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(g_pid));
                let getter_ok_blk = builder.create_block();
                builder
                    .ins()
                    .brif(gpid_ok, getter_ok_blk, &[], slow_block, &[]);
                builder.switch_to_block(getter_ok_blk);
                let callee_v = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    lp,
                    offset_of!(crate::ic::LiveProtoIc, getter_bits) as i32,
                );
                let callee_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, callee_v, 0);
                let call_blk = builder.create_block();
                builder
                    .ins()
                    .brif(callee_nz, call_blk, &[], slow_block, &[]);
                builder.switch_to_block(call_blk);
                callee_v
            } else {
                builder
                    .ins()
                    .iconst(types::I64, getter_val.to_bits() as i64)
            };
            emit_direct_call_sequence(
                builder,
                state,
                pc,
                callee_v,
                obj_v,
                &[],
                Some(g_pid),
                true,
                slow_block,
                done_block,
            )?;
        } else if let Some(lp) = live_ic_ptr {
            let live_gpid = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
            );
            let not_getter =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(u32::MAX as i32));
            let holder_idx_check = builder.create_block();
            builder
                .ins()
                .brif(not_getter, holder_idx_check, &[], slow_block, &[]);

            builder.switch_to_block(holder_idx_check);
            let holder_off_i32 = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, holder_idx) as i32,
            );
            let arena_ok = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
            let holder_ok_off = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
            let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
            let holder_load = builder.create_block();
            builder
                .ins()
                .brif(holder_addr_ok, holder_load, &[], slow_block, &[]);

            builder.switch_to_block(holder_load);
            let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
            let holder_flags =
                builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
            let dict_bit = builder.ins().band_imm_s(
                holder_flags,
                i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
            );
            let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
            let holder_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                holder_hdr,
                (16 + INLINE_PROP_SLOTS * 8) as i32,
            );
            let slot_val = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                lp,
                offset_of!(crate::ic::LiveProtoIc, holder_slot) as i32,
            );
            let slot_ok = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, slot_val, holder_len);
            let holder_ok = builder.ins().band(not_dict, slot_ok);
            let holder_hit = builder.create_block();
            builder
                .ins()
                .brif(holder_ok, holder_hit, &[], slow_block, &[]);

            builder.switch_to_block(holder_hit);
            let is_inline = builder.ins().icmp_imm_s(
                IntCC::UnsignedLessThan,
                slot_val,
                INLINE_PROP_SLOTS as i64,
            );
            let inline_blk = builder.create_block();
            let overflow_blk = builder.create_block();
            let loaded_blk = builder.create_block();
            builder.append_block_param(loaded_blk, types::I64);
            builder
                .ins()
                .brif(is_inline, inline_blk, &[], overflow_blk, &[]);

            builder.switch_to_block(inline_blk);
            let slot_off_i32 = builder.ins().ishl_imm_s(slot_val, 3);
            let slot_off = if state.ptr_ty == types::I32 {
                slot_off_i32
            } else {
                builder.ins().uextend(state.ptr_ty, slot_off_i32)
            };
            let inl_ptr = builder.ins().iadd(holder_hdr, slot_off);
            let inl_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), inl_ptr, 16);
            builder.ins().jump(
                loaded_blk,
                &[cranelift_codegen::ir::BlockArg::Value(inl_val)],
            );

            builder.switch_to_block(overflow_blk);
            let ov = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), holder_hdr, 12);
            let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
            let overflow_hdr_blk = builder.create_block();
            builder
                .ins()
                .brif(ov_ok, overflow_hdr_blk, &[], slow_block, &[]);

            builder.switch_to_block(overflow_hdr_blk);
            let ov_hdr = emit_arena_hdr(builder, state, ov);
            let ov_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
            let ov_idx = builder
                .ins()
                .iadd_imm_s(slot_val, -(INLINE_PROP_SLOTS as i64));
            let ov_idx_ok = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
            let overflow_load_blk = builder.create_block();
            builder
                .ins()
                .brif(ov_idx_ok, overflow_load_blk, &[], slow_block, &[]);

            builder.switch_to_block(overflow_load_blk);
            let ov_off_i32 = builder.ins().ishl_imm_s(ov_idx, 3);
            let ov_off = if state.ptr_ty == types::I32 {
                ov_off_i32
            } else {
                builder.ins().uextend(state.ptr_ty, ov_off_i32)
            };
            let ov_ptr = builder.ins().iadd(ov_hdr, ov_off);
            let ov_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), ov_ptr, 24);
            builder.ins().jump(
                loaded_blk,
                &[cranelift_codegen::ir::BlockArg::Value(ov_val)],
            );

            builder.switch_to_block(loaded_blk);
            let val = builder.block_params(loaded_blk)[0];
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 1);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done_block, &[]);
        } else {
            let holder_idx_val = entry.holder_handle.index();
            if holder_idx_val == 0 {
                builder.ins().jump(proto_miss_blk, &[]);
            } else {
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                let holder_load = builder.create_block();
                builder
                    .ins()
                    .brif(arena_ok, holder_load, &[], slow_block, &[]);

                builder.switch_to_block(holder_load);
                let holder_off_i32 = builder.ins().iconst(types::I32, i64::from(holder_idx_val));
                let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
                let holder_flags =
                    builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
                let dict_bit = builder.ins().band_imm_s(
                    holder_flags,
                    i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
                );
                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
                let holder_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    holder_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let slot_const = builder
                    .ins()
                    .iconst(types::I32, i64::from(entry.holder_slot));
                let slot_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, slot_const, holder_len);
                let holder_ok = builder.ins().band(not_dict, slot_ok);
                let holder_hit = builder.create_block();
                builder
                    .ins()
                    .brif(holder_ok, holder_hit, &[], slow_block, &[]);

                builder.switch_to_block(holder_hit);
                let slot = emit_arena_slot_addr(
                    builder,
                    state,
                    holder_off_i32,
                    holder_hdr,
                    entry.holder_slot,
                    slow_block,
                );
                let val =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                #[cfg(feature = "ic-check")]
                emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 1);
                state.bump_ic_hit(builder);
                builder.def_var(state.tmp_i64, val);
                builder.ins().jump(done_block, &[]);
            }
        }
        if let (Some(rp_b), Some(ps)) = (reload_proto_b, reload_ps) {
            builder.switch_to_block(rp_b);
            let (_r_off, r_hdr, r_shape) = emit_arena_object_hdr(
                builder,
                state,
                obj_v,
                slow_block,
                crate::gc::header::CellFlags::DICT_MODE.bits()
                    | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
            );
            let r_shape_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, r_shape, i64::from(entry.receiver_shape.0));
            let r_proto = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), r_hdr, 8);
            let has_proto = builder.ins().icmp_imm_s(IntCC::NotEqual, r_proto, 0);
            let arena_ok = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
            let rp_ok1 = builder.ins().band(r_shape_ok, has_proto);
            let rp_ok = builder.ins().band(rp_ok1, arena_ok);
            let rp_load = builder.create_block();
            builder.ins().brif(rp_ok, rp_load, &[], slow_block, &[]);
            builder.switch_to_block(rp_load);
            let p_hdr = emit_arena_hdr(builder, state, r_proto);
            let p_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), p_hdr, 7);
            let p_dict = builder.ins().band_imm_s(
                p_flags,
                i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
            );
            let p_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, p_dict, 0);
            let p_shape = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), p_hdr, 0);
            let p_shape_ok = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, p_shape, i64::from(ps.0));
            let p_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                p_hdr,
                (16 + INLINE_PROP_SLOTS * 8) as i32,
            );
            let p_slot_ok = builder.ins().icmp_imm_s(
                IntCC::UnsignedGreaterThan,
                p_len,
                i64::from(entry.holder_slot),
            );
            let p_ok1 = builder.ins().band(p_not_dict, p_shape_ok);
            let p_ok = builder.ins().band(p_ok1, p_slot_ok);
            let rp_hit = builder.create_block();
            builder.ins().brif(p_ok, rp_hit, &[], slow_block, &[]);
            builder.switch_to_block(rp_hit);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                r_proto,
                p_hdr,
                entry.holder_slot,
                slow_block,
            );
            let val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
            #[cfg(feature = "ic-check")]
            emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, val, 1);
            state.bump_ic_hit(builder);
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done_block, &[]);
        }
    }

    builder.switch_to_block(slow_block);
    if !is_length
        && !is_prototype
        && ic.is_some_and(|s| s.state() == crate::ic::IcState::Megamorphic)
        && let Some(Some(crate::atom::PropertyKey::String(atom))) =
            state.proto.const_keys.get(name_idx as usize)
        && atom.0 < u32::MAX
    {
        let mega_miss_blk = builder.create_block();
        builder.set_cold_block(mega_miss_blk);
        let (_cell_off, obj_hdr, obj_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            mega_miss_blk,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let atom_v = builder.ins().iconst(types::I32, i64::from(atom.0 + 1));
        let mega_val =
            emit_mega_prop_get(builder, state, obj_hdr, obj_shape, atom_v, mega_miss_blk);
        #[cfg(feature = "ic-check")]
        emit_ic_check_prop_hit(builder, state, obj_v, name_idx, ic_idx, mega_val, 0);
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, mega_val);
        builder.ins().jump(done_block, &[]);
        builder.switch_to_block(mega_miss_blk);
    }
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let inst = builder.ins().call_indirect(
        state.sigs.get_prop,
        fn_ptr,
        &[state.ctx_ptr, obj_v, name_v, ic_v],
    );
    let slow_val = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    // Reset after check_helper_error_flushed so slow-helper errors preserve inlined_site_id.
    let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX as i32));
    builder.ins().store(
        MemFlagsData::trusted(),
        no_site,
        state.ctx_ptr,
        offset_of!(JitContext, deopt_site_id) as i32,
    );
    state.reload_fast_meta(builder);
    builder.def_var(state.tmp_i64, slow_val);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    let merged_val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, merged_val, pc + 1)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_get_super_prop_ic(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    home: u16,
    key_idx: u16,
    receiver: u16,
    ic_idx: u16,
) -> Option<bool> {
    let home_v = state.read_reg(builder, home, pc)?;
    let recv_v = state.read_reg(builder, receiver, pc)?;
    let live_ic_addr = ProtoView {
        proto: state.proto,
        live_proto_ics_base: state.live_proto_ics_base,
        live_proto_ics_len: state.live_proto_ics_len,
    }
    .live_proto_ic_addr(ic_idx);

    let Some(live_addr) = live_ic_addr else {
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_super_prop));
        let key_v = builder.ins().iconst(types::I32, i64::from(key_idx));
        let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
        let inst = builder.ins().call_indirect(
            state.sigs.get_super_prop,
            fn_ptr,
            &[state.ctx_ptr, home_v, key_v, recv_v, ic_v],
        );
        let val = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        state.write_reg(builder, dst, val, pc + 1)?;
        return Some(false);
    };

    let lp = builder.ins().iconst(state.ptr_ty, live_addr as i64);
    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let done_block = builder.create_block();

    // 1. Check validity cell version against live IC slot.
    let cell_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, cell_ptr) as i32,
    );
    let cur_ver = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
    let want_ver = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, expected_version) as i32,
    );
    let ver_ok = builder.ins().icmp(IntCC::Equal, cur_ver, want_ver);
    let recv_check = builder.create_block();
    builder.ins().brif(ver_ok, recv_check, &[], slow_block, &[]);

    // 2. Guard home is a non-dict Object matching cached shape and direct proto.
    builder.switch_to_block(recv_check);
    let (_home_off, home_hdr, home_shape) = emit_arena_object_hdr(
        builder,
        state,
        home_v,
        slow_block,
        crate::gc::header::CellFlags::DICT_MODE.bits(),
    );
    let want_shape = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, receiver_shape) as i32,
    );
    let shape_ok = builder.ins().icmp(IntCC::Equal, home_shape, want_shape);
    let home_proto = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), home_hdr, 8);
    let live_want = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, expected_proto_idx) as i32,
    );
    let is_none = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, live_want, i64::from(FAST_META_NO_PROTO));
    let zero = builder.ins().iconst(types::I32, 0);
    let want_proto = builder.ins().select(is_none, zero, live_want);
    let proto_ok = builder.ins().icmp(IntCC::Equal, home_proto, want_proto);
    let home_ok = builder.ins().band(shape_ok, proto_ok);
    let getter_check = builder.create_block();
    builder
        .ins()
        .brif(home_ok, getter_check, &[], slow_block, &[]);

    // 3. Only plain data slots hit inline; accessors fall back to reflect_get_value.
    builder.switch_to_block(getter_check);
    let live_gpid = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, getter_proto_id) as i32,
    );
    let not_getter = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, live_gpid, i64::from(u32::MAX as i32));
    let holder_idx_check = builder.create_block();
    builder
        .ins()
        .brif(not_getter, holder_idx_check, &[], slow_block, &[]);

    // 4. Load holder object and slot value (inline or overflow).
    builder.switch_to_block(holder_idx_check);
    let holder_off_i32 = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, holder_idx) as i32,
    );
    let arena_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
    let holder_ok_off = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_off_i32, 0);
    let holder_addr_ok = builder.ins().band(arena_ok, holder_ok_off);
    let holder_load = builder.create_block();
    builder
        .ins()
        .brif(holder_addr_ok, holder_load, &[], slow_block, &[]);

    builder.switch_to_block(holder_load);
    let holder_hdr = emit_arena_hdr(builder, state, holder_off_i32);
    let holder_flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
    let dict_bit = builder.ins().band_imm_s(
        holder_flags,
        i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
    );
    let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bit, 0);
    let holder_len = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        holder_hdr,
        (16 + INLINE_PROP_SLOTS * 8) as i32,
    );
    let slot_val = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        lp,
        offset_of!(crate::ic::LiveProtoIc, holder_slot) as i32,
    );
    let slot_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, slot_val, holder_len);
    let holder_ok = builder.ins().band(not_dict, slot_ok);
    let holder_hit = builder.create_block();
    builder
        .ins()
        .brif(holder_ok, holder_hit, &[], slow_block, &[]);

    builder.switch_to_block(holder_hit);
    let const_slot_opt = state
        .proto
        .ic_slot(ic_idx as usize)
        .and_then(|ic| ic.proto_entry())
        .filter(|e| {
            e.getter.is_none()
                && e.receiver_kind == crate::value::HeapKind::Object
                && e.holder_slot
                    .checked_mul(8)
                    .and_then(|v| i32::try_from(v).ok())
                    .is_some()
        })
        .map(|e| e.holder_slot);
    let hit_val = if let Some(expected_slot) = const_slot_opt {
        let same_slot = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, slot_val, i64::from(expected_slot));
        let fast_slot_blk = builder.create_block();
        builder
            .ins()
            .brif(same_slot, fast_slot_blk, &[], slow_block, &[]);
        builder.switch_to_block(fast_slot_blk);
        let slot = emit_arena_slot_addr(
            builder,
            state,
            holder_off_i32,
            holder_hdr,
            expected_slot,
            slow_block,
        );
        builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off)
    } else {
        let is_inline =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, slot_val, INLINE_PROP_SLOTS as i64);
        let inline_blk = builder.create_block();
        let overflow_blk = builder.create_block();
        let loaded_blk = builder.create_block();
        builder.append_block_param(loaded_blk, types::I64);
        builder
            .ins()
            .brif(is_inline, inline_blk, &[], overflow_blk, &[]);

        builder.switch_to_block(inline_blk);
        let slot_off_i32 = builder.ins().ishl_imm_s(slot_val, 3);
        let slot_off = if state.ptr_ty == types::I32 {
            slot_off_i32
        } else {
            builder.ins().uextend(state.ptr_ty, slot_off_i32)
        };
        let inl_ptr = builder.ins().iadd(holder_hdr, slot_off);
        let inl_val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), inl_ptr, 16);
        builder.ins().jump(
            loaded_blk,
            &[cranelift_codegen::ir::BlockArg::Value(inl_val)],
        );

        builder.switch_to_block(overflow_blk);
        let ov = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), holder_hdr, 12);
        let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
        let overflow_hdr_blk = builder.create_block();
        builder
            .ins()
            .brif(ov_ok, overflow_hdr_blk, &[], slow_block, &[]);

        builder.switch_to_block(overflow_hdr_blk);
        let ov_hdr = emit_arena_hdr(builder, state, ov);
        let ov_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
        let ov_idx = builder
            .ins()
            .iadd_imm_s(slot_val, -(INLINE_PROP_SLOTS as i64));
        let ov_idx_ok = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
        let overflow_load_blk = builder.create_block();
        builder
            .ins()
            .brif(ov_idx_ok, overflow_load_blk, &[], slow_block, &[]);

        builder.switch_to_block(overflow_load_blk);
        let ov_off_i32 = builder.ins().ishl_imm_s(ov_idx, 3);
        let ov_off = if state.ptr_ty == types::I32 {
            ov_off_i32
        } else {
            builder.ins().uextend(state.ptr_ty, ov_off_i32)
        };
        let ov_ptr = builder.ins().iadd(ov_hdr, ov_off);
        let ov_val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), ov_ptr, 24);
        builder.ins().jump(
            loaded_blk,
            &[cranelift_codegen::ir::BlockArg::Value(ov_val)],
        );

        builder.switch_to_block(loaded_blk);
        builder.block_params(loaded_blk)[0]
    };
    state.bump_ic_hit(builder);
    builder.def_var(state.tmp_i64, hit_val);
    builder.ins().jump(done_block, &[]);

    // Slow path: call VM helper to evaluate Reflect.get semantics and populate IC.
    builder.switch_to_block(slow_block);
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_super_prop));
    let key_v = builder.ins().iconst(types::I32, i64::from(key_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let inst = builder.ins().call_indirect(
        state.sigs.get_super_prop,
        fn_ptr,
        &[state.ctx_ptr, home_v, key_v, recv_v, ic_v],
    );
    let slow_val = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.def_var(state.tmp_i64, slow_val);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    let merged_val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, merged_val, pc + 1)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_set_prop(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    name_idx: u16,
    val: u16,
    ic_idx: u16,
    define_own: bool,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let val_v = state.read_reg(builder, val, pc)?;
    let ic = state.proto.ic_slot(ic_idx as usize);
    let raw_ic_entries = ic.map(|ic| ic.entries()).unwrap_or(&[]);
    let ic_entries = if state.is_large_fn && !state.optimize {
        &raw_ic_entries[..raw_ic_entries.len().min(1)]
    } else {
        &raw_ic_entries[..raw_ic_entries.len().min(MAX_INLINE_POLY_ARMS)]
    };
    let ic_own_truncated = raw_ic_entries.len() > ic_entries.len();
    let helper_off = if define_own {
        offset_of!(JitHelpers, define_own_prop)
    } else {
        offset_of!(JitHelpers, set_prop)
    };
    let mut poly_transition_entries: Vec<crate::ic::TransitionIcEntry> = Vec::new();
    if let Some(ic) = ic.and_then(|s| s.as_full()) {
        for slot in &ic.transition_entries()[..ic.transition_count()] {
            if let Some(e) = slot.as_ref()
                && e.is_cell_valid()
            {
                poly_transition_entries.push(e.clone());
                if poly_transition_entries.len() >= MAX_INLINE_POLY_ARMS {
                    break;
                }
            }
        }
    }
    let has_transitions = !poly_transition_entries.is_empty();
    let mut poly_setter_entries: Vec<crate::ic::ProtoSetterIcEntry> = Vec::new();
    if !define_own && let Some(ic) = ic.and_then(|s| s.as_full()) {
        for slot in &ic.setter_entries()[..ic.setter_count()] {
            if let Some(e) = slot.as_ref()
                && e.setter_proto_id.is_some()
                && e.is_cell_valid()
            {
                poly_setter_entries.push(e.clone());
                if poly_setter_entries.len() >= MAX_INLINE_POLY_ARMS {
                    break;
                }
            }
        }
    }
    let has_setters = !poly_setter_entries.is_empty();

    // Reuse an existing shape fact when `DICT_MODE | IS_PROTOTYPE | FROZEN` were all verified 0.
    if !ic_entries.is_empty()
        && let Some(fact) = state.get_shape_fact(obj_v)
        && fact.not_proto_frozen
        && let Some(entry) = ic_entries.iter().find(|e| e.shape == fact.shape)
    {
        if (entry.slot as usize) < INLINE_PROP_SLOTS {
            builder.ins().store(
                MemFlagsData::trusted(),
                val_v,
                fact.hdr_ptr,
                (16 + entry.slot * 8) as i32,
            );
            emit_arena_write_barrier(builder, state, fact.cell_idx, fact.hdr_ptr, val_v);
            state.bump_ic_hit(builder);
            return Some(false);
        } else if state.caller_proto_id != u32::MAX {
            let miss_block = builder.create_block();
            builder.set_cold_block(miss_block);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                fact.cell_idx,
                fact.hdr_ptr,
                entry.slot,
                miss_block,
            );
            builder
                .ins()
                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
            let hit_cont = builder.create_block();
            builder.ins().jump(hit_cont, &[]);
            builder.switch_to_block(miss_block);
            state.jump_deopt(builder, pc);
            builder.switch_to_block(hit_cont);
            state.bump_ic_hit(builder);
            return Some(false);
        }
    }

    // For a monomorphic own-data store followed by another access to the same register in
    // the same basic block, deopt on miss so the shape fact stays live without a 2-pred join.
    if ic_entries.len() == 1
        && poly_transition_entries.is_empty()
        && poly_setter_entries.is_empty()
        && state.caller_proto_id != u32::MAX
        && has_later_prop_access_in_block(state.proto, (pc + 1) as usize, obj, &state.block_starts)
        && let Some(entry) = ic_entries.first()
    {
        let miss_block = builder.create_block();
        builder.set_cold_block(miss_block);
        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            miss_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::gc::header::CellFlags::IS_PROTOTYPE.bits()
                | crate::gc::header::CellFlags::FROZEN.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let actual_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );
        let want_shape = builder.ins().iconst(types::I32, i64::from(entry.shape.0));
        let slot_const = builder.ins().iconst(types::I32, i64::from(entry.slot));
        let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
        let slot_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, slot_const, actual_len);
        let hit = builder.ins().band(shape_ok, slot_ok);
        let hit_block = builder.create_block();
        builder.ins().brif(hit, hit_block, &[], miss_block, &[]);

        builder.switch_to_block(hit_block);
        let slot = emit_arena_slot_addr(builder, state, cell_off, hdr_ptr, entry.slot, miss_block);
        builder
            .ins()
            .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
        emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
        let hit_cont = builder.create_block();
        builder.ins().jump(hit_cont, &[]);

        builder.switch_to_block(miss_block);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(hit_cont);
        state.record_shape_fact(
            obj_v,
            KnownObjFact {
                shape: entry.shape,
                cell_idx: cell_off,
                hdr_ptr,
                not_proto_frozen: true,
            },
        );
        state.bump_ic_hit(builder);
        return Some(false);
    }

    // For a monomorphic inline transition store (e.g. object literal `DefineOwnPropIc`
    // chains) followed by another access to the same register in the same basic block,
    // deopt on miss to avoid emitting a per-property `slow_block` with full register flush
    // and to keep the updated shape fact live without a 2-pred join.
    if ic_entries.is_empty()
        && poly_transition_entries.len() == 1
        && poly_setter_entries.is_empty()
        && state.caller_proto_id != u32::MAX
        && has_later_prop_access_in_block(state.proto, (pc + 1) as usize, obj, &state.block_starts)
        && let Some(tr) = poly_transition_entries.first()
        && (tr.slot as usize) < INLINE_PROP_SLOTS
    {
        let miss_block = builder.create_block();
        builder.set_cold_block(miss_block);
        let (cell_off, hdr_ptr, actual_shape) = if let Some(fact) = state.get_shape_fact(obj_v)
            && fact.not_proto_frozen
            && fact.shape == tr.old_shape
        {
            (
                fact.cell_idx,
                fact.hdr_ptr,
                builder.ins().iconst(types::I32, i64::from(fact.shape.0)),
            )
        } else {
            emit_arena_object_hdr(
                builder,
                state,
                obj_v,
                miss_block,
                crate::gc::header::CellFlags::DICT_MODE.bits()
                    | crate::gc::header::CellFlags::IS_PROTOTYPE.bits()
                    | crate::gc::header::CellFlags::FROZEN.bits()
                    | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
            )
        };
        let mut guard_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_shape, i64::from(tr.old_shape.0));
        if let Some(guard) = tr.cell.as_ref() {
            let cell_ptr = builder
                .ins()
                .iconst(state.ptr_ty, guard.version_ptr() as i64);
            let cur_ver = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
            let cell_eq = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
            guard_ok = builder.ins().band(guard_ok, cell_eq);
            state.record_validity_cell(guard);
        }
        let flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 7);
        let ext_bit = builder.ins().band_imm_s(
            flags,
            i64::from(crate::gc::header::CellFlags::EXTENSIBLE.bits()),
        );
        let is_ext = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
        let actual_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );
        let len_ok = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, actual_len, i64::from(tr.slot));
        let want_proto_idx = tr.proto.map_or(0, |h| h.index());
        let actual_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 8);
        let proto_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_proto, i64::from(want_proto_idx));
        guard_ok = builder.ins().band(guard_ok, is_ext);
        guard_ok = builder.ins().band(guard_ok, len_ok);
        guard_ok = builder.ins().band(guard_ok, proto_ok);

        let hit_block = builder.create_block();
        builder
            .ins()
            .brif(guard_ok, hit_block, &[], miss_block, &[]);

        builder.switch_to_block(hit_block);
        builder.ins().store(
            MemFlagsData::trusted(),
            val_v,
            hdr_ptr,
            (16 + tr.slot * 8) as i32,
        );
        let new_len_v = builder.ins().iconst(types::I32, i64::from(tr.slot + 1));
        builder.ins().store(
            MemFlagsData::trusted(),
            new_len_v,
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );
        let new_shape_v = builder.ins().iconst(types::I32, i64::from(tr.new_shape.0));
        builder
            .ins()
            .store(MemFlagsData::trusted(), new_shape_v, hdr_ptr, 0);
        emit_arena_write_barrier(builder, state, cell_off, hdr_ptr, val_v);
        let hit_cont = builder.create_block();
        builder.ins().jump(hit_cont, &[]);

        builder.switch_to_block(miss_block);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(hit_cont);
        state.invalidate_shape(tr.old_shape);
        state.record_shape_fact(
            obj_v,
            KnownObjFact {
                shape: tr.new_shape,
                cell_idx: cell_off,
                hdr_ptr,
                not_proto_frozen: true,
            },
        );
        state.bump_ic_hit(builder);
        return Some(false);
    }

    if ic_entries.is_empty() && poly_transition_entries.is_empty() && poly_setter_entries.is_empty()
    {
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, helper_off);
        let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
        let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
        let _ = builder.ins().call_indirect(
            state.sigs.set_prop,
            fn_ptr,
            &[state.ctx_ptr, obj_v, name_v, val_v, ic_v],
        );
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        return Some(false);
    }

    let slow_block = builder.create_block();
    builder.set_cold_block(slow_block);
    let done_block = builder.create_block();
    let has_own = !ic_entries.is_empty() || !poly_transition_entries.is_empty();
    let setter_block = if has_own && !poly_setter_entries.is_empty() {
        Some(builder.create_block())
    } else {
        None
    };
    let own_miss_block = setter_block.unwrap_or(slow_block);

    if has_own {
        let (cell_off, hdr_ptr, actual_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            own_miss_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::gc::header::CellFlags::IS_PROTOTYPE.bits()
                | crate::gc::header::CellFlags::FROZEN.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let actual_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr_ptr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );

        for entry in ic_entries {
            let Some(_byte_off) = entry
                .slot
                .checked_mul(8)
                .and_then(|v| i32::try_from(v).ok())
            else {
                continue;
            };
            let want_shape = builder.ins().iconst(types::I32, i64::from(entry.shape.0));
            let slot_const = builder.ins().iconst(types::I32, i64::from(entry.slot));
            let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
            let slot_ok = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, slot_const, actual_len);
            let hit = builder.ins().band(shape_ok, slot_ok);

            let hit_block = builder.create_block();
            let next_check = builder.create_block();
            builder.ins().brif(hit, hit_block, &[], next_check, &[]);

            builder.switch_to_block(hit_block);
            let slot = emit_arena_slot_addr(
                builder,
                state,
                cell_off,
                hdr_ptr,
                entry.slot,
                own_miss_block,
            );
            builder
                .ins()
                .store(MemFlagsData::trusted(), val_v, slot.hdr, slot.off);
            emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, val_v);
            state.bump_ic_hit(builder);
            builder.ins().jump(done_block, &[]);

            builder.switch_to_block(next_check);
        }

        if ic_own_truncated
            && !define_own
            && let Some(Some(crate::atom::PropertyKey::String(atom))) =
                state.proto.const_keys.get(name_idx as usize)
            && atom.0 < u32::MAX
        {
            let mega_miss_blk = builder.create_block();
            let atom_v = builder.ins().iconst(types::I32, i64::from(atom.0 + 1));
            emit_mega_prop_set(
                builder,
                state,
                obj_v,
                cell_off,
                hdr_ptr,
                actual_shape,
                atom_v,
                val_v,
                mega_miss_blk,
                done_block,
            );
            builder.switch_to_block(mega_miss_blk);
        }

        if has_transitions {
            let mut cell_ok = builder.ins().iconst(types::I8, 1);
            let mut checked_cells: Vec<crate::vm::ValidityCellGuard> = Vec::new();
            for tr in &poly_transition_entries {
                if let Some(guard) = tr.cell.as_ref()
                    && !checked_cells.iter().any(|g| {
                        std::sync::Arc::ptr_eq(&g.cell, &guard.cell) && g.version == guard.version
                    })
                {
                    let cell_ptr = builder
                        .ins()
                        .iconst(state.ptr_ty, guard.version_ptr() as i64);
                    let cur_ver =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                    let eq = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
                    cell_ok = builder.ins().band(cell_ok, eq);
                    state.record_validity_cell(guard);
                    checked_cells.push(guard.clone());
                }
            }
            let want_epoch = builder.ins().iconst(types::I64, 0);
            let tr_dispatch_block = builder.create_block();
            builder
                .ins()
                .brif(cell_ok, tr_dispatch_block, &[], own_miss_block, &[]);

            builder.switch_to_block(tr_dispatch_block);
            let actual_proto = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 8);
            let flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 7);
            let ext_bit = builder.ins().band_imm_s(
                flags,
                i64::from(crate::gc::header::CellFlags::EXTENSIBLE.bits()),
            );
            let is_ext = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
            let tr_ext_block = builder.create_block();
            builder
                .ins()
                .brif(is_ext, tr_ext_block, &[], own_miss_block, &[]);
            builder.switch_to_block(tr_ext_block);

            for tr in &poly_transition_entries {
                let want_proto_idx = tr.proto.map_or(0, |h| h.index());
                let old_shape_v = builder.ins().iconst(types::I32, i64::from(tr.old_shape.0));
                let slot_v = builder.ins().iconst(types::I32, i64::from(tr.slot));
                let proto_v = builder.ins().iconst(types::I32, i64::from(want_proto_idx));
                let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, old_shape_v);
                let len_ok = builder.ins().icmp(IntCC::Equal, actual_len, slot_v);
                let proto_ok = builder.ins().icmp(IntCC::Equal, actual_proto, proto_v);
                let tr_ok = builder.ins().band(shape_ok, len_ok);
                let tr_ok = builder.ins().band(tr_ok, proto_ok);

                let tr_hit_block = builder.create_block();
                let next_tr_block = builder.create_block();
                if (tr.slot as usize) < INLINE_PROP_SLOTS {
                    builder
                        .ins()
                        .brif(tr_ok, tr_hit_block, &[], next_tr_block, &[]);

                    builder.switch_to_block(tr_hit_block);
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        val_v,
                        hdr_ptr,
                        (16 + tr.slot * 8) as i32,
                    );
                    let new_len_v = builder.ins().iconst(types::I32, i64::from(tr.slot + 1));
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        new_len_v,
                        hdr_ptr,
                        (16 + INLINE_PROP_SLOTS * 8) as i32,
                    );
                    let new_shape_v = builder.ins().iconst(types::I32, i64::from(tr.new_shape.0));
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), new_shape_v, hdr_ptr, 0);
                    emit_arena_write_barrier(builder, state, cell_off, hdr_ptr, val_v);
                    state.invalidate_shape(tr.old_shape);
                    state.bump_ic_hit(builder);
                    builder.ins().jump(done_block, &[]);
                } else {
                    let tr_call_block = builder.create_block();
                    builder
                        .ins()
                        .brif(tr_ok, tr_call_block, &[], next_tr_block, &[]);

                    builder.switch_to_block(tr_call_block);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, set_prop_transition));
                    let new_shape_v = builder.ins().iconst(types::I32, i64::from(tr.new_shape.0));
                    let call = builder.ins().call_indirect(
                        state.sigs.set_prop_transition,
                        fn_ptr,
                        &[
                            state.ctx_ptr,
                            obj_v,
                            val_v,
                            old_shape_v,
                            new_shape_v,
                            slot_v,
                            proto_v,
                            want_epoch,
                        ],
                    );
                    let ok = builder.inst_results(call)[0];
                    let zero = builder.ins().iconst(types::I8, 0);
                    let succeeded = builder.ins().icmp(IntCC::NotEqual, ok, zero);
                    builder
                        .ins()
                        .brif(succeeded, tr_hit_block, &[], next_tr_block, &[]);

                    builder.switch_to_block(tr_hit_block);
                    state.bump_ic_hit(builder);
                    builder.ins().jump(done_block, &[]);
                }

                builder.switch_to_block(next_tr_block);
            }
            builder.ins().jump(own_miss_block, &[]);
        } else {
            builder.ins().jump(own_miss_block, &[]);
        }
    }

    if has_setters {
        if let Some(sb) = setter_block {
            builder.switch_to_block(sb);
        }
        let mut cell_ok = builder.ins().iconst(types::I8, 1);
        let mut checked_cells: Vec<crate::vm::ValidityCellGuard> = Vec::new();
        for e in &poly_setter_entries {
            if let Some(guard) = e.cell.as_ref()
                && !checked_cells.iter().any(|g| {
                    std::sync::Arc::ptr_eq(&g.cell, &guard.cell) && g.version == guard.version
                })
            {
                let cell_ptr = builder
                    .ins()
                    .iconst(state.ptr_ty, guard.version_ptr() as i64);
                let cur_ver = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                let eq = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
                cell_ok = builder.ins().band(cell_ok, eq);
                state.record_validity_cell(guard);
                checked_cells.push(guard.clone());
            }
        }
        let recv_check = builder.create_block();
        builder
            .ins()
            .brif(cell_ok, recv_check, &[], slow_block, &[]);

        builder.switch_to_block(recv_check);
        let (recv_off, recv_hdr, recv_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            slow_block,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let recv_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), recv_hdr, 8);

        for entry in &poly_setter_entries {
            let want_shape = builder
                .ins()
                .iconst(types::I32, i64::from(entry.receiver_shape.0));
            let want_proto_idx = entry.expected_proto.map_or(0, |h| h.index());
            let want_proto = builder.ins().iconst(types::I32, i64::from(want_proto_idx));
            let shape_ok = builder.ins().icmp(IntCC::Equal, recv_shape, want_shape);
            let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
            let match_ok = builder.ins().band(shape_ok, proto_ok);

            let hit_blk = builder.create_block();
            let next_blk = builder.create_block();
            builder.ins().brif(match_ok, hit_blk, &[], next_blk, &[]);

            builder.switch_to_block(hit_blk);
            if !(state.is_large_fn && !state.optimize)
                && let Some(s_pid) = entry.setter_proto_id
                && let Some(setter_view) = (state.lookup_callee)(s_pid)
                && is_pure_inline_callee_with_lookup(setter_view.proto, state.lookup_callee)
            {
                let callee_v = builder
                    .ins()
                    .iconst(types::I64, entry.setter.to_bits() as i64);
                let s_ctx_off = emit_inline_callee_ctx_off(builder, state, callee_v, slow_block);
                state.bump_ic_hit(builder);
                emit_inlined_pure_callee(
                    builder,
                    state,
                    setter_view,
                    s_pid,
                    pc,
                    obj_v,
                    Some(KnownObjFact {
                        shape: entry.receiver_shape,
                        cell_idx: recv_off,
                        hdr_ptr: recv_hdr,
                        not_proto_frozen: false,
                    }),
                    Some(s_ctx_off),
                    &[val_v],
                    slow_block,
                    done_block,
                );
            } else {
                let callee_v = builder
                    .ins()
                    .iconst(types::I64, entry.setter.to_bits() as i64);
                emit_direct_call_sequence(
                    builder,
                    state,
                    pc,
                    callee_v,
                    obj_v,
                    &[val_v],
                    entry.setter_proto_id,
                    true,
                    slow_block,
                    done_block,
                )?;
            }

            builder.switch_to_block(next_blk);
        }
        builder.ins().jump(slow_block, &[]);
    }

    builder.switch_to_block(slow_block);
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, helper_off);
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let _ = builder.ins().call_indirect(
        state.sigs.set_prop,
        fn_ptr,
        &[state.ctx_ptr, obj_v, name_v, val_v, ic_v],
    );
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    Some(false)
}

fn scan_block_max_const_ta_idx(
    proto: &FunctionProto,
    start_pc: usize,
    obj_reg: u16,
    block_starts: &[bool],
    initial_const_smis: &[Cell<Option<i32>>; 64],
) -> Option<u32> {
    let mut const_smis = [None; 64];
    for (i, slot) in initial_const_smis.iter().enumerate() {
        const_smis[i] = slot.get();
    }
    let mut count = 0u32;
    let mut max_k = 0u32;
    let mut pc = start_pc;
    while pc < proto.code.len() {
        if pc != start_pc && block_starts.get(pc).copied().unwrap_or(true) {
            break;
        }
        let op = proto.code[pc];
        match op {
            OpCode::LoadSmi { dst, val } => {
                if dst == obj_reg {
                    break;
                }
                if (dst as usize) < 64 {
                    const_smis[dst as usize] = Some(val);
                }
            }
            OpCode::GetIndex { dst, obj, key } => {
                if obj == obj_reg
                    && (key as usize) < 64
                    && let Some(k) = const_smis[key as usize]
                    && (0..=64).contains(&k)
                {
                    let ku = k as u32;
                    if count == 0 || ku > max_k {
                        max_k = ku;
                    }
                    count += 1;
                }
                if dst == obj_reg {
                    break;
                }
                if (dst as usize) < 64 {
                    const_smis[dst as usize] = None;
                }
            }
            OpCode::SetIndex { obj, key, .. } => {
                if obj == obj_reg
                    && (key as usize) < 64
                    && let Some(k) = const_smis[key as usize]
                    && (0..=64).contains(&k)
                {
                    let ku = k as u32;
                    if count == 0 || ku > max_k {
                        max_k = ku;
                    }
                    count += 1;
                }
            }
            OpCode::Jump { .. }
            | OpCode::JumpIfFalse { .. }
            | OpCode::JumpIfTrue { .. }
            | OpCode::JumpIfNullish { .. }
            | OpCode::JumpIfUndef { .. }
            | OpCode::LoopBack { .. }
            | OpCode::Return { .. }
            | OpCode::Throw { .. }
            | OpCode::ThrowTypeError { .. }
            | OpCode::Call { .. }
            | OpCode::DirectCall { .. }
            | OpCode::CallMethod { .. }
            | OpCode::New { .. }
            | OpCode::SuperCall { .. }
            | OpCode::GetSuperBase { .. }
            | OpCode::GetSuperProp { .. }
            | OpCode::GetSuperPropIc { .. }
            | OpCode::SetSuperProp { .. }
            | OpCode::Await { .. }
            | OpCode::Yield { .. }
            | OpCode::DynamicImport { .. } => break,
            _ => {
                let mut uses = RegSet::new(64);
                let mut defs = RegSet::new(obj_reg as usize + 1);
                op_use_def(op, &EMPTY_REG_SET, &mut uses, &mut defs);
                if defs.contains(obj_reg as usize) {
                    break;
                }
                let is_pure_local = matches!(
                    op,
                    OpCode::Nop
                        | OpCode::LoadConst { .. }
                        | OpCode::LoadBool { .. }
                        | OpCode::LoadUndef { .. }
                        | OpCode::LoadNull { .. }
                        | OpCode::LoadThis { .. }
                        | OpCode::Move { .. }
                        | OpCode::Add { .. }
                        | OpCode::AddInt { .. }
                        | OpCode::Sub { .. }
                        | OpCode::Mul { .. }
                        | OpCode::Div { .. }
                        | OpCode::Mod { .. }
                        | OpCode::Neg { .. }
                        | OpCode::Pos { .. }
                        | OpCode::Not { .. }
                        | OpCode::BitNot { .. }
                        | OpCode::BitAnd { .. }
                        | OpCode::BitOr { .. }
                        | OpCode::BitXor { .. }
                        | OpCode::Shl { .. }
                        | OpCode::Shr { .. }
                        | OpCode::UShr { .. }
                        | OpCode::IncLocal { .. }
                        | OpCode::DecLocal { .. }
                        | OpCode::ToNumeric { .. }
                        | OpCode::Lt { .. }
                        | OpCode::LessInt { .. }
                        | OpCode::LtEq { .. }
                        | OpCode::Gt { .. }
                        | OpCode::GtEq { .. }
                        | OpCode::StrictEq { .. }
                        | OpCode::EqEq { .. }
                        | OpCode::StrictNe { .. }
                        | OpCode::BangEq { .. }
                );
                if !is_pure_local {
                    break;
                }
                for r in defs.iter_ones() {
                    if r < const_smis.len() {
                        const_smis[r] = None;
                    }
                }
            }
        }
        pc += 1;
    }
    if count >= 2 { Some(max_k) } else { None }
}

fn match_typeof_eq_const_str(
    op0: OpCode,
    op1: OpCode,
    op2: OpCode,
) -> Option<(u16, u16, u16, bool, u16, u16)> {
    let (src, t_reg, lit_idx, c_reg) = match (op0, op1) {
        (OpCode::Typeof { dst: t, src }, OpCode::LoadConst { dst: c, idx }) => (src, t, idx, c),
        (OpCode::LoadConst { dst: c, idx }, OpCode::Typeof { dst: t, src }) => (src, t, idx, c),
        _ => return None,
    };
    if t_reg == c_reg {
        return None;
    }
    let (cmp_dst, a, b, negate) = match op2 {
        OpCode::StrictEq { dst, a, b } | OpCode::EqEq { dst, a, b } => (dst, a, b, false),
        OpCode::StrictNe { dst, a, b } | OpCode::BangEq { dst, a, b } => (dst, a, b, true),
        _ => return None,
    };
    if (a == t_reg && b == c_reg) || (a == c_reg && b == t_reg) {
        Some((src, lit_idx, cmp_dst, negate, t_reg, c_reg))
    } else {
        None
    }
}

fn emit_typeof_eq_literal(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
    lit: &str,
    negate: bool,
) -> Option<bool> {
    let emit_result_bool = |b: &mut FunctionBuilder<'_>, flag: Value| {
        if negate {
            b.ins().bxor_imm_u(flag, 1)
        } else {
            flag
        }
    };
    let next_pc = pc + 3;
    let val = state.read_reg(builder, src, pc)?;
    let prefix = builder.ins().ushr_imm_s(val, 32);

    let result_i8 = match lit {
        "boolean" => {
            let is_b = state.is_bool(builder, val);
            emit_result_bool(builder, is_b)
        }
        "number" => {
            let is_n = state.is_number(builder, val);
            emit_result_bool(builder, is_n)
        }
        "string" => {
            let m = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
            emit_result_bool(builder, m)
        }
        "symbol" => {
            let sym_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::Symbol as u8);
            let m = builder.ins().icmp_imm_s(IntCC::Equal, prefix, sym_prefix);
            emit_result_bool(builder, m)
        }
        "bigint" => {
            let m = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, BIGINT_HANDLE_PREFIX);
            emit_result_bool(builder, m)
        }
        "undefined" => {
            let native_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::NativeFn as u8);
            let is_u = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
            let is_native = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, native_prefix);
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let fast_blk = builder.create_block();
            let done_blk = builder.create_block();
            let out = builder.append_block_param(done_blk, types::I8);
            builder.ins().brif(is_native, slow_blk, &[], fast_blk, &[]);

            builder.switch_to_block(fast_blk);
            let fast_res = emit_result_bool(builder, is_u);
            builder.ins().jump(done_blk, &[fast_res.into()]);

            builder.switch_to_block(slow_blk);
            state.emit_flush_regs(builder, state.live_mask(pc));
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, typeof_val));
            let inst =
                builder
                    .ins()
                    .call_indirect(state.sigs.typeof_val, fn_ptr, &[state.ctx_ptr, val]);
            let ty = *builder.inst_results(inst).first()?;
            state.check_helper_error(builder, next_pc);
            state.reload_fast_meta(builder);
            let undef_ty = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, typeof_bits) as i32,
            );
            let eq = builder.ins().icmp(IntCC::Equal, ty, undef_ty);
            let slow_res = emit_result_bool(builder, eq);
            builder.ins().jump(done_blk, &[slow_res.into()]);

            builder.switch_to_block(done_blk);
            out
        }
        "function" => {
            let native_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::NativeFn as u8);
            let proxy_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::Proxy as u8);
            let is_native = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, native_prefix);
            let is_proxy = builder.ins().icmp_imm_s(IntCC::Equal, prefix, proxy_prefix);
            let need_slow = builder.ins().bor(is_native, is_proxy);
            let is_fn = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let fast_blk = builder.create_block();
            let done_blk = builder.create_block();
            let out = builder.append_block_param(done_blk, types::I8);
            builder.ins().brif(need_slow, slow_blk, &[], fast_blk, &[]);

            builder.switch_to_block(fast_blk);
            let fast_res = emit_result_bool(builder, is_fn);
            builder.ins().jump(done_blk, &[fast_res.into()]);

            builder.switch_to_block(slow_blk);
            state.emit_flush_regs(builder, state.live_mask(pc));
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, typeof_val));
            let inst =
                builder
                    .ins()
                    .call_indirect(state.sigs.typeof_val, fn_ptr, &[state.ctx_ptr, val]);
            let ty = *builder.inst_results(inst).first()?;
            state.check_helper_error(builder, next_pc);
            state.reload_fast_meta(builder);
            let fn_ty = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                (offset_of!(JitContext, typeof_bits) + 6 * 8) as i32,
            );
            let eq = builder.ins().icmp(IntCC::Equal, ty, fn_ty);
            let slow_res = emit_result_bool(builder, eq);
            builder.ins().jump(done_blk, &[slow_res.into()]);

            builder.switch_to_block(done_blk);
            out
        }
        "object" => {
            let proxy_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::Proxy as u8);
            let native_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::NativeFn as u8);
            let sym_prefix =
                0xfffd_0000_u32 as i64 | i64::from(crate::value::HeapKind::Symbol as u8);
            let is_proxy = builder.ins().icmp_imm_s(IntCC::Equal, prefix, proxy_prefix);
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let fast_blk = builder.create_block();
            let done_blk = builder.create_block();
            let out = builder.append_block_param(done_blk, types::I8);
            builder.ins().brif(is_proxy, slow_blk, &[], fast_blk, &[]);

            builder.switch_to_block(fast_blk);
            let is_null = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_NULL);
            let is_h = state.is_handle(builder, val);
            let not_str = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, prefix, STRING_HANDLE_PREFIX);
            let not_sym = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, prefix, sym_prefix);
            let not_bi = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, prefix, BIGINT_HANDLE_PREFIX);
            let not_fn = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, prefix, FUNCTION_HANDLE_PREFIX);
            let not_nat = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, prefix, native_prefix);
            let is_obj_h = builder.ins().band(is_h, not_str);
            let is_obj_h = builder.ins().band(is_obj_h, not_sym);
            let is_obj_h = builder.ins().band(is_obj_h, not_bi);
            let is_obj_h = builder.ins().band(is_obj_h, not_fn);
            let is_obj_h = builder.ins().band(is_obj_h, not_nat);
            let is_obj = builder.ins().bor(is_null, is_obj_h);
            let fast_res = emit_result_bool(builder, is_obj);
            builder.ins().jump(done_blk, &[fast_res.into()]);

            builder.switch_to_block(slow_blk);
            state.emit_flush_regs(builder, state.live_mask(pc));
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, typeof_val));
            let inst =
                builder
                    .ins()
                    .call_indirect(state.sigs.typeof_val, fn_ptr, &[state.ctx_ptr, val]);
            let ty = *builder.inst_results(inst).first()?;
            state.check_helper_error(builder, next_pc);
            state.reload_fast_meta(builder);
            let obj_ty = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                (offset_of!(JitContext, typeof_bits) + 7 * 8) as i32,
            );
            let eq = builder.ins().icmp(IntCC::Equal, ty, obj_ty);
            let slow_res = emit_result_bool(builder, eq);
            builder.ins().jump(done_blk, &[slow_res.into()]);

            builder.switch_to_block(done_blk);
            out
        }
        _ => builder.ins().iconst(types::I8, i64::from(negate)),
    };

    let boxed = state.box_bool(builder, result_i8);
    state.write_reg(builder, dst, boxed, next_pc)?;
    Some(false)
}

/// Extracts an `i32` index from either a `TAG_INT` value or (unless `known_int` is true)
/// an exact integral `f64` in `[i32::MIN, i32::MAX]`. Returns `(key_i32, is_valid)`.
fn emit_extract_index_key(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    kval: Value,
    known_int: bool,
) -> (Value, Value) {
    let is_int = state.is_int(builder, kval);
    if known_int {
        let ki = builder.ins().ireduce(types::I32, kval);
        return (ki, is_int);
    }
    let int_blk = builder.create_block();
    let not_int_blk = builder.create_block();
    let f64_blk = builder.create_block();
    let bad_blk = builder.create_block();
    let join_blk = builder.create_block();
    let k_param = builder.append_block_param(join_blk, types::I32);
    let ok_param = builder.append_block_param(join_blk, types::I8);
    let one = builder.ins().iconst(types::I8, 1);
    let zero_i8 = builder.ins().iconst(types::I8, 0);
    let zero_i32 = builder.ins().iconst(types::I32, 0);

    builder.ins().brif(is_int, int_blk, &[], not_int_blk, &[]);

    builder.switch_to_block(int_blk);
    let ki = builder.ins().ireduce(types::I32, kval);
    builder.ins().jump(
        join_blk,
        &[
            cranelift_codegen::ir::BlockArg::Value(ki),
            cranelift_codegen::ir::BlockArg::Value(one),
        ],
    );

    builder.switch_to_block(not_int_blk);
    let is_f64 = state.is_f64(builder, kval);
    builder.ins().brif(is_f64, f64_blk, &[], bad_blk, &[]);

    builder.switch_to_block(f64_blk);
    let kf = builder.ins().bitcast(types::F64, MemFlagsData::new(), kval);
    let k_from_f = builder.ins().fcvt_to_sint_sat(types::I32, kf);
    let k_back = builder.ins().fcvt_from_sint(types::F64, k_from_f);
    let exact = builder.ins().fcmp(FloatCC::Equal, kf, k_back);
    builder.ins().jump(
        join_blk,
        &[
            cranelift_codegen::ir::BlockArg::Value(k_from_f),
            cranelift_codegen::ir::BlockArg::Value(exact),
        ],
    );

    builder.switch_to_block(bad_blk);
    builder.ins().jump(
        join_blk,
        &[
            cranelift_codegen::ir::BlockArg::Value(zero_i32),
            cranelift_codegen::ir::BlockArg::Value(zero_i8),
        ],
    );

    builder.switch_to_block(join_blk);
    (k_param, ok_param)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TaElemKind {
    I8,
    U8,
    U8Clamped,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

#[derive(Clone, Copy, Debug)]
struct TaKindDesc {
    fb_bit: u16,
    tag: u32,
    shift: u8,
    kind: TaElemKind,
}

const IDX_FB_ALL_TA: u16 = crate::bytecode::IDX_FB_TA_F32
    | crate::bytecode::IDX_FB_TA_I32
    | crate::bytecode::IDX_FB_TA_F64
    | crate::bytecode::IDX_FB_TA_U8
    | crate::bytecode::IDX_FB_TA_U32
    | crate::bytecode::IDX_FB_TA_I8
    | crate::bytecode::IDX_FB_TA_U8C
    | crate::bytecode::IDX_FB_TA_I16
    | crate::bytecode::IDX_FB_TA_U16;

const TA_KIND_DESCS: [TaKindDesc; 9] = [
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_F32,
        tag: FAST_META_TA_F32,
        shift: 2,
        kind: TaElemKind::F32,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_I32,
        tag: FAST_META_TA_I32,
        shift: 2,
        kind: TaElemKind::I32,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_F64,
        tag: FAST_META_TA_F64,
        shift: 3,
        kind: TaElemKind::F64,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_U8,
        tag: FAST_META_TA_U8,
        shift: 0,
        kind: TaElemKind::U8,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_U32,
        tag: FAST_META_TA_U32,
        shift: 2,
        kind: TaElemKind::U32,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_I8,
        tag: FAST_META_TA_I8,
        shift: 0,
        kind: TaElemKind::I8,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_U8C,
        tag: FAST_META_TA_U8C,
        shift: 0,
        kind: TaElemKind::U8Clamped,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_I16,
        tag: FAST_META_TA_I16,
        shift: 1,
        kind: TaElemKind::I16,
    },
    TaKindDesc {
        fb_bit: crate::bytecode::IDX_FB_TA_U16,
        tag: FAST_META_TA_U16,
        shift: 1,
        kind: TaElemKind::U16,
    },
];

fn ta_desc_by_tag(tag: u32) -> Option<TaKindDesc> {
    TA_KIND_DESCS.iter().copied().find(|d| d.tag == tag)
}

fn emit_ta_elem_ptr(
    builder: &mut FunctionBuilder<'_>,
    data_ptr: Value,
    key_ptr: Value,
    shift: u8,
) -> Value {
    if shift == 0 {
        builder.ins().iadd(data_ptr, key_ptr)
    } else {
        let off = builder.ins().ishl_imm_s(key_ptr, i64::from(shift));
        builder.ins().iadd(data_ptr, off)
    }
}

/// Loads an integer element as `i32` for `I8`/`U8`/`U8Clamped`/`I16`/`U16`/`I32`.
/// Returns `None` for non-smi kinds (`U32`/`F32`/`F64`).
fn emit_ta_load_int_i32(
    builder: &mut FunctionBuilder<'_>,
    kind: TaElemKind,
    elem_ptr: Value,
) -> Option<Value> {
    let mem = MemFlagsData::trusted();
    Some(match kind {
        TaElemKind::I8 => {
            let v = builder.ins().load(types::I8, mem, elem_ptr, 0);
            builder.ins().sextend(types::I32, v)
        }
        TaElemKind::U8 | TaElemKind::U8Clamped => {
            let v = builder.ins().load(types::I8, mem, elem_ptr, 0);
            builder.ins().uextend(types::I32, v)
        }
        TaElemKind::I16 => {
            let v = builder.ins().load(types::I16, mem, elem_ptr, 0);
            builder.ins().sextend(types::I32, v)
        }
        TaElemKind::U16 => {
            let v = builder.ins().load(types::I16, mem, elem_ptr, 0);
            builder.ins().uextend(types::I32, v)
        }
        TaElemKind::I32 => builder.ins().load(types::I32, mem, elem_ptr, 0),
        TaElemKind::U32 | TaElemKind::F32 | TaElemKind::F64 => return None,
    })
}

/// Emits a typed-array element load and jumps to `done_block` (with `state.tmp_i64` set).
/// Caller must already be inside the element-kind hit block.
fn emit_ta_load_to_boxed(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    desc: TaKindDesc,
    data_ptr: Value,
    key_ptr: Value,
) -> Value {
    let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
    let mem = MemFlagsData::trusted();
    match desc.kind {
        TaElemKind::F32 => {
            let v = builder.ins().load(types::F32, mem, elem_ptr, 0);
            let f = builder.ins().fpromote(types::F64, v);
            state.box_f64(builder, f)
        }
        TaElemKind::F64 => {
            let f = builder.ins().load(types::F64, mem, elem_ptr, 0);
            state.box_f64(builder, f)
        }
        TaElemKind::U32 => {
            let val_u32 = builder.ins().load(types::I32, mem, elem_ptr, 0);
            let is_high = builder.ins().icmp_imm_s(IntCC::SignedLessThan, val_u32, 0);
            let u32_f64_blk = builder.create_block();
            let u32_smi_blk = builder.create_block();
            let u32_join = builder.create_block();
            let u32_boxed = builder.append_block_param(u32_join, types::I64);
            builder
                .ins()
                .brif(is_high, u32_f64_blk, &[], u32_smi_blk, &[]);

            builder.switch_to_block(u32_f64_blk);
            let f = builder.ins().fcvt_from_uint(types::F64, val_u32);
            let boxed_f = state.box_f64(builder, f);
            builder
                .ins()
                .jump(u32_join, &[cranelift_codegen::ir::BlockArg::Value(boxed_f)]);

            builder.switch_to_block(u32_smi_blk);
            let boxed_i = state.box_i32(builder, val_u32);
            builder
                .ins()
                .jump(u32_join, &[cranelift_codegen::ir::BlockArg::Value(boxed_i)]);

            builder.switch_to_block(u32_join);
            u32_boxed
        }
        int_kind => {
            let val_i32 = emit_ta_load_int_i32(builder, int_kind, elem_ptr)
                .unwrap_or_else(|| builder.ins().iconst(types::I32, 0));
            state.box_i32(builder, val_i32)
        }
    }
}

/// Truncates `val_i32` to the element width of `kind` and stores at `elem_ptr`.
fn emit_ta_store_trunc_i32(
    builder: &mut FunctionBuilder<'_>,
    kind: TaElemKind,
    elem_ptr: Value,
    val_i32: Value,
) {
    let mem = MemFlagsData::trusted();
    match kind {
        TaElemKind::I8 | TaElemKind::U8 => {
            let v = builder.ins().ireduce(types::I8, val_i32);
            builder.ins().store(mem, v, elem_ptr, 0);
        }
        TaElemKind::I16 | TaElemKind::U16 => {
            let v = builder.ins().ireduce(types::I16, val_i32);
            builder.ins().store(mem, v, elem_ptr, 0);
        }
        TaElemKind::I32 | TaElemKind::U32 => {
            builder.ins().store(mem, val_i32, elem_ptr, 0);
        }
        TaElemKind::U8Clamped => {
            let zero = builder.ins().iconst(types::I32, 0);
            let max = builder.ins().iconst(types::I32, 255);
            let lt_zero = builder.ins().icmp_imm_s(IntCC::SignedLessThan, val_i32, 0);
            let c_lo = builder.ins().select(lt_zero, zero, val_i32);
            let gt_max = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThan, c_lo, 255);
            let clamped = builder.ins().select(gt_max, max, c_lo);
            let v = builder.ins().ireduce(types::I8, clamped);
            builder.ins().store(mem, v, elem_ptr, 0);
        }
        TaElemKind::F32 | TaElemKind::F64 => {}
    }
}

/// Emits a typed-array integer store from an unboxed `f64`, jumping to `done_block` on
/// fast-path store or `slow_block` for NaN/Inf/out-of-range doubles.
#[allow(clippy::too_many_arguments)]
fn emit_ta_store_f64_int(
    builder: &mut FunctionBuilder<'_>,
    kind: TaElemKind,
    elem_ptr: Value,
    fv: Value,
    done_block: Block,
    slow_block: Block,
) {
    match kind {
        TaElemKind::U8Clamped => {
            // ES2024 ToUint8Clamp: NaN -> 0, <= 0 -> 0, >= 255 -> 255, half-to-even.
            let zero_f = builder.ins().f64const(0.0);
            let max_f = builder.ins().f64const(255.0);
            let gt_zero = builder.ins().fcmp(FloatCC::GreaterThan, fv, zero_f);
            let clamped_lo = builder.ins().select(gt_zero, fv, zero_f);
            let lt_max = builder.ins().fcmp(FloatCC::LessThan, clamped_lo, max_f);
            let clamped = builder.ins().select(lt_max, clamped_lo, max_f);
            let rounded = builder.ins().nearest(clamped);
            let v_i32 = builder.ins().fcvt_to_uint(types::I32, rounded);
            let v_i8 = builder.ins().ireduce(types::I8, v_i32);
            builder
                .ins()
                .store(MemFlagsData::trusted(), v_i8, elem_ptr, 0);
            builder.ins().jump(done_block, &[]);
        }
        TaElemKind::F32 | TaElemKind::F64 => {
            builder.ins().jump(slow_block, &[]);
        }
        _ => {
            // Finite f64 in [-2^52, 2^52] fits exactly in i64; truncating toward zero
            // and reducing to i32 matches ECMAScript ToInt32 / ToUint32 (and further
            // ireduce matches Int8 / Uint8 / Int16 / Uint16).
            let f64_store_blk = builder.create_block();
            let min_f = builder.ins().f64const(-4_503_599_627_370_496.0);
            let max_f = builder.ins().f64const(4_503_599_627_370_496.0);
            let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, fv, min_f);
            let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, fv, max_f);
            let in_range = builder.ins().band(ge_min, le_max);
            builder
                .ins()
                .brif(in_range, f64_store_blk, &[], slow_block, &[]);

            builder.switch_to_block(f64_store_blk);
            let v_i64 = builder.ins().fcvt_to_sint(types::I64, fv);
            let v_i32 = builder.ins().ireduce(types::I32, v_i64);
            emit_ta_store_trunc_i32(builder, kind, elem_ptr, v_i32);
            builder.ins().jump(done_block, &[]);
        }
    }
}

/// Emits a typed-array store from a boxed `JsValue` (with precomputed tag mask & `is_int`),
/// jumping to `done_block` on fast-path store or `slow_block` for non-numbers / out-of-range
/// doubles.
#[allow(clippy::too_many_arguments)]
fn emit_ta_store_boxed_int(
    builder: &mut FunctionBuilder<'_>,
    desc: TaKindDesc,
    data_ptr: Value,
    key_ptr: Value,
    val_v: Value,
    val_masked: Value,
    val_is_int: Value,
    done_block: Block,
    slow_block: Block,
) {
    let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
    let smi_blk = builder.create_block();
    let not_smi_blk = builder.create_block();
    let f64_blk = builder.create_block();
    builder
        .ins()
        .brif(val_is_int, smi_blk, &[], not_smi_blk, &[]);

    builder.switch_to_block(smi_blk);
    let vi = builder.ins().ireduce(types::I32, val_v);
    emit_ta_store_trunc_i32(builder, desc.kind, elem_ptr, vi);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(not_smi_blk);
    let is_non_num =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, val_masked, TAG_INT);
    builder
        .ins()
        .brif(is_non_num, slow_block, &[], f64_blk, &[]);

    builder.switch_to_block(f64_blk);
    let fv = builder
        .ins()
        .bitcast(types::F64, MemFlagsData::new(), val_v);
    emit_ta_store_f64_int(builder, desc.kind, elem_ptr, fv, done_block, slow_block);
}

fn emit_get_index(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    key: u16,
) -> Option<bool> {
    let hoisted_ta = state.find_active_hoisted_ta(obj);
    let local_ta = if hoisted_ta.is_none() {
        state.find_local_ta(obj, false)
    } else {
        None
    };
    if let Some((ta_tag, ptr_var, len_var, bce_iv_reg)) =
        hoisted_ta.or_else(|| local_ta.map(|e| (e.ta_tag, e.ptr_var, e.len_var, None)))
    {
        let data_ptr = builder.use_var(ptr_var);
        let len = builder.use_var(len_var);
        let use_local_f64 = (ta_tag == FAST_META_TA_F32 || ta_tag == FAST_META_TA_F64)
            && state.active_f64_var(dst).is_none()
            && state.active_i32_var(dst).is_none()
            && state.active_u32_var(dst).is_none()
            && state.val_var(dst as usize).is_some()
            && (dst as usize) < 64
            && !state.boxed_mask.get(dst as usize).copied().unwrap_or(true);
        if let Some(entry) = local_ta
            && (ta_tag == FAST_META_TA_F32 || ta_tag == FAST_META_TA_F64)
            && let Some(k) = state.get_local_const_smi(key)
            && k >= 0
            && let Some(byte_off) = k.checked_mul(if ta_tag == FAST_META_TA_F32 { 4 } else { 8 })
        {
            let ku = k as u32;
            let emit_const_load = |builder: &mut FunctionBuilder<'_>| -> Option<()> {
                let val_f64 = if ta_tag == FAST_META_TA_F32 {
                    let vf =
                        builder
                            .ins()
                            .load(types::F32, MemFlagsData::trusted(), data_ptr, byte_off);
                    builder.ins().fpromote(types::F64, vf)
                } else {
                    builder
                        .ins()
                        .load(types::F64, MemFlagsData::trusted(), data_ptr, byte_off)
                };
                if let Some(dst_f64_var) = state.active_f64_var(dst) {
                    builder.def_var(dst_f64_var, val_f64);
                } else if use_local_f64 {
                    state.set_local_f64(dst, val_f64);
                } else {
                    let boxed = state.box_f64(builder, val_f64);
                    state.write_reg(builder, dst, boxed, pc + 1)?;
                }
                Some(())
            };
            if ku < entry.checked_min_len {
                emit_const_load(builder)?;
                return Some(false);
            }
            if entry.checked_min_len == 0
                && let Some(max_k) = scan_block_max_const_ta_idx(
                    state.proto,
                    pc as usize,
                    obj,
                    &state.block_starts,
                    &state.local_const_smi,
                )
                && ku <= max_k
            {
                let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
                let ptr_ok = builder.ins().icmp(IntCC::NotEqual, data_ptr, zero_ptr);
                let max_k_val = builder.ins().iconst(types::I32, i64::from(max_k));
                let len_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, len, max_k_val);
                let ok = builder.ins().band(ptr_ok, len_ok);
                let hit_block = builder.create_block();
                let deopt_block = builder.create_block();
                builder.set_cold_block(deopt_block);
                builder.ins().brif(ok, hit_block, &[], deopt_block, &[]);

                builder.switch_to_block(deopt_block);
                state.jump_deopt(builder, pc);

                builder.switch_to_block(hit_block);
                emit_const_load(builder)?;
                state.set_local_ta_checked_min_len(obj, false, max_k + 1);
                return Some(false);
            }
        }
        let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
        let ptr_ok = builder.ins().icmp(IntCC::NotEqual, data_ptr, zero_ptr);
        let (key_i32, fast_ok) = if let Some(key_i32_var) = state.active_i32_var(key) {
            let k = builder.use_var(key_i32_var);
            if bce_iv_reg == Some(key) {
                (k, ptr_ok)
            } else {
                let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
                (k, builder.ins().band(ptr_ok, in_bounds))
            }
        } else if let Some(key_u32_var) = state.active_u32_var(key) {
            let k = builder.use_var(key_u32_var);
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            (k, builder.ins().band(ptr_ok, in_bounds))
        } else if let Some(k_smi) = state.get_local_const_smi(key) {
            let k = builder.ins().iconst(types::I32, i64::from(k_smi));
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            (k, builder.ins().band(ptr_ok, in_bounds))
        } else {
            let kval = state.read_reg(builder, key, pc)?;
            let (k, key_valid) = emit_extract_index_key(builder, state, kval, false);
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            let key_ok = builder.ins().band(key_valid, in_bounds);
            (k, builder.ins().band(ptr_ok, key_ok))
        };
        if hoisted_ta.is_some()
            && (ta_tag == FAST_META_TA_F32 || ta_tag == FAST_META_TA_F64)
            && use_local_f64
        {
            // Deopt instead of calling get_index + reload_fast_meta on hoisted
            // F32/F64 loads: reload_fast_meta zeroes ptr_var for every hoisted
            // TA in the loop and merges back, creating cascading ptr PHIs and
            // blocking CSE of `data_ptr != 0` across loads.
            let hit_block = builder.create_block();
            let deopt_block = builder.create_block();
            builder.set_cold_block(deopt_block);
            builder
                .ins()
                .brif(fast_ok, hit_block, &[], deopt_block, &[]);

            builder.switch_to_block(deopt_block);
            state.jump_deopt(builder, pc);

            builder.switch_to_block(hit_block);
            let key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            let val_f64 = if ta_tag == FAST_META_TA_F32 {
                let off = builder.ins().ishl_imm_s(key_ptr, 2);
                let elem_ptr = builder.ins().iadd(data_ptr, off);
                let val_f32 = builder
                    .ins()
                    .load(types::F32, MemFlagsData::trusted(), elem_ptr, 0);
                builder.ins().fpromote(types::F64, val_f32)
            } else {
                let off = builder.ins().ishl_imm_s(key_ptr, 3);
                let elem_ptr = builder.ins().iadd(data_ptr, off);
                builder
                    .ins()
                    .load(types::F64, MemFlagsData::trusted(), elem_ptr, 0)
            };
            state.set_local_f64(dst, val_f64);
            return Some(false);
        }
        let hit_block = builder.create_block();
        let slow_block = builder.create_block();
        builder.set_cold_block(slow_block);
        let done_block = builder.create_block();
        if use_local_f64 {
            let _ = builder.append_block_param(done_block, types::F64);
        }
        builder.ins().brif(fast_ok, hit_block, &[], slow_block, &[]);

        builder.switch_to_block(hit_block);
        let key_ptr = if state.ptr_ty == types::I32 {
            key_i32
        } else {
            builder.ins().uextend(state.ptr_ty, key_i32)
        };
        let mut hit_f64 = None;
        let desc = ta_desc_by_tag(ta_tag).unwrap_or(TA_KIND_DESCS[1]); // default I32
        match desc.kind {
            TaElemKind::F32 | TaElemKind::F64 => {
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                let val_f64 = if desc.kind == TaElemKind::F32 {
                    let val_f32 =
                        builder
                            .ins()
                            .load(types::F32, MemFlagsData::trusted(), elem_ptr, 0);
                    builder.ins().fpromote(types::F64, val_f32)
                } else {
                    builder
                        .ins()
                        .load(types::F64, MemFlagsData::trusted(), elem_ptr, 0)
                };
                if let Some(dst_f64_var) = state.active_f64_var(dst) {
                    builder.def_var(dst_f64_var, val_f64);
                } else if use_local_f64 {
                    hit_f64 = Some(val_f64);
                } else {
                    let boxed = state.box_f64(builder, val_f64);
                    state.write_reg(builder, dst, boxed, pc + 1)?;
                }
            }
            TaElemKind::U32 => {
                if let Some(dst_u32_var) = state.active_u32_var(dst) {
                    let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                    let val_u32 =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), elem_ptr, 0);
                    builder.def_var(dst_u32_var, val_u32);
                } else {
                    let boxed = emit_ta_load_to_boxed(builder, state, desc, data_ptr, key_ptr);
                    state.write_reg(builder, dst, boxed, pc + 1)?;
                }
            }
            int_kind => {
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                if let Some(val_i32) = emit_ta_load_int_i32(builder, int_kind, elem_ptr) {
                    if let Some(dst_i32_var) = state.active_i32_var(dst) {
                        builder.def_var(dst_i32_var, val_i32);
                    } else {
                        let boxed = state.box_i32(builder, val_i32);
                        state.write_reg(builder, dst, boxed, pc + 1)?;
                    }
                }
            }
        }
        if let Some(fv) = hit_f64 {
            builder
                .ins()
                .jump(done_block, &[cranelift_codegen::ir::BlockArg::Value(fv)]);
        } else {
            builder.ins().jump(done_block, &[]);
        }

        builder.switch_to_block(slow_block);
        let obj_v = state.read_reg(builder, obj, pc)?;
        let key_v = state.read_reg(builder, key, pc)?;
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_index));
        let inst = builder.ins().call_indirect(
            state.sigs.get_index,
            fn_ptr,
            &[state.ctx_ptr, obj_v, key_v],
        );
        let slow_val = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        if use_local_f64 {
            let is_i = state.is_int(builder, slow_val);
            let is_f = state.is_f64(builder, slow_val);
            let slow_i = builder.create_block();
            let slow_not_i = builder.create_block();
            let slow_f = builder.create_block();
            let slow_bail = builder.create_block();
            builder.ins().brif(is_i, slow_i, &[], slow_not_i, &[]);

            builder.switch_to_block(slow_i);
            let iv = builder.ins().ireduce(types::I32, slow_val);
            let fv = builder.ins().fcvt_from_sint(types::F64, iv);
            builder
                .ins()
                .jump(done_block, &[cranelift_codegen::ir::BlockArg::Value(fv)]);

            builder.switch_to_block(slow_not_i);
            builder.ins().brif(is_f, slow_f, &[], slow_bail, &[]);

            builder.switch_to_block(slow_f);
            let fv = builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), slow_val);
            builder
                .ins()
                .jump(done_block, &[cranelift_codegen::ir::BlockArg::Value(fv)]);

            builder.switch_to_block(slow_bail);
            let prev_f64 = state.local_f64[dst as usize].get();
            let prev_dirty = state.local_f64_dirty.get();
            state.clear_local_f64_reg(dst);
            if let Some(var) = state.val_var(dst as usize) {
                builder.def_var(var, slow_val);
            }
            state.jump_deopt(builder, pc + 1);
            state.local_f64[dst as usize].set(prev_f64);
            state.local_f64_dirty.set(prev_dirty);
        } else {
            state.write_reg(builder, dst, slow_val, pc + 1)?;
            builder.ins().jump(done_block, &[]);
        }

        builder.switch_to_block(done_block);
        if use_local_f64 {
            let fv = builder.block_params(done_block)[0];
            state.set_local_f64(dst, fv);
        }
        return Some(false);
    }

    let obj_v = state.read_reg(builder, obj, pc)?;
    let key_v = state.read_reg(builder, key, pc)?;

    let raw_fb = state
        .proto
        .index_feedback
        .get(pc as usize)
        .copied()
        .unwrap_or(0);
    let fb = state.effective_index_fb(pc);
    let emit_arr = (fb & crate::bytecode::IDX_FB_ARRAY) != 0 || fb == 0;
    let mut enabled_tas: Vec<TaKindDesc> = TA_KIND_DESCS
        .iter()
        .copied()
        .filter(|d| (fb & d.fb_bit) != 0)
        .collect();
    if raw_fb == 0 && state.proto_ta_fb != 0 && !enabled_tas.is_empty() {
        let pfb = state.proto_ta_fb;
        enabled_tas.sort_by_key(|d| u8::from((pfb & d.fb_bit) == 0));
    }
    let emit_ta = !enabled_tas.is_empty();
    let emit_str = fb == 0 || (fb & crate::bytecode::IDX_FB_OTHER) != 0;
    let emit_any_int_ta = enabled_tas
        .iter()
        .any(|d| !matches!(d.kind, TaElemKind::F32 | TaElemKind::F64));
    let emit_any_float_ta = enabled_tas
        .iter()
        .any(|d| matches!(d.kind, TaElemKind::F32 | TaElemKind::F64));
    // An array hit leaves the cache empty, and a constant index on an empty
    // cache deopts, so only typed-array-only sites cache.
    let cache_get_tag = if enabled_tas.len() == 1
        && !emit_arr
        && state.find_local_ta(obj, false).is_none()
        && obj != dst
    {
        Some(enabled_tas[0].tag)
    } else {
        None
    };
    let get_cache_vars = cache_get_tag.map(|tag| {
        let pv = builder.declare_var(state.ptr_ty);
        let lv = builder.declare_var(types::I32);
        let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
        let zero_i32 = builder.ins().iconst(types::I32, 0);
        builder.def_var(pv, zero_ptr);
        builder.def_var(lv, zero_i32);
        (tag, pv, lv)
    });
    let use_local_f64 = !emit_arr
        && !emit_any_int_ta
        && emit_any_float_ta
        && state.active_f64_var(dst).is_none()
        && state.active_i32_var(dst).is_none()
        && state.val_var(dst as usize).is_some()
        && (dst as usize) < 64
        && !state.boxed_mask.get(dst as usize).copied().unwrap_or(true);

    let emit_str = emit_str && !use_local_f64;
    let slow_block = builder.create_block();
    if emit_arr || emit_ta || emit_str {
        builder.set_cold_block(slow_block);
    }
    let done_block = builder.create_block();
    if use_local_f64 {
        let _ = builder.append_block_param(done_block, types::F64);
    }

    if !emit_arr && !emit_ta && !emit_str {
        builder.ins().jump(slow_block, &[]);
    } else {
        let shift_32 = builder.ins().iconst(types::I64, 32);
        let (key_i32, key_ok) = if let Some(key_i32_var) = state.active_i32_var(key) {
            let k = builder.use_var(key_i32_var);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, is_non_neg)
        } else if let Some(key_u32_var) = state.active_u32_var(key) {
            let k = builder.use_var(key_u32_var);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, is_non_neg)
        } else if let Some(k_smi) = state.get_local_const_smi(key) {
            let k = builder.ins().iconst(types::I32, i64::from(k_smi));
            let is_non_neg = builder.ins().iconst(types::I8, i64::from(k_smi >= 0));
            (k, is_non_neg)
        } else {
            let (k, key_valid) = emit_extract_index_key(builder, state, key_v, false);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, builder.ins().band(key_valid, is_non_neg))
        };

        let prefix_check = builder.create_block();
        builder
            .ins()
            .brif(key_ok, prefix_check, &[], slow_block, &[]);

        builder.switch_to_block(prefix_check);
        let obj_prefix = builder.ins().ushr(obj_v, shift_32);
        let ta_prefix_check = if emit_ta {
            Some(builder.create_block())
        } else {
            None
        };
        let str_prefix_check = if emit_str {
            Some(builder.create_block())
        } else {
            None
        };

        if emit_arr {
            let want_arr = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
            let is_arr_prefix = builder.ins().icmp(IntCC::Equal, obj_prefix, want_arr);
            let arr_check = builder.create_block();
            let else_blk = ta_prefix_check.or(str_prefix_check).unwrap_or(slow_block);
            builder
                .ins()
                .brif(is_arr_prefix, arr_check, &[], else_blk, &[]);

            builder.switch_to_block(arr_check);
            let (_arr_off, arr_hdr) =
                emit_arena_kind_hdr(builder, state, obj_v, ARRAY_HANDLE_PREFIX, slow_block);
            let arr_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
            let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
            let len_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, arr_len, i64::from(u32::MAX as i32));
            let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
            let in_arr = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, key_i32, arr_len);
            let fast_ok = builder.ins().band(is_arr, len_ok);
            let fast_ok = builder.ins().band(fast_ok, ptr_ok);
            let fast_ok = builder.ins().band(fast_ok, in_arr);

            let hit_block = builder.create_block();
            builder.ins().brif(fast_ok, hit_block, &[], slow_block, &[]);

            builder.switch_to_block(hit_block);
            let key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            let eight = builder.ins().iconst(state.ptr_ty, 8);
            let byte_off = builder.ins().imul(key_ptr, eight);
            let elem_ptr = builder.ins().iadd(data_ptr, byte_off);
            let val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
            let hole = builder.ins().iconst(types::I64, TAG_EMPTY);
            let not_hole = builder.ins().icmp(IntCC::NotEqual, val, hole);
            let fast_store = builder.create_block();
            builder
                .ins()
                .brif(not_hole, fast_store, &[], slow_block, &[]);

            builder.switch_to_block(fast_store);
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done_block, &[]);
        } else if let Some(ta_blk) = ta_prefix_check.or(str_prefix_check) {
            builder.ins().jump(ta_blk, &[]);
        }

        if let Some(ta_prefix_check) = ta_prefix_check {
            builder.switch_to_block(ta_prefix_check);
            let ta_else = str_prefix_check.unwrap_or(slow_block);
            let is_ta_prefix =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, obj_prefix, TYPED_ARRAY_HANDLE_PREFIX);
            let ta_check = builder.create_block();
            builder
                .ins()
                .brif(is_ta_prefix, ta_check, &[], ta_else, &[]);

            builder.switch_to_block(ta_check);
            let (_ta_off, ta_hdr) =
                emit_arena_kind_hdr(builder, state, obj_v, TYPED_ARRAY_HANDLE_PREFIX, slow_block);
            let ta_tag = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ta_hdr, 0);
            let ta_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ta_hdr, 12);
            let ta_data_ptr = builder
                .ins()
                .load(state.ptr_ty, MemFlagsData::trusted(), ta_hdr, 24);
            let ta_in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, key_i32, ta_len);
            let ta_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ta_data_ptr, 0);
            let ta_ok = builder.ins().band(ta_in_bounds, ta_ptr_ok);
            let ta_hit = builder.create_block();
            builder.ins().brif(ta_ok, ta_hit, &[], slow_block, &[]);

            builder.switch_to_block(ta_hit);
            let ta_key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };

            let mut next_chk: Option<cranelift_codegen::ir::Block> = None;
            for (idx, desc) in enabled_tas.iter().copied().enumerate() {
                if let Some(chk) = next_chk.take() {
                    builder.switch_to_block(chk);
                }
                let hit_blk = builder.create_block();
                let else_blk = if idx + 1 < enabled_tas.len() {
                    let b = builder.create_block();
                    next_chk = Some(b);
                    b
                } else {
                    slow_block
                };
                let tag_c = builder.ins().iconst(types::I32, i64::from(desc.tag));
                let is_match = builder.ins().icmp(IntCC::Equal, ta_tag, tag_c);
                builder.ins().brif(is_match, hit_blk, &[], else_blk, &[]);

                builder.switch_to_block(hit_blk);
                if let Some((ctag, pv, lv)) = get_cache_vars
                    && ctag == desc.tag
                {
                    builder.def_var(pv, ta_data_ptr);
                    builder.def_var(lv, ta_len);
                }
                if use_local_f64 && matches!(desc.kind, TaElemKind::F32 | TaElemKind::F64) {
                    let elem_ptr = emit_ta_elem_ptr(builder, ta_data_ptr, ta_key_ptr, desc.shift);
                    let val_f64 = if desc.kind == TaElemKind::F32 {
                        let vf =
                            builder
                                .ins()
                                .load(types::F32, MemFlagsData::trusted(), elem_ptr, 0);
                        builder.ins().fpromote(types::F64, vf)
                    } else {
                        builder
                            .ins()
                            .load(types::F64, MemFlagsData::trusted(), elem_ptr, 0)
                    };
                    builder.ins().jump(
                        done_block,
                        &[cranelift_codegen::ir::BlockArg::Value(val_f64)],
                    );
                } else {
                    let boxed =
                        emit_ta_load_to_boxed(builder, state, desc, ta_data_ptr, ta_key_ptr);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_block, &[]);
                }
            }
        }

        if let Some(str_prefix_check) = str_prefix_check {
            builder.switch_to_block(str_prefix_check);
            let is_str_prefix =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, obj_prefix, STRING_HANDLE_PREFIX);
            let str_check = builder.create_block();
            builder
                .ins()
                .brif(is_str_prefix, str_check, &[], slow_block, &[]);

            builder.switch_to_block(str_check);
            let (_str_off, str_hdr) =
                emit_arena_kind_hdr(builder, state, obj_v, STRING_HANDLE_PREFIX, slow_block);
            let flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), str_hdr, 7);
            let ascii_bit = builder
                .ins()
                .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_ASCII.bits()));
            let is_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
            let packed_bit = builder
                .ins()
                .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_PACKED_ASCII.bits()));
            let is_packed = builder.ins().icmp_imm_s(IntCC::NotEqual, packed_bit, 0);
            let raw_data_ptr =
                builder
                    .ins()
                    .load(state.ptr_ty, MemFlagsData::trusted(), str_hdr, 24);
            let inline_data_ptr = builder.ins().iadd_imm_s(str_hdr, 24);
            let str_data_ptr = builder
                .ins()
                .select(is_packed, inline_data_ptr, raw_data_ptr);
            let has_data = builder.ins().icmp_imm_s(IntCC::NotEqual, str_data_ptr, 0);
            let str_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
            let in_str = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, key_i32, str_len);
            let ascii_tbl_ptr = builder.ins().load(
                state.ptr_ty,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, ascii_chars_ptr) as i32,
            );
            let has_tbl = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_tbl_ptr, 0);
            let str_ok = builder.ins().band(is_ascii, has_data);
            let str_ok = builder.ins().band(str_ok, in_str);
            let str_ok = builder.ins().band(str_ok, has_tbl);
            let str_hit = builder.create_block();
            builder.ins().brif(str_ok, str_hit, &[], slow_block, &[]);

            builder.switch_to_block(str_hit);
            let key_ext = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            let byte_ptr = builder.ins().iadd(str_data_ptr, key_ext);
            let ch_u8 = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), byte_ptr, 0);
            let ch_idx = builder.ins().uextend(state.ptr_ty, ch_u8);
            let eight = builder.ins().iconst(state.ptr_ty, 8);
            let ch_off = builder.ins().imul(ch_idx, eight);
            let ch_ptr = builder.ins().iadd(ascii_tbl_ptr, ch_off);
            let ch_bits = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), ch_ptr, 0);
            builder.def_var(state.tmp_i64, ch_bits);
            builder.ins().jump(done_block, &[]);
        }
    }

    builder.switch_to_block(slow_block);
    if !use_local_f64 {
        let mega_miss_blk = builder.create_block();
        builder.set_cold_block(mega_miss_blk);
        let (_obj_cell, obj_hdr, obj_shape) = emit_arena_object_hdr(
            builder,
            state,
            obj_v,
            mega_miss_blk,
            crate::gc::header::CellFlags::DICT_MODE.bits()
                | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits(),
        );
        let (_key_cell, key_hdr) =
            emit_arena_kind_hdr(builder, state, key_v, STRING_HANDLE_PREFIX, mega_miss_blk);
        let atom_plus_one = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), key_hdr, 8);
        let mega_val = emit_mega_prop_get(
            builder,
            state,
            obj_hdr,
            obj_shape,
            atom_plus_one,
            mega_miss_blk,
        );
        state.bump_ic_hit(builder);
        builder.def_var(state.tmp_i64, mega_val);
        builder.ins().jump(done_block, &[]);
        builder.switch_to_block(mega_miss_blk);

        let hc_miss_blk = builder.create_block();
        let (_hc_off, hc_hdr) =
            emit_arena_kind_hdr(builder, state, obj_v, OBJECT_HANDLE_PREFIX, hc_miss_blk);
        let hc_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hc_hdr, 7);
        let hc_bit = builder.ins().band_imm_s(
            hc_flags,
            i64::from(crate::gc::header::CellFlags::HAS_HOST_DATA.bits()),
        );
        let is_hc = builder.ins().icmp_imm_s(IntCC::NotEqual, hc_bit, 0);
        let key_is_int = state.is_int(builder, key_v);
        let key_i32 = builder.ins().ireduce(types::I32, key_v);
        let key_non_neg = builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, key_i32, 0);
        let hc_ok = builder.ins().band(is_hc, key_is_int);
        let hc_ok = builder.ins().band(hc_ok, key_non_neg);
        let hc_hit_blk = builder.create_block();
        builder.ins().brif(hc_ok, hc_hit_blk, &[], hc_miss_blk, &[]);

        builder.switch_to_block(hc_hit_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let hc_fn =
            state.load_helper_fn(builder, offset_of!(JitHelpers, host_collection_get_index));
        let hc_inst = builder.ins().call_indirect(
            state.sigs.host_collection_get_index,
            hc_fn,
            &[state.ctx_ptr, obj_v, key_i32],
        );
        let hc_val = *builder.inst_results(hc_inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, hc_val);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(hc_miss_blk);
    }
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, get_index));
    let inst =
        builder
            .ins()
            .call_indirect(state.sigs.get_index, fn_ptr, &[state.ctx_ptr, obj_v, key_v]);
    let slow_val = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    if use_local_f64 {
        let is_i = state.is_int(builder, slow_val);
        let is_f = state.is_f64(builder, slow_val);
        let slow_i = builder.create_block();
        let slow_not_i = builder.create_block();
        let slow_f = builder.create_block();
        let slow_bail = builder.create_block();
        builder.ins().brif(is_i, slow_i, &[], slow_not_i, &[]);

        builder.switch_to_block(slow_i);
        let iv = builder.ins().ireduce(types::I32, slow_val);
        let fv = builder.ins().fcvt_from_sint(types::F64, iv);
        builder
            .ins()
            .jump(done_block, &[cranelift_codegen::ir::BlockArg::Value(fv)]);

        builder.switch_to_block(slow_not_i);
        builder.ins().brif(is_f, slow_f, &[], slow_bail, &[]);

        builder.switch_to_block(slow_f);
        let fv = builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), slow_val);
        builder
            .ins()
            .jump(done_block, &[cranelift_codegen::ir::BlockArg::Value(fv)]);

        builder.switch_to_block(slow_bail);
        let prev_f64 = state.local_f64[dst as usize].get();
        let prev_dirty = state.local_f64_dirty.get();
        state.clear_local_f64_reg(dst);
        if let Some(var) = state.val_var(dst as usize) {
            builder.def_var(var, slow_val);
        }
        state.jump_deopt(builder, pc + 1);
        state.local_f64[dst as usize].set(prev_f64);
        state.local_f64_dirty.set(prev_dirty);
    } else {
        builder.def_var(state.tmp_i64, slow_val);
        builder.ins().jump(done_block, &[]);
    }

    builder.switch_to_block(done_block);
    if let Some((ta_tag, ptr_var, len_var)) = get_cache_vars {
        state.local_ta_cache.borrow_mut().push(LocalTaEntry {
            reg: obj,
            ta_tag,
            ptr_var,
            len_var,
            writable: false,
            checked_min_len: 0,
        });
    }
    if use_local_f64 {
        let fv = builder.block_params(done_block)[0];
        state.set_local_f64(dst, fv);
    } else {
        let merged_val = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, merged_val, pc + 1)?;
    }
    Some(false)
}

fn emit_define_own_index(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    key: u16,
    val: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let key_v = state.read_reg(builder, key, pc)?;
    let val_v = state.read_reg(builder, val, pc)?;
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, define_own_index));
    let _ = builder.ins().call_indirect(
        state.sigs.set_index,
        fn_ptr,
        &[state.ctx_ptr, obj_v, key_v, val_v],
    );
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    Some(false)
}

fn emit_set_index(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    key: u16,
    val: u16,
) -> Option<bool> {
    let hoisted_ta = state.find_active_hoisted_ta(obj);
    let local_ta = if hoisted_ta.is_none() {
        state.find_local_ta(obj, true)
    } else {
        None
    };
    if let Some((ta_tag, ptr_var, len_var, bce_iv_reg)) =
        hoisted_ta.or_else(|| local_ta.map(|e| (e.ta_tag, e.ptr_var, e.len_var, None)))
    {
        let data_ptr = builder.use_var(ptr_var);
        let len = builder.use_var(len_var);
        if let Some(entry) = local_ta
            && (ta_tag == FAST_META_TA_F32 || ta_tag == FAST_META_TA_F64)
            && let Some(k) = state.get_local_const_smi(key)
            && k >= 0
            && let Some(byte_off) = k.checked_mul(if ta_tag == FAST_META_TA_F32 { 4 } else { 8 })
            && let Some(v_f64) = if let Some(val_f64_var) = state.active_f64_var(val) {
                Some(builder.use_var(val_f64_var))
            } else if let Some(fv) = state.get_local_f64(val) {
                Some(fv)
            } else if let Some(val_i32_var) = state.active_i32_var(val) {
                let vi = builder.use_var(val_i32_var);
                Some(builder.ins().fcvt_from_sint(types::F64, vi))
            } else {
                state
                    .get_local_const_smi(val)
                    .map(|sv| builder.ins().f64const(sv as f64))
            }
        {
            let ku = k as u32;
            let emit_const_store = |builder: &mut FunctionBuilder<'_>| {
                if ta_tag == FAST_META_TA_F32 {
                    let v_f32 = builder.ins().fdemote(types::F32, v_f64);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), v_f32, data_ptr, byte_off);
                } else {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), v_f64, data_ptr, byte_off);
                }
            };
            if ku < entry.checked_min_len {
                emit_const_store(builder);
                return Some(false);
            }
            if entry.checked_min_len == 0
                && let Some(max_k) = scan_block_max_const_ta_idx(
                    state.proto,
                    pc as usize,
                    obj,
                    &state.block_starts,
                    &state.local_const_smi,
                )
                && ku <= max_k
            {
                let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
                let ptr_ok = builder.ins().icmp(IntCC::NotEqual, data_ptr, zero_ptr);
                let max_k_val = builder.ins().iconst(types::I32, i64::from(max_k));
                let len_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThan, len, max_k_val);
                let ok = builder.ins().band(ptr_ok, len_ok);
                let hit_block = builder.create_block();
                let deopt_block = builder.create_block();
                builder.set_cold_block(deopt_block);
                builder.ins().brif(ok, hit_block, &[], deopt_block, &[]);

                builder.switch_to_block(deopt_block);
                state.jump_deopt(builder, pc);

                builder.switch_to_block(hit_block);
                emit_const_store(builder);
                state.set_local_ta_checked_min_len(obj, true, max_k + 1);
                return Some(false);
            }
        }
        let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
        let ptr_ok = builder.ins().icmp(IntCC::NotEqual, data_ptr, zero_ptr);
        let (key_i32, fast_ok) = if let Some(key_i32_var) = state.active_i32_var(key) {
            let k = builder.use_var(key_i32_var);
            if bce_iv_reg == Some(key) {
                (k, ptr_ok)
            } else {
                let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
                (k, builder.ins().band(ptr_ok, in_bounds))
            }
        } else if let Some(key_u32_var) = state.active_u32_var(key) {
            let k = builder.use_var(key_u32_var);
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            (k, builder.ins().band(ptr_ok, in_bounds))
        } else if let Some(k_smi) = state.get_local_const_smi(key) {
            let k = builder.ins().iconst(types::I32, i64::from(k_smi));
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            (k, builder.ins().band(ptr_ok, in_bounds))
        } else {
            let kval = state.read_reg(builder, key, pc)?;
            let (k, key_valid) = emit_extract_index_key(builder, state, kval, false);
            let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, len);
            let key_ok = builder.ins().band(key_valid, in_bounds);
            (k, builder.ins().band(ptr_ok, key_ok))
        };
        if hoisted_ta.is_some()
            && (ta_tag == FAST_META_TA_F32 || ta_tag == FAST_META_TA_F64)
            && let Some(v_f64) = if let Some(val_f64_var) = state.active_f64_var(val) {
                Some(builder.use_var(val_f64_var))
            } else if let Some(fv) = state.get_local_f64(val) {
                Some(fv)
            } else if let Some(val_i32_var) = state.active_i32_var(val) {
                let v_i32 = builder.use_var(val_i32_var);
                Some(builder.ins().fcvt_from_sint(types::F64, v_i32))
            } else if let Some(val_u32_var) = state.active_u32_var(val) {
                let v_u32 = builder.use_var(val_u32_var);
                Some(builder.ins().fcvt_from_uint(types::F64, v_u32))
            } else {
                None
            }
        {
            // Deopt instead of calling set_index + reload_fast_meta on hoisted
            // F32/F64 stores with unboxed numeric values: avoids loop-carried
            // zeroing PHIs on every hoisted TA ptr_var across the backedge.
            let hit_block = builder.create_block();
            let deopt_block = builder.create_block();
            builder.set_cold_block(deopt_block);
            builder
                .ins()
                .brif(fast_ok, hit_block, &[], deopt_block, &[]);

            builder.switch_to_block(deopt_block);
            state.jump_deopt(builder, pc);

            builder.switch_to_block(hit_block);
            let key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            if ta_tag == FAST_META_TA_F32 {
                let v_f32 = builder.ins().fdemote(types::F32, v_f64);
                let off = builder.ins().ishl_imm_s(key_ptr, 2);
                let elem_ptr = builder.ins().iadd(data_ptr, off);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), v_f32, elem_ptr, 0);
            } else {
                let off = builder.ins().ishl_imm_s(key_ptr, 3);
                let elem_ptr = builder.ins().iadd(data_ptr, off);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), v_f64, elem_ptr, 0);
            }
            return Some(false);
        }
        let hit_block = builder.create_block();
        let slow_block = builder.create_block();
        builder.set_cold_block(slow_block);
        let done_block = builder.create_block();
        builder.ins().brif(fast_ok, hit_block, &[], slow_block, &[]);

        builder.switch_to_block(hit_block);
        let key_ptr = if state.ptr_ty == types::I32 {
            key_i32
        } else {
            builder.ins().uextend(state.ptr_ty, key_i32)
        };
        let desc = ta_desc_by_tag(ta_tag).unwrap_or(TA_KIND_DESCS[1]); // default I32
        match desc.kind {
            TaElemKind::F32 | TaElemKind::F64 => {
                let v_f64 = if let Some(val_f64_var) = state.active_f64_var(val) {
                    builder.use_var(val_f64_var)
                } else if let Some(fv) = state.get_local_f64(val) {
                    fv
                } else if let Some(val_i32_var) = state.active_i32_var(val) {
                    let v_i32 = builder.use_var(val_i32_var);
                    builder.ins().fcvt_from_sint(types::F64, v_i32)
                } else if let Some(val_u32_var) = state.active_u32_var(val) {
                    let v_u32 = builder.use_var(val_u32_var);
                    builder.ins().fcvt_from_uint(types::F64, v_u32)
                } else {
                    let vval = state.read_reg(builder, val, pc)?;
                    let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                    let masked = builder.ins().band(vval, tag_mask);
                    let is_int = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
                    let is_f64 = builder
                        .ins()
                        .icmp_imm_s(IntCC::UnsignedLessThan, masked, TAG_INT);
                    let int_blk = builder.create_block();
                    let not_int_blk = builder.create_block();
                    let f64_blk = builder.create_block();
                    let val_join = builder.create_block();
                    let f64_param = builder.append_block_param(val_join, types::F64);
                    builder.ins().brif(is_int, int_blk, &[], not_int_blk, &[]);

                    builder.switch_to_block(int_blk);
                    let vi = builder.ins().ireduce(types::I32, vval);
                    let vf = builder.ins().fcvt_from_sint(types::F64, vi);
                    builder
                        .ins()
                        .jump(val_join, &[cranelift_codegen::ir::BlockArg::Value(vf)]);

                    builder.switch_to_block(not_int_blk);
                    builder.ins().brif(is_f64, f64_blk, &[], slow_block, &[]);

                    builder.switch_to_block(f64_blk);
                    let vf = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::trusted(), vval);
                    builder
                        .ins()
                        .jump(val_join, &[cranelift_codegen::ir::BlockArg::Value(vf)]);

                    builder.switch_to_block(val_join);
                    f64_param
                };
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                if desc.kind == TaElemKind::F32 {
                    let v_f32 = builder.ins().fdemote(types::F32, v_f64);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), v_f32, elem_ptr, 0);
                } else {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), v_f64, elem_ptr, 0);
                }
                builder.ins().jump(done_block, &[]);
            }
            _ if state.active_i32_var(val).is_some() => {
                let v_i32 = builder.use_var(state.active_i32_var(val)?);
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                emit_ta_store_trunc_i32(builder, desc.kind, elem_ptr, v_i32);
                builder.ins().jump(done_block, &[]);
            }
            _ if state.active_u32_var(val).is_some() => {
                let v_u32 = builder.use_var(state.active_u32_var(val)?);
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                emit_ta_store_trunc_i32(builder, desc.kind, elem_ptr, v_u32);
                builder.ins().jump(done_block, &[]);
            }
            _ if state.active_f64_var(val).is_some() || state.get_local_f64(val).is_some() => {
                let v_f64 = if let Some(val_f64_var) = state.active_f64_var(val) {
                    builder.use_var(val_f64_var)
                } else {
                    state.get_local_f64(val)?
                };
                let elem_ptr = emit_ta_elem_ptr(builder, data_ptr, key_ptr, desc.shift);
                emit_ta_store_f64_int(builder, desc.kind, elem_ptr, v_f64, done_block, slow_block);
            }
            _ => {
                let vval = state.read_reg(builder, val, pc)?;
                let tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let masked = builder.ins().band(vval, tag_mask);
                let is_int = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
                emit_ta_store_boxed_int(
                    builder, desc, data_ptr, key_ptr, vval, masked, is_int, done_block, slow_block,
                );
            }
        }

        builder.switch_to_block(slow_block);
        let obj_v = state.read_reg(builder, obj, pc)?;
        let key_v = state.read_reg(builder, key, pc)?;
        let val_v = state.read_reg(builder, val, pc)?;
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_index));
        builder.ins().call_indirect(
            state.sigs.set_index,
            fn_ptr,
            &[state.ctx_ptr, obj_v, key_v, val_v],
        );
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.ins().jump(done_block, &[]);

        builder.switch_to_block(done_block);
        return Some(false);
    }

    let raw_fb = state
        .proto
        .index_feedback
        .get(pc as usize)
        .copied()
        .unwrap_or(0);
    let fb = state.effective_index_fb(pc);
    let emit_arr = (fb & crate::bytecode::IDX_FB_ARRAY) != 0;
    let mut enabled_tas: Vec<TaKindDesc> = TA_KIND_DESCS
        .iter()
        .copied()
        .filter(|d| (fb & d.fb_bit) != 0)
        .collect();
    if raw_fb == 0 && state.proto_ta_fb != 0 && !enabled_tas.is_empty() {
        let pfb = state.proto_ta_fb;
        enabled_tas.sort_by_key(|d| u8::from((pfb & d.fb_bit) == 0));
    }
    let emit_ta = !enabled_tas.is_empty();
    let emit_f32 = enabled_tas.iter().any(|d| d.kind == TaElemKind::F32);
    let emit_f64 = enabled_tas.iter().any(|d| d.kind == TaElemKind::F64);
    let enabled_int_tas: Vec<TaKindDesc> = enabled_tas
        .iter()
        .copied()
        .filter(|d| !matches!(d.kind, TaElemKind::F32 | TaElemKind::F64))
        .collect();
    let cache_set_tag =
        if enabled_tas.len() == 1 && !emit_arr && state.find_local_ta(obj, true).is_none() {
            Some(enabled_tas[0].tag)
        } else {
            None
        };
    let set_cache_vars = cache_set_tag.map(|tag| {
        let pv = builder.declare_var(state.ptr_ty);
        let lv = builder.declare_var(types::I32);
        let zero_ptr = builder.ins().iconst(state.ptr_ty, 0);
        let zero_i32 = builder.ins().iconst(types::I32, 0);
        builder.def_var(pv, zero_ptr);
        builder.def_var(lv, zero_i32);
        (tag, pv, lv)
    });

    let obj_v = state.read_reg(builder, obj, pc)?;
    let key_v = state.read_reg(builder, key, pc)?;
    let defer_val_box = state.get_local_f64(val).is_some()
        && !emit_arr
        && enabled_int_tas.is_empty()
        && (emit_f32 || emit_f64);
    let val_v = if defer_val_box {
        None
    } else {
        Some(state.read_reg(builder, val, pc)?)
    };

    let slow_block = builder.create_block();
    if emit_arr || emit_ta {
        builder.set_cold_block(slow_block);
    }
    let done_block = builder.create_block();

    if !emit_arr && !emit_ta {
        builder.ins().jump(slow_block, &[]);
    } else {
        let shift_32 = builder.ins().iconst(types::I64, 32);
        let (key_i32, key_ok) = if let Some(key_i32_var) = state.active_i32_var(key) {
            let k = builder.use_var(key_i32_var);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, is_non_neg)
        } else if let Some(key_u32_var) = state.active_u32_var(key) {
            let k = builder.use_var(key_u32_var);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, is_non_neg)
        } else if let Some(k_smi) = state.get_local_const_smi(key) {
            let k = builder.ins().iconst(types::I32, i64::from(k_smi));
            let is_non_neg = builder.ins().iconst(types::I8, i64::from(k_smi >= 0));
            (k, is_non_neg)
        } else {
            let (k, key_valid) = emit_extract_index_key(builder, state, key_v, false);
            let is_non_neg = builder
                .ins()
                .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, k, 0);
            (k, builder.ins().band(key_valid, is_non_neg))
        };

        let prefix_check = builder.create_block();
        builder
            .ins()
            .brif(key_ok, prefix_check, &[], slow_block, &[]);

        builder.switch_to_block(prefix_check);
        let obj_prefix = builder.ins().ushr(obj_v, shift_32);
        let ta_prefix_check = if emit_ta {
            Some(builder.create_block())
        } else {
            None
        };

        if emit_arr {
            let val_v = val_v?;
            let want_arr = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
            let is_arr_prefix = builder.ins().icmp(IntCC::Equal, obj_prefix, want_arr);
            let arr_check = builder.create_block();
            let else_blk = ta_prefix_check.unwrap_or(slow_block);
            builder
                .ins()
                .brif(is_arr_prefix, arr_check, &[], else_blk, &[]);

            builder.switch_to_block(arr_check);
            let (arr_off, arr_hdr) =
                emit_arena_kind_hdr(builder, state, obj_v, ARRAY_HANDLE_PREFIX, slow_block);
            let arr_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
            let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
            let len_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, arr_len, i64::from(u32::MAX as i32));
            let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
            let in_arr = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, key_i32, arr_len);
            let proto_clean = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, object_proto_clean) as i32,
            );
            let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
            let fast_ok = builder.ins().band(is_arr, len_ok);
            let fast_ok = builder.ins().band(fast_ok, ptr_ok);
            let fast_ok = builder.ins().band(fast_ok, in_arr);
            let fast_ok = builder.ins().band(fast_ok, clean_ok);

            let hit_block = builder.create_block();
            let arr_grow_check = builder.create_block();
            builder
                .ins()
                .brif(fast_ok, hit_block, &[], arr_grow_check, &[]);

            builder.switch_to_block(hit_block);
            let key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            let eight = builder.ins().iconst(state.ptr_ty, 8);
            let byte_off = builder.ins().imul(key_ptr, eight);
            let elem_ptr = builder.ins().iadd(data_ptr, byte_off);
            builder
                .ins()
                .store(MemFlagsData::trusted(), val_v, elem_ptr, 0);
            emit_arena_write_barrier(builder, state, arr_off, arr_hdr, val_v);
            builder.ins().jump(done_block, &[]);

            // Growth-by-one fast path for dense inline arrays with spare capacity.
            builder.switch_to_block(arr_grow_check);
            let is_grow_by_one = builder.ins().icmp(IntCC::Equal, key_i32, arr_len);
            let arr_shape = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), arr_hdr, 0);
            let inline_tag = builder
                .ins()
                .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
            let is_inline_shape = builder.ins().icmp(IntCC::Equal, arr_shape, inline_tag);
            let flag_mask = crate::heap::ARRAY_FLAG_INLINE
                .with(crate::gc::CellFlags::EXTENSIBLE)
                .with(crate::gc::CellFlags::FROZEN)
                .with(crate::gc::CellFlags::DICT_MODE)
                .bits();
            let flag_want = crate::heap::ARRAY_FLAG_INLINE
                .with(crate::gc::CellFlags::EXTENSIBLE)
                .bits();
            let cell_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), arr_hdr, 7);
            let masked_flags = builder.ins().band_imm_s(cell_flags, i64::from(flag_mask));
            let flags_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, masked_flags, i64::from(flag_want));
            let sc = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), arr_hdr, 6);
            let sc_ok = builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, sc, 3);
            let sc_i32 = builder.ins().uextend(types::I32, sc);
            let sc_x2 = builder.ins().ishl_imm_s(sc_i32, 1);
            let cap = builder.ins().iadd_imm_s(sc_x2, 2);
            let has_cap = builder.ins().icmp(IntCC::UnsignedLessThan, arr_len, cap);
            let grow_ok = builder.ins().band(is_grow_by_one, is_inline_shape);
            let grow_ok = builder.ins().band(grow_ok, flags_ok);
            let grow_ok = builder.ins().band(grow_ok, sc_ok);
            let grow_ok = builder.ins().band(grow_ok, has_cap);
            let grow_ok = builder.ins().band(grow_ok, clean_ok);
            let arr_grow_store = builder.create_block();
            builder
                .ins()
                .brif(grow_ok, arr_grow_store, &[], slow_block, &[]);

            builder.switch_to_block(arr_grow_store);
            let grow_idx_ptr = if state.ptr_ty == types::I32 {
                arr_len
            } else {
                builder.ins().uextend(state.ptr_ty, arr_len)
            };
            let grow_byte_off = builder.ins().ishl_imm_s(grow_idx_ptr, 3);
            let grow_slot = builder.ins().iadd(arr_hdr, grow_byte_off);
            builder
                .ins()
                .store(MemFlagsData::trusted(), val_v, grow_slot, 16);
            let new_len = builder.ins().iadd_imm_s(arr_len, 1);
            builder
                .ins()
                .store(MemFlagsData::trusted(), new_len, arr_hdr, 12);
            emit_arena_write_barrier(builder, state, arr_off, arr_hdr, val_v);
            builder.ins().jump(done_block, &[]);
        } else if let Some(ta_blk) = ta_prefix_check {
            builder.ins().jump(ta_blk, &[]);
        }

        if let Some(ta_prefix_check) = ta_prefix_check {
            builder.switch_to_block(ta_prefix_check);
            let (_ta_off, ta_hdr) =
                emit_arena_kind_hdr(builder, state, obj_v, TYPED_ARRAY_HANDLE_PREFIX, slow_block);
            let ta_tag = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ta_hdr, 0);
            let ta_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), ta_hdr, 7);
            let ta_writable = builder
                .ins()
                .band_imm_s(ta_flags, i64::from(crate::heap::TA_FLAG_WRITABLE.bits()));
            let ta_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ta_hdr, 12);
            let ta_data_ptr = builder
                .ins()
                .load(state.ptr_ty, MemFlagsData::trusted(), ta_hdr, 24);
            let ta_in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, key_i32, ta_len);
            let ta_is_dirty = builder.ins().icmp_imm_s(IntCC::NotEqual, ta_writable, 0);
            let ta_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ta_data_ptr, 0);
            let ta_can_write = builder.ins().band(ta_in_bounds, ta_is_dirty);
            let ta_can_write = builder.ins().band(ta_can_write, ta_ptr_ok);
            let ta_hit = builder.create_block();
            builder
                .ins()
                .brif(ta_can_write, ta_hit, &[], slow_block, &[]);

            builder.switch_to_block(ta_hit);
            let ta_key_ptr = if state.ptr_ty == types::I32 {
                key_i32
            } else {
                builder.ins().uextend(state.ptr_ty, key_i32)
            };
            let val_tag_info = val_v.map(|vv| {
                let val_tag_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                let val_masked = builder.ins().band(vv, val_tag_mask);
                let val_is_int = builder.ins().icmp_imm_s(IntCC::Equal, val_masked, TAG_INT);
                (vv, val_masked, val_is_int)
            });

            let mut int_chk_blk = if !enabled_int_tas.is_empty() {
                Some(builder.create_block())
            } else {
                None
            };
            let first_int_chk = int_chk_blk;

            if emit_f32 || emit_f64 {
                let ta_float_blk = builder.create_block();
                let else_blk = first_int_chk.unwrap_or(slow_block);
                let (is_f32_opt, is_float) = if emit_f32 && emit_f64 {
                    let tag_f32 = builder
                        .ins()
                        .iconst(types::I32, i64::from(FAST_META_TA_F32));
                    let tag_f64 = builder
                        .ins()
                        .iconst(types::I32, i64::from(FAST_META_TA_F64));
                    let is_f32 = builder.ins().icmp(IntCC::Equal, ta_tag, tag_f32);
                    let is_f64 = builder.ins().icmp(IntCC::Equal, ta_tag, tag_f64);
                    (Some(is_f32), builder.ins().bor(is_f32, is_f64))
                } else if emit_f32 {
                    let tag_f32 = builder
                        .ins()
                        .iconst(types::I32, i64::from(FAST_META_TA_F32));
                    (None, builder.ins().icmp(IntCC::Equal, ta_tag, tag_f32))
                } else {
                    let tag_f64 = builder
                        .ins()
                        .iconst(types::I32, i64::from(FAST_META_TA_F64));
                    (None, builder.ins().icmp(IntCC::Equal, ta_tag, tag_f64))
                };
                builder
                    .ins()
                    .brif(is_float, ta_float_blk, &[], else_blk, &[]);

                // Share one is_number + F64 unbox path for F32/F64.
                builder.switch_to_block(ta_float_blk);
                if let Some((tag, pv, lv)) = set_cache_vars
                    && (tag == FAST_META_TA_F32 || tag == FAST_META_TA_F64)
                {
                    builder.def_var(pv, ta_data_ptr);
                    builder.def_var(lv, ta_len);
                }
                let unboxed_f64 = if let Some(fv) = state
                    .active_f64_var(val)
                    .map(|v| builder.use_var(v))
                    .or_else(|| state.get_local_f64(val))
                {
                    fv
                } else {
                    let i_blk = builder.create_block();
                    let not_i_blk = builder.create_block();
                    let f_blk = builder.create_block();
                    let float_join = builder.create_block();
                    let _ = builder.append_block_param(float_join, types::F64);
                    let (val_v, val_masked, val_is_int) = val_tag_info?;
                    builder.ins().brif(val_is_int, i_blk, &[], not_i_blk, &[]);
                    builder.switch_to_block(i_blk);
                    let low = builder.ins().ireduce(types::I32, val_v);
                    let fi = builder.ins().fcvt_from_sint(types::F64, low);
                    builder
                        .ins()
                        .jump(float_join, &[cranelift_codegen::ir::BlockArg::Value(fi)]);
                    builder.switch_to_block(not_i_blk);
                    let is_non_num = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThanOrEqual,
                        val_masked,
                        TAG_INT,
                    );
                    builder.ins().brif(is_non_num, slow_block, &[], f_blk, &[]);
                    builder.switch_to_block(f_blk);
                    let ff = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), val_v);
                    builder
                        .ins()
                        .jump(float_join, &[cranelift_codegen::ir::BlockArg::Value(ff)]);
                    builder.switch_to_block(float_join);
                    builder.block_params(float_join)[0]
                };

                if let Some(is_f32) = is_f32_opt {
                    let ta_f32_store = builder.create_block();
                    let ta_f64_store = builder.create_block();
                    builder
                        .ins()
                        .brif(is_f32, ta_f32_store, &[], ta_f64_store, &[]);

                    builder.switch_to_block(ta_f32_store);
                    let f32_val = builder.ins().fdemote(types::F32, unboxed_f64);
                    let off_4 = builder.ins().ishl_imm_s(ta_key_ptr, 2);
                    let ptr_f32 = builder.ins().iadd(ta_data_ptr, off_4);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), f32_val, ptr_f32, 0);
                    builder.ins().jump(done_block, &[]);

                    builder.switch_to_block(ta_f64_store);
                    let off_8 = builder.ins().ishl_imm_s(ta_key_ptr, 3);
                    let ptr_f64 = builder.ins().iadd(ta_data_ptr, off_8);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), unboxed_f64, ptr_f64, 0);
                    builder.ins().jump(done_block, &[]);
                } else if emit_f32 {
                    let f32_val = builder.ins().fdemote(types::F32, unboxed_f64);
                    let off_4 = builder.ins().ishl_imm_s(ta_key_ptr, 2);
                    let ptr_f32 = builder.ins().iadd(ta_data_ptr, off_4);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), f32_val, ptr_f32, 0);
                    builder.ins().jump(done_block, &[]);
                } else {
                    let off_8 = builder.ins().ishl_imm_s(ta_key_ptr, 3);
                    let ptr_f64 = builder.ins().iadd(ta_data_ptr, off_8);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), unboxed_f64, ptr_f64, 0);
                    builder.ins().jump(done_block, &[]);
                }
            } else if let Some(chk) = first_int_chk {
                builder.ins().jump(chk, &[]);
            }

            for (idx, desc) in enabled_int_tas.iter().copied().enumerate() {
                let (val_v, val_masked, val_is_int) = val_tag_info?;
                if let Some(chk) = int_chk_blk.take() {
                    builder.switch_to_block(chk);
                }
                let hit_blk = builder.create_block();
                let else_blk = if idx + 1 < enabled_int_tas.len() {
                    let b = builder.create_block();
                    int_chk_blk = Some(b);
                    b
                } else {
                    slow_block
                };
                let tag_c = builder.ins().iconst(types::I32, i64::from(desc.tag));
                let is_match = builder.ins().icmp(IntCC::Equal, ta_tag, tag_c);
                builder.ins().brif(is_match, hit_blk, &[], else_blk, &[]);

                builder.switch_to_block(hit_blk);
                if let Some((ctag, pv, lv)) = set_cache_vars
                    && ctag == desc.tag
                {
                    builder.def_var(pv, ta_data_ptr);
                    builder.def_var(lv, ta_len);
                }
                emit_ta_store_boxed_int(
                    builder,
                    desc,
                    ta_data_ptr,
                    ta_key_ptr,
                    val_v,
                    val_masked,
                    val_is_int,
                    done_block,
                    slow_block,
                );
            }
        }
    }

    builder.switch_to_block(slow_block);
    let val_v = match val_v {
        Some(v) => v,
        None => state.read_reg(builder, val, pc)?,
    };
    if true {
        let mega_miss_blk = builder.create_block();
        builder.set_cold_block(mega_miss_blk);
        let forbidden = crate::gc::header::CellFlags::DICT_MODE
            .with(crate::gc::header::CellFlags::FROZEN)
            .with(crate::gc::header::CellFlags::IS_PROTOTYPE)
            .with(crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE)
            .bits();
        let (obj_cell, obj_hdr, obj_shape) =
            emit_arena_object_hdr(builder, state, obj_v, mega_miss_blk, forbidden);
        let (_key_cell, key_hdr) =
            emit_arena_kind_hdr(builder, state, key_v, STRING_HANDLE_PREFIX, mega_miss_blk);
        let atom_plus_one = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), key_hdr, 8);
        emit_mega_prop_set(
            builder,
            state,
            obj_v,
            obj_cell,
            obj_hdr,
            obj_shape,
            atom_plus_one,
            val_v,
            mega_miss_blk,
            done_block,
        );
        builder.switch_to_block(mega_miss_blk);
    }
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, set_index));
    let _ = builder.ins().call_indirect(
        state.sigs.set_index,
        fn_ptr,
        &[state.ctx_ptr, obj_v, key_v, val_v],
    );
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    builder.ins().jump(done_block, &[]);

    builder.switch_to_block(done_block);
    if let Some((ta_tag, ptr_var, len_var)) = set_cache_vars {
        let mut cache = state.local_ta_cache.borrow_mut();
        cache.retain(|e| e.reg != obj);
        cache.push(LocalTaEntry {
            reg: obj,
            ta_tag,
            ptr_var,
            len_var,
            writable: true,
            checked_min_len: 0,
        });
    }
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_string_slice_length(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    this_reg: u16,
    callee: u16,
    base: u16,
    call_ic_idx: u16,
    len_dst: u16,
    name_idx: u16,
    ic_idx: u16,
) -> Option<bool> {
    let callee_v = state.read_reg(builder, callee, pc)?;
    let this_v = state.read_reg(builder, this_reg, pc)?;
    let arg0_v = state.read_reg(builder, base, pc)?;
    let arg1_v = state.read_reg(builder, base + 1, pc)?;

    let fast_meta_blk = builder.create_block();
    let fast_calc_blk = builder.create_block();
    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();

    // Guard callee == ctx.builtin_fn_bits[BuiltinId::StringSlice] && != 0.
    let b_off = (offset_of!(JitContext, builtin_fn_bits)
        + crate::ic::BuiltinId::StringSlice.index() * 8) as i32;
    let expected_bits =
        builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
    let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
    let callee_eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
    let callee_ok = builder.ins().band(nonzero, callee_eq);

    // Guard both slice indices are TAG_INT Smis.
    let s0 = state.is_int(builder, arg0_v);
    let s1 = state.is_int(builder, arg1_v);
    let smis_ok = builder.ins().band(s0, s1);
    let pre_ok = builder.ins().band(callee_ok, smis_ok);
    builder
        .ins()
        .brif(pre_ok, fast_meta_blk, &[], slow_blk, &[]);

    // Guard arena_base != 0, this is a String handle, and len <= i32::MAX.
    builder.switch_to_block(fast_meta_blk);
    let (_str_off, str_hdr) =
        emit_arena_kind_hdr(builder, state, this_v, STRING_HANDLE_PREFIX, slow_blk);
    let len_u32 = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
    let max_i32 = builder.ins().iconst(types::I32, i64::from(i32::MAX));
    let len_fits_i32 = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, len_u32, max_i32);
    builder
        .ins()
        .brif(len_fits_i32, fast_calc_blk, &[], slow_blk, &[]);

    // Fast path: compute clamped UTF-16 slice length in i64 (overflow-free), no C call.
    builder.switch_to_block(fast_calc_blk);
    let len64 = builder.ins().uextend(types::I64, len_u32);
    let start_i32 = builder.ins().ireduce(types::I32, arg0_v);
    let end_i32 = builder.ins().ireduce(types::I32, arg1_v);
    let start64 = builder.ins().sextend(types::I64, start_i32);
    let end64 = builder.ins().sextend(types::I64, end_i32);
    let zero64 = builder.ins().iconst(types::I64, 0);

    let s_neg_raw = builder.ins().iadd(len64, start64);
    let s_neg = builder.ins().smax(s_neg_raw, zero64);
    let s_pos = builder.ins().smin(start64, len64);
    let s_is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, start64, 0);
    let s_clamped = builder.ins().select(s_is_neg, s_neg, s_pos);

    let e_neg_raw = builder.ins().iadd(len64, end64);
    let e_neg = builder.ins().smax(e_neg_raw, zero64);
    let e_pos = builder.ins().smin(end64, len64);
    let e_is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, end64, 0);
    let e_clamped = builder.ins().select(e_is_neg, e_neg, e_pos);

    let diff64 = builder.ins().isub(e_clamped, s_clamped);
    let res64 = builder.ins().smax(diff64, zero64);
    let res32 = builder.ins().ireduce(types::I32, res64);
    let res_ext = builder.ins().uextend(types::I64, res32);
    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
    let boxed_len = builder.ins().bor(res_ext, tag_int);
    builder.def_var(state.tmp_i64, boxed_len);
    builder.ins().jump(done_blk, &[]);

    // Slow fallback: execute normal CallMethod(pc) then JitHelpers::get_prop(pc + 1).
    builder.switch_to_block(slow_blk);
    let args_ptr = {
        let slot = state.args_slot?;
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        builder.ins().store(MemFlagsData::trusted(), arg0_v, ptr, 0);
        builder.ins().store(MemFlagsData::trusted(), arg1_v, ptr, 8);
        ptr
    };
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let call_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
    let argc_v = builder.ins().iconst(types::I32, i64::from(2u16));
    let call_ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
    let call_inst = builder.ins().call_indirect(
        state.sigs.call,
        call_fn,
        &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, call_ic_v],
    );
    let sliced_val = *builder.inst_results(call_inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);

    // Get `.length` on the returned value via JitHelpers::get_prop.
    state.write_reg(builder, dst, sliced_val, pc + 1)?;
    state.emit_flush_regs(builder, state.live_mask(pc + 1));
    state.flush_fuel(builder);
    let prop_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let prop_inst = builder.ins().call_indirect(
        state.sigs.get_prop,
        prop_fn,
        &[state.ctx_ptr, sliced_val, name_v, ic_v],
    );
    let slow_len = *builder.inst_results(prop_inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error(builder, pc + 2);
    state.reload_fast_meta(builder);
    builder.def_var(state.tmp_i64, slow_len);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let merged_val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, len_dst, merged_val, pc + 2)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_string_char_at_char_code_at(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    this_reg: u16,
    callee: u16,
    base: u16,
    call_ic_idx: u16,
    cc_callee: u16,
    name_idx: u16,
    ic_idx: u16,
    cc_arg: u16,
    cc_dst: u16,
    cc_call_ic_idx: u16,
) -> Option<bool> {
    let callee_v = state.read_reg(builder, callee, pc)?;
    let this_v = state.read_reg(builder, this_reg, pc)?;
    let arg0_v = state.read_reg(builder, base, pc)?;

    let check_meta_blk = builder.create_block();
    let fast_load_blk = builder.create_block();
    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();

    // Guard `String.prototype` validity cell (so String.prototype.charCodeAt isn't patched).
    let epoch_ok = if let Some(sp_guard) = state.string_proto_guard {
        let ver_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, string_proto_ver_ptr) as i32,
        );
        let want_ver_ptr = builder
            .ins()
            .iconst(state.ptr_ty, sp_guard.version_ptr() as usize as i64);
        let ptr_ok = builder.ins().icmp(IntCC::Equal, ver_ptr, want_ver_ptr);
        let cur_ver = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
        state.record_validity_cell(sp_guard);
        let ver_eq = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, cur_ver, sp_guard.version as i64);
        builder.ins().band(ptr_ok, ver_eq)
    } else {
        builder.ins().iconst(types::I8, 0)
    };

    // Guard callee == ctx.builtin_fn_bits[BuiltinId::StringCharAt] && != 0.
    let b_off = (offset_of!(JitContext, builtin_fn_bits)
        + crate::ic::BuiltinId::StringCharAt.index() * 8) as i32;
    let expected_bits =
        builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
    let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
    let callee_eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
    let callee_ok = builder.ins().band(nonzero, callee_eq);

    let is_smi = state.is_int(builder, arg0_v);
    let pre_ok = builder.ins().band(epoch_ok, callee_ok);
    let pre_ok = builder.ins().band(pre_ok, is_smi);
    builder
        .ins()
        .brif(pre_ok, check_meta_blk, &[], slow_blk, &[]);

    // Guard arena_base != 0, String handle, STR_FLAG_ASCII, flat data_ptr != 0, 0 <= idx < len.
    builder.switch_to_block(check_meta_blk);
    let (_str_off, str_hdr) =
        emit_arena_kind_hdr(builder, state, this_v, STRING_HANDLE_PREFIX, slow_blk);
    let flags = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), str_hdr, 7);
    let ascii_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_ASCII.bits()));
    let is_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
    let packed_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_PACKED_ASCII.bits()));
    let is_packed = builder.ins().icmp_imm_s(IntCC::NotEqual, packed_bit, 0);
    let raw_data_ptr = builder
        .ins()
        .load(state.ptr_ty, MemFlagsData::trusted(), str_hdr, 24);
    let inline_data_ptr = builder.ins().iadd_imm_s(str_hdr, 24);
    let data_ptr = builder
        .ins()
        .select(is_packed, inline_data_ptr, raw_data_ptr);
    let has_ptr = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
    let len_u32 = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
    let idx_i32 = builder.ins().ireduce(types::I32, arg0_v);
    let idx_nonneg = builder
        .ins()
        .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx_i32, 0);
    let idx_lt_len = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, idx_i32, len_u32);
    let meta_ok = builder.ins().band(is_ascii, has_ptr);
    let meta_ok = builder.ins().band(meta_ok, idx_nonneg);
    let meta_ok = builder.ins().band(meta_ok, idx_lt_len);
    builder
        .ins()
        .brif(meta_ok, fast_load_blk, &[], slow_blk, &[]);

    // Fast path: load single ASCII byte directly as TAG_INT | byte.
    builder.switch_to_block(fast_load_blk);
    let idx_ext = builder.ins().uextend(types::I64, idx_i32);
    let byte_ptr = builder.ins().iadd(data_ptr, idx_ext);
    let byte = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), byte_ptr, 0);
    let byte_u64 = builder.ins().uextend(types::I64, byte);
    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
    let boxed_byte = builder.ins().bor(byte_u64, tag_int);
    builder.def_var(state.tmp_i64, boxed_byte);
    builder.ins().jump(done_blk, &[]);

    // Slow fallback: execute charAt(pc), GetPropIc("charCodeAt")(pc+1), LoadSmi 0(pc+2), CallMethod(pc+3).
    builder.switch_to_block(slow_blk);
    let slot = state.args_slot?;
    let args_ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
    builder
        .ins()
        .store(MemFlagsData::trusted(), arg0_v, args_ptr, 0);
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let call_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
    let argc_v = builder.ins().iconst(types::I32, 1);
    let call_ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
    let call_inst = builder.ins().call_indirect(
        state.sigs.call,
        call_fn,
        &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, call_ic_v],
    );
    let ch_val = *builder.inst_results(call_inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);

    state.write_reg(builder, dst, ch_val, pc + 1)?;
    state.emit_flush_regs(builder, state.live_mask(pc + 1));
    state.flush_fuel(builder);
    let prop_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, get_prop));
    let name_v = builder.ins().iconst(types::I32, i64::from(name_idx));
    let ic_v = builder.ins().iconst(types::I32, i64::from(ic_idx));
    let prop_inst = builder.ins().call_indirect(
        state.sigs.get_prop,
        prop_fn,
        &[state.ctx_ptr, ch_val, name_v, ic_v],
    );
    let cc_callee_v = *builder.inst_results(prop_inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error(builder, pc + 2);
    state.reload_fast_meta(builder);

    let zero_smi = builder.ins().iconst(types::I64, TAG_INT);
    state.write_reg(builder, cc_callee, cc_callee_v, pc + 2)?;
    state.write_reg(builder, cc_arg, zero_smi, pc + 3)?;
    builder
        .ins()
        .store(MemFlagsData::trusted(), zero_smi, args_ptr, 0);
    state.emit_flush_regs(builder, state.live_mask(pc + 3));
    state.flush_fuel(builder);
    let cc_call_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
    let cc_call_ic_v = builder.ins().iconst(types::I32, i64::from(cc_call_ic_idx));
    let cc_call_inst = builder.ins().call_indirect(
        state.sigs.call,
        cc_call_fn,
        &[
            state.ctx_ptr,
            cc_callee_v,
            ch_val,
            args_ptr,
            argc_v,
            cc_call_ic_v,
        ],
    );
    let slow_cc = *builder.inst_results(cc_call_inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error(builder, pc + 4);
    state.reload_fast_meta(builder);
    builder.def_var(state.tmp_i64, slow_cc);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let merged_val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, cc_dst, merged_val, pc + 4)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    this_reg: Option<u16>,
    callee: u16,
    base: u16,
    argc: u16,
    call_ic_idx: u16,
) -> Option<bool> {
    let expected_builtin_id =
        state
            .proto
            .call_ics
            .get(call_ic_idx as usize)
            .and_then(|ic| match ic.target {
                crate::ic::CallTarget::NativeBuiltin { id } => Some(id),
                _ => None,
            });

    // Direct unboxed f64 fast paths for Math.{abs,sqrt,min,max} (no boxing/unboxing).
    if let Some(builtin_id) = expected_builtin_id {
        let is_unboxed_math = match (builtin_id, argc) {
            (crate::ic::BuiltinId::MathAbs | crate::ic::BuiltinId::MathSqrt, 1) => {
                state.active_f64_var(base).is_some() && state.active_f64_var(dst).is_some()
            }
            (crate::ic::BuiltinId::MathMin | crate::ic::BuiltinId::MathMax, 2) => {
                state.active_f64_var(base).is_some()
                    && state.active_f64_var(base + 1).is_some()
                    && state.active_f64_var(dst).is_some()
            }
            _ => false,
        };
        if is_unboxed_math && let Some(dst_f64) = state.active_f64_var(dst) {
            let callee_v = state.read_reg(builder, callee, pc)?;
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let fast_blk = builder.create_block();
            let done_blk = builder.create_block();

            // 1-instruction callee guard: `callee_v == ctx.builtin_fn_bits[id.index()] && != 0`.
            let b_off = (offset_of!(JitContext, builtin_fn_bits) + builtin_id.index() * 8) as i32;
            let expected_bits =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
            let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
            let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
            let callee_ok = builder.ins().band(nonzero, eq);
            builder.ins().brif(callee_ok, fast_blk, &[], slow_blk, &[]);

            builder.switch_to_block(fast_blk);
            match (builtin_id, argc) {
                (crate::ic::BuiltinId::MathAbs, 1) => {
                    if let Some(arg0_f64) = state.active_f64_var(base) {
                        let x = builder.use_var(arg0_f64);
                        let y = builder.ins().fabs(x);
                        builder.def_var(dst_f64, y);
                        builder.ins().jump(done_blk, &[]);
                    }
                }
                (crate::ic::BuiltinId::MathSqrt, 1) => {
                    if let Some(arg0_f64) = state.active_f64_var(base) {
                        let x = builder.use_var(arg0_f64);
                        let y = builder.ins().sqrt(x);
                        builder.def_var(dst_f64, y);
                        builder.ins().jump(done_blk, &[]);
                    }
                }
                (crate::ic::BuiltinId::MathMin | crate::ic::BuiltinId::MathMax, 2) => {
                    if let (Some(a_f64), Some(b_f64)) =
                        (state.active_f64_var(base), state.active_f64_var(base + 1))
                    {
                        let is_min = builtin_id == crate::ic::BuiltinId::MathMin;
                        let fa = builder.use_var(a_f64);
                        let fb = builder.use_var(b_f64);

                        let is_unord = builder.ins().fcmp(FloatCC::Unordered, fa, fb);
                        let nan_blk = builder.create_block();
                        let ord_blk = builder.create_block();
                        builder.ins().brif(is_unord, nan_blk, &[], ord_blk, &[]);

                        builder.switch_to_block(nan_blk);
                        let nan_f = builder.ins().f64const(f64::NAN);
                        builder.def_var(dst_f64, nan_f);
                        builder.ins().jump(done_blk, &[]);

                        builder.switch_to_block(ord_blk);
                        let is_eq = builder.ins().fcmp(FloatCC::Equal, fa, fb);
                        let eq_blk = builder.create_block();
                        let neq_blk = builder.create_block();
                        builder.ins().brif(is_eq, eq_blk, &[], neq_blk, &[]);

                        builder.switch_to_block(eq_blk);
                        let bits_a = builder.ins().bitcast(types::I64, MemFlagsData::new(), fa);
                        let bits_b = builder.ins().bitcast(types::I64, MemFlagsData::new(), fb);
                        let eq_bits = if is_min {
                            builder.ins().bor(bits_a, bits_b)
                        } else {
                            builder.ins().band(bits_a, bits_b)
                        };
                        let eq_f = builder
                            .ins()
                            .bitcast(types::F64, MemFlagsData::new(), eq_bits);
                        builder.def_var(dst_f64, eq_f);
                        builder.ins().jump(done_blk, &[]);

                        builder.switch_to_block(neq_blk);
                        let fcc = if is_min {
                            FloatCC::LessThan
                        } else {
                            FloatCC::GreaterThan
                        };
                        let fcond = builder.ins().fcmp(fcc, fa, fb);
                        let res_f = builder.ins().select(fcond, fa, fb);
                        builder.def_var(dst_f64, res_f);
                        builder.ins().jump(done_blk, &[]);
                    }
                }
                _ => {}
            }

            builder.switch_to_block(slow_blk);
            let this_v = match this_reg {
                Some(tr) => state.read_reg(builder, tr, pc)?,
                None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
            };
            let args_ptr = if argc > 0 {
                let slot = state.args_slot?;
                let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
                for i in 0..argc {
                    let arg_v = state.read_reg(builder, base + i, pc)?;
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        arg_v,
                        ptr,
                        (i as usize * 8) as i32,
                    );
                }
                ptr
            } else {
                builder.ins().iconst(state.ptr_ty, 0)
            };
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
            let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
            let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
            let call_inst = builder.ins().call_indirect(
                state.sigs.call,
                fn_ptr,
                &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
            );
            let slow_ret = *builder.inst_results(call_inst).first()?;
            state.reload_fuel(builder);
            state.reload_fast_meta(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            state.write_reg(builder, dst, slow_ret, pc + 1)?;
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            return Some(false);
        }
    }

    let callee_v = state.read_reg(builder, callee, pc)?;
    let this_v = match this_reg {
        Some(tr) => state.read_reg(builder, tr, pc)?,
        None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
    };
    let mut arg_vals = Vec::with_capacity(argc as usize);
    for i in 0..argc {
        arg_vals.push(state.read_reg(builder, base + i, pc)?);
    }

    // Inline fast path for `obj.hasOwnProperty(key)` and
    // `Object.prototype.hasOwnProperty.call(obj, key)` via `MegaPropCache`.
    if expected_builtin_id.is_none() && this_reg.is_some() && matches!(argc, 1 | 2) {
        let look_start = (pc as usize).saturating_sub(8);
        let prev_prop_name = state.proto.code[look_start..pc as usize]
            .iter()
            .rev()
            .find_map(|op| match *op {
                OpCode::GetPropIc {
                    dst: prop_dst,
                    name_idx,
                    ..
                } if prop_dst == callee => match state.proto.constants.get(name_idx as usize) {
                    Some(Constant::String(s)) => Some(s.as_ref()),
                    _ => None,
                },
                _ => None,
            });
        let is_direct = argc == 1 && prev_prop_name == Some("hasOwnProperty");
        let is_call = argc == 2 && prev_prop_name == Some("call");
        if is_direct || is_call {
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let probe_blk = builder.create_block();
            let hit_blk = builder.create_block();
            let hit_val = builder.append_block_param(hit_blk, types::I64);
            let done_blk = builder.create_block();

            let expected_ho = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, obj_has_own_prop_bits) as i32,
            );
            let ho_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_ho, 0);
            let guard_ok = if is_direct {
                let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_ho);
                builder.ins().band(ho_nz, eq)
            } else {
                let expected_call = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, fn_call_bits) as i32,
                );
                let call_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_call, 0);
                let eq_call = builder.ins().icmp(IntCC::Equal, callee_v, expected_call);
                let eq_ho = builder.ins().icmp(IntCC::Equal, this_v, expected_ho);
                let ok = builder.ins().band(ho_nz, eq_ho);
                let ok = builder.ins().band(ok, call_nz);
                builder.ins().band(ok, eq_call)
            };
            builder.ins().brif(guard_ok, probe_blk, &[], slow_blk, &[]);

            builder.switch_to_block(probe_blk);
            let (target_v, key_v) = if is_direct {
                (this_v, arg_vals[0])
            } else {
                (arg_vals[0], arg_vals[1])
            };
            emit_mega_has_own_prop(builder, state, target_v, key_v, slow_blk, hit_blk);

            builder.switch_to_block(hit_blk);
            state.write_reg(builder, dst, hit_val, pc + 1)?;
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(slow_blk);
            let args_ptr = {
                let slot = state.args_slot?;
                let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
                for (i, arg_v) in arg_vals.iter().copied().enumerate() {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
                }
                ptr
            };
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
            let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
            let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
            let call_inst = builder.ins().call_indirect(
                state.sigs.call,
                fn_ptr,
                &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
            );
            let slow_ret = *builder.inst_results(call_inst).first()?;
            state.reload_fuel(builder);
            state.reload_fast_meta(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            state.write_reg(builder, dst, slow_ret, pc + 1)?;
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            return Some(false);
        }
    }

    if let Some(builtin_id) = expected_builtin_id {
        use crate::ic::BuiltinId;
        let is_direct_helper = matches!(
            (builtin_id, argc),
            (BuiltinId::MapGet, 1)
                | (BuiltinId::MapSet, 2)
                | (BuiltinId::ArrayJoin, 0 | 1)
                | (BuiltinId::ArraySlice, 0..=2)
                | (BuiltinId::StringIndexOf, 1)
                | (BuiltinId::StringSlice, 1)
                | (BuiltinId::StringSplit, 1)
                | (BuiltinId::ObjectHasOwnProperty, 1)
                if this_reg.is_some()
        ) || matches!(
            (builtin_id, argc),
            (BuiltinId::ParseInt, 1 | 2)
                | (BuiltinId::ArrayIsArray, 1)
                | (BuiltinId::StringCtor, 1)
        );
        if is_direct_helper {
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let fast_blk = builder.create_block();
            let done_blk = builder.create_block();

            // Guard: `callee_v == ctx.builtin_fn_bits[id.index()] && expected_bits != 0`.
            let b_off = (offset_of!(JitContext, builtin_fn_bits) + builtin_id.index() * 8) as i32;
            let expected_bits =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
            let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
            let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
            let callee_ok = builder.ins().band(nonzero, eq);
            builder.ins().brif(callee_ok, fast_blk, &[], slow_blk, &[]);

            builder.switch_to_block(fast_blk);
            let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            let call_ret = match (builtin_id, argc) {
                (BuiltinId::ArrayIsArray, 1) => {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let is_arr =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                    let arr_blk = builder.create_block();
                    let not_arr_blk = builder.create_block();
                    let proxy_blk = builder.create_block();
                    builder.set_cold_block(proxy_blk);
                    let false_blk = builder.create_block();

                    builder.ins().brif(is_arr, arr_blk, &[], not_arr_blk, &[]);
                    builder.switch_to_block(arr_blk);
                    let true_v = builder.ins().iconst(types::I64, TAG_BOOL | 1);
                    builder.def_var(state.tmp_i64, true_v);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(not_arr_blk);
                    let is_proxy =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, PROXY_HANDLE_PREFIX);
                    builder.ins().brif(is_proxy, proxy_blk, &[], false_blk, &[]);

                    builder.switch_to_block(false_blk);
                    let false_v = builder.ins().iconst(types::I64, TAG_BOOL);
                    builder.def_var(state.tmp_i64, false_v);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(proxy_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    state.flush_fuel(builder);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, array_is_array));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.typeof_val,
                        fn_ptr,
                        &[state.ctx_ptr, arg0_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    state.reload_fuel(builder);
                    state.reload_fast_meta(builder);
                    state.check_helper_error_flushed(builder, pc + 1);
                    ret
                }
                (BuiltinId::StringCtor, 1) => {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let is_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                    let str_blk = builder.create_block();
                    let not_str_blk = builder.create_block();
                    let smi_blk = builder.create_block();
                    let other_blk = builder.create_block();
                    let merge_blk = builder.create_block();
                    let merged_ret = builder.append_block_param(merge_blk, types::I64);

                    builder.ins().brif(is_str, str_blk, &[], not_str_blk, &[]);
                    builder.switch_to_block(str_blk);
                    builder.def_var(state.tmp_i64, arg0_v);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(not_str_blk);
                    let is_smi = state.is_int(builder, arg0_v);
                    builder.ins().brif(is_smi, smi_blk, &[], other_blk, &[]);

                    builder.switch_to_block(smi_blk);
                    let arg0_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let small_int_tbl_ptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, small_int_strs_ptr) as i32,
                    );
                    let has_tbl = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, small_int_tbl_ptr, 0);
                    let in_range = builder.ins().icmp_imm_s(
                        IntCC::UnsignedLessThan,
                        arg0_i32,
                        crate::vm::SMALL_INT_STR_CACHE_LEN as i64,
                    );
                    let cache_ok = builder.ins().band(has_tbl, in_range);
                    let smi_hit_blk = builder.create_block();
                    let smi_miss_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(cache_ok, smi_hit_blk, &[], smi_miss_blk, &[]);

                    builder.switch_to_block(smi_hit_blk);
                    let idx_ext = if state.ptr_ty == types::I32 {
                        arg0_i32
                    } else {
                        builder.ins().uextend(state.ptr_ty, arg0_i32)
                    };
                    let off = builder.ins().ishl_imm_s(idx_ext, 3);
                    let entry_ptr = builder.ins().iadd(small_int_tbl_ptr, off);
                    let cached_bits =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), entry_ptr, 0);
                    builder
                        .ins()
                        .jump(merge_blk, &[BlockArg::Value(cached_bits)]);

                    builder.switch_to_block(smi_miss_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    state.flush_fuel(builder);
                    let smi_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, i32_to_str));
                    let smi_call = builder.ins().call_indirect(
                        state.sigs.i32_to_str,
                        smi_fn,
                        &[state.ctx_ptr, arg0_i32],
                    );
                    let smi_ret = *builder.inst_results(smi_call).first()?;
                    state.reload_fuel(builder);
                    state.reload_fast_meta(builder);
                    state.check_helper_error_flushed(builder, pc + 1);
                    builder.ins().jump(merge_blk, &[BlockArg::Value(smi_ret)]);

                    builder.switch_to_block(other_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    state.flush_fuel(builder);
                    let other_fn =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, string_ctor_1));
                    let other_call = builder.ins().call_indirect(
                        state.sigs.typeof_val,
                        other_fn,
                        &[state.ctx_ptr, arg0_v],
                    );
                    let other_ret = *builder.inst_results(other_call).first()?;
                    state.reload_fuel(builder);
                    state.reload_fast_meta(builder);
                    state.check_helper_error_flushed(builder, pc + 1);
                    builder.ins().jump(merge_blk, &[BlockArg::Value(other_ret)]);

                    builder.switch_to_block(merge_blk);
                    merged_ret
                }
                _ => {
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    state.flush_fuel(builder);
                    let ret = match (builtin_id, argc) {
                        (BuiltinId::MapGet, 1) => {
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, map_get));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::MapSet, 2) => {
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, map_set));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.string_replace,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0], arg_vals[1]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::ArrayJoin, 0 | 1) => {
                            let sep_v = if argc == 1 { arg_vals[0] } else { undef_v };
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, array_join));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, sep_v],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::ArraySlice, 0..=2) => {
                            let start_v = if argc >= 1 { arg_vals[0] } else { undef_v };
                            let end_v = if argc >= 2 { arg_vals[1] } else { undef_v };
                            let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, array_slice));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_slice,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, argc_v, start_v, end_v],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::StringIndexOf, 1) => {
                            let fn_ptr = state
                                .load_helper_fn(builder, offset_of!(JitHelpers, string_index_of));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::StringSlice, 1) => {
                            let fn_ptr = state
                                .load_helper_fn(builder, offset_of!(JitHelpers, string_slice_1));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::StringSplit, 1) => {
                            let fn_ptr = state
                                .load_helper_fn(builder, offset_of!(JitHelpers, string_split_1));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::ParseInt, 1 | 2) => {
                            let radix_v = if argc == 2 { arg_vals[1] } else { undef_v };
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, parse_int_2));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, arg_vals[0], radix_v],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        (BuiltinId::ObjectHasOwnProperty, 1) => {
                            let fn_ptr =
                                state.load_helper_fn(builder, offset_of!(JitHelpers, has_own_prop));
                            let call_inst = builder.ins().call_indirect(
                                state.sigs.array_push_one,
                                fn_ptr,
                                &[state.ctx_ptr, this_v, arg_vals[0]],
                            );
                            *builder.inst_results(call_inst).first()?
                        }
                        _ => return None,
                    };
                    state.reload_fuel(builder);
                    state.reload_fast_meta(builder);
                    state.check_helper_error_flushed(builder, pc + 1);
                    ret
                }
            };
            builder.def_var(state.tmp_i64, call_ret);
            builder.ins().jump(done_blk, &[]);

            // Slow path (only reached when callee_v != expected builtin function bits).
            builder.switch_to_block(slow_blk);
            let args_ptr = if argc > 0 {
                let slot = state.args_slot?;
                let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
                for (i, &arg_v) in arg_vals.iter().enumerate() {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
                }
                ptr
            } else {
                builder.ins().iconst(state.ptr_ty, 0)
            };
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
            let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
            let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
            let call_inst = builder.ins().call_indirect(
                state.sigs.call,
                fn_ptr,
                &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
            );
            let slow_ret = *builder.inst_results(call_inst).first()?;
            state.reload_fuel(builder);
            state.reload_fast_meta(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            builder.def_var(state.tmp_i64, slow_ret);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            let final_ret = builder.use_var(state.tmp_i64);
            state.write_reg(builder, dst, final_ret, pc + 1)?;
            return Some(false);
        }

        // Compiled Tier-2 Array callback loops (forEach, map, filter, reduce, some, find).
        let is_arr_cb_loop = state.optimize
            && this_reg.is_some()
            && matches!(
                (builtin_id, argc),
                (
                    BuiltinId::ArrayForEach
                        | BuiltinId::ArrayMap
                        | BuiltinId::ArrayFilter
                        | BuiltinId::ArraySome
                        | BuiltinId::ArrayFind,
                    1
                ) | (BuiltinId::ArrayReduce, 1 | 2)
            );
        if is_arr_cb_loop && let Some(this_r) = this_reg {
            let cb_r = base;
            let needs_state_root = matches!(
                builtin_id,
                BuiltinId::ArrayMap | BuiltinId::ArrayFilter | BuiltinId::ArrayReduce
            );
            let state_root_reg = if this_r == cb_r {
                None
            } else if !needs_state_root {
                Some(0)
            } else if dst != this_r && dst != cb_r {
                Some(dst)
            } else {
                let live = state.live_mask(pc);
                (0..state.proto.reg_count)
                    .find(|&r| r != this_r && r != cb_r && !live.contains(usize::from(r)))
            };
            if let Some(root_r) = state_root_reg {
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let guard_arr_blk = builder.create_block();
                let guard_hdr_blk = builder.create_block();
                let guard_cb_blk = builder.create_block();
                let init_blk = builder.create_block();
                let loop_hdr_blk = builder.create_block();
                let loop_body_blk = builder.create_block();
                let loop_have_elem_blk = builder.create_block();
                let loop_hole_blk = builder.create_block();
                let loop_invoke_blk = builder.create_block();
                let loop_after_cb_blk = builder.create_block();
                let loop_next_blk = builder.create_block();
                let loop_exit_blk = builder.create_block();
                let done_blk = builder.create_block();

                // 1. Guard callee == ctx.builtin_fn_bits[id.index()] && != 0.
                let b_off =
                    (offset_of!(JitContext, builtin_fn_bits) + builtin_id.index() * 8) as i32;
                let expected_bits =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
                let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
                let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
                let callee_ok = builder.ins().band(nonzero, eq);
                builder
                    .ins()
                    .brif(callee_ok, guard_arr_blk, &[], slow_blk, &[]);

                // 2. Guard array_species_ok(ctx, this_v) != 0 (checks ordinary Array,
                //    species/constructor intact, and Array.prototype has no indexed props).
                builder.switch_to_block(guard_arr_blk);
                let species_fn =
                    state.load_helper_fn(builder, offset_of!(JitHelpers, array_species_ok));
                let species_inst = builder.ins().call_indirect(
                    state.sigs.is_truthy,
                    species_fn,
                    &[state.ctx_ptr, this_v],
                );
                let species_ok = *builder.inst_results(species_inst).first()?;
                let sp_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, species_ok, 0);
                builder.ins().brif(sp_nz, guard_hdr_blk, &[], slow_blk, &[]);

                // 3. Guard this_v is dense FAST_META_ARRAY or FAST_META_INLINE_ARRAY with data_ptr != 0.
                builder.switch_to_block(guard_hdr_blk);
                let (_arr_off, arr_hdr_init) =
                    emit_arena_kind_hdr(builder, state, this_v, ARRAY_HANDLE_PREFIX, slow_blk);
                let (is_dense, init_data_ptr) =
                    emit_array_tag_and_data_ptr(builder, state, arr_hdr_init);
                let has_data = builder.ins().icmp_imm_s(IntCC::NotEqual, init_data_ptr, 0);
                let arr_ok = builder.ins().band(is_dense, has_data);
                builder.ins().brif(arr_ok, guard_cb_blk, &[], slow_blk, &[]);

                // 4. Guard cb_v is a JS function handle.
                builder.switch_to_block(guard_cb_blk);
                let cb_v_init = arg_vals[0];
                let cb_prefix = builder.ins().ushr_imm_u(cb_v_init, 32);
                let cb_is_fn =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, cb_prefix, FUNCTION_HANDLE_PREFIX);
                let init_len =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), arr_hdr_init, 12);
                builder.ins().brif(cb_is_fn, init_blk, &[], slow_blk, &[]);

                // 5. Initialize loop state and root values in GC-scanned reg_stack slots.
                builder.switch_to_block(init_blk);
                let idx_var = builder.declare_var(types::I32);
                let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
                let tag_int = builder.ins().iconst(types::I64, TAG_INT);
                let cb_args_slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    32,
                    3,
                ));

                // Flush caller regs once before any allocating helper or callback.
                state.emit_flush_regs(builder, state.live_mask(pc));
                state.flush_fuel(builder);
                let store_root = |builder: &mut FunctionBuilder<'_>, reg: u16, val: Value| {
                    let rptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, regs_ptr) as i32,
                    );
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), val, rptr, i32::from(reg) * 8);
                };
                let load_root = |builder: &mut FunctionBuilder<'_>, reg: u16| -> Value {
                    let rptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, regs_ptr) as i32,
                    );
                    builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        rptr,
                        i32::from(reg) * 8,
                    )
                };
                store_root(builder, this_r, this_v);
                store_root(builder, cb_r, cb_v_init);

                match builtin_id {
                    BuiltinId::ArrayMap => {
                        let new_arr_fn =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, array_new_dense));
                        let new_inst = builder.ins().call_indirect(
                            state.sigs.load_const_str,
                            new_arr_fn,
                            &[state.ctx_ptr, init_len],
                        );
                        let out_arr = *builder.inst_results(new_inst).first()?;
                        state.reload_fast_meta(builder);
                        state.check_helper_error_flushed(builder, pc + 1);
                        store_root(builder, root_r, out_arr);
                        let zero = builder.ins().iconst(types::I32, 0);
                        builder.def_var(idx_var, zero);
                        builder.ins().jump(loop_hdr_blk, &[]);
                    }
                    BuiltinId::ArrayFilter => {
                        let cap_max = builder.ins().iconst(types::I32, 64);
                        let cap_lt = builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThan, init_len, cap_max);
                        let cap = builder.ins().select(cap_lt, init_len, cap_max);
                        let new_arr_fn =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, array_new_dense));
                        let new_inst = builder.ins().call_indirect(
                            state.sigs.load_const_str,
                            new_arr_fn,
                            &[state.ctx_ptr, cap],
                        );
                        let out_arr = *builder.inst_results(new_inst).first()?;
                        state.reload_fast_meta(builder);
                        state.check_helper_error_flushed(builder, pc + 1);
                        store_root(builder, root_r, out_arr);
                        let zero = builder.ins().iconst(types::I32, 0);
                        builder.def_var(idx_var, zero);
                        builder.ins().jump(loop_hdr_blk, &[]);
                    }
                    BuiltinId::ArrayReduce => {
                        if argc == 2 {
                            store_root(builder, root_r, arg_vals[1]);
                            let zero = builder.ins().iconst(types::I32, 0);
                            builder.def_var(idx_var, zero);
                            builder.ins().jump(loop_hdr_blk, &[]);
                        } else {
                            let len_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, init_len, 0);
                            let non_empty_blk = builder.create_block();
                            builder
                                .ins()
                                .brif(len_nz, non_empty_blk, &[], slow_blk, &[]);
                            builder.switch_to_block(non_empty_blk);
                            let elem0 = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                init_data_ptr,
                                0,
                            );
                            let is_hole0 = builder.ins().icmp_imm_s(IntCC::Equal, elem0, TAG_EMPTY);
                            let ok0_blk = builder.create_block();
                            builder.ins().brif(is_hole0, slow_blk, &[], ok0_blk, &[]);
                            builder.switch_to_block(ok0_blk);
                            store_root(builder, root_r, elem0);
                            let one = builder.ins().iconst(types::I32, 1);
                            builder.def_var(idx_var, one);
                            builder.ins().jump(loop_hdr_blk, &[]);
                        }
                    }
                    _ => {
                        let zero = builder.ins().iconst(types::I32, 0);
                        builder.def_var(idx_var, zero);
                        builder.ins().jump(loop_hdr_blk, &[]);
                    }
                }

                // 6. Loop header: k < init_len?
                builder.switch_to_block(loop_hdr_blk);
                let k = builder.use_var(idx_var);
                let k_lt = builder.ins().icmp(IntCC::UnsignedLessThan, k, init_len);
                builder
                    .ins()
                    .brif(k_lt, loop_body_blk, &[], loop_exit_blk, &[]);

                // 7. Re-read array header on EVERY iteration (callback may mutate/resize/GC).
                builder.switch_to_block(loop_body_blk);
                let cur_arr = load_root(builder, this_r);
                let cur_cell_off = builder.ins().ireduce(types::I32, cur_arr);
                let cur_hdr = emit_arena_hdr(builder, state, cur_cell_off);
                let (cur_is_dense, cur_data_ptr) =
                    emit_array_tag_and_data_ptr(builder, state, cur_hdr);
                let cur_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), cur_hdr, 12);
                let in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, k, cur_len);
                let has_cur_ptr = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_data_ptr, 0);
                let can_read = builder.ins().band(cur_is_dense, in_bounds);
                let can_read = builder.ins().band(can_read, has_cur_ptr);
                builder
                    .ins()
                    .brif(can_read, loop_have_elem_blk, &[], loop_hole_blk, &[]);

                let elem_var = builder.declare_var(types::I64);
                builder.switch_to_block(loop_have_elem_blk);
                let k_u64 = builder.ins().uextend(types::I64, k);
                let elem_off = builder.ins().imul_imm_s(k_u64, 8);
                let elem_addr = builder.ins().iadd(cur_data_ptr, elem_off);
                let raw_elem =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), elem_addr, 0);
                let is_hole = builder.ins().icmp_imm_s(IntCC::Equal, raw_elem, TAG_EMPTY);
                let non_hole_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_hole, loop_hole_blk, &[], non_hole_blk, &[]);
                builder.switch_to_block(non_hole_blk);
                builder.def_var(elem_var, raw_elem);
                builder.ins().jump(loop_invoke_blk, &[]);

                // Hole handling: `find` passes `undefined` to callback; `map` pushes a hole;
                // others skip the element.
                builder.switch_to_block(loop_hole_blk);
                match builtin_id {
                    BuiltinId::ArrayFind => {
                        builder.def_var(elem_var, undef_v);
                        builder.ins().jump(loop_invoke_blk, &[]);
                    }
                    BuiltinId::ArrayMap => {
                        let out_arr = load_root(builder, root_r);
                        let push_fn =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, array_push_one));
                        let _ = builder.ins().call_indirect(
                            state.sigs.array_push_one,
                            push_fn,
                            &[state.ctx_ptr, out_arr, empty_v],
                        );
                        state.reload_fast_meta(builder);
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                    _ => {
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                }

                // 8. Invoke callback with `emit_direct_call_sequence_ext` (dynamic fn_ptr)
                //    and single-iteration `JitHelpers::call` fallback on guard miss.
                builder.switch_to_block(loop_invoke_blk);
                let elem_v = builder.use_var(elem_var);
                let cur_cb = load_root(builder, cb_r);
                let cur_this_arr = load_root(builder, this_r);
                let k_ext = builder.ins().uextend(types::I64, k);
                let k_smi = builder.ins().bor(tag_int, k_ext);
                let cb_args: Vec<Value> = if builtin_id == BuiltinId::ArrayReduce {
                    let cur_acc = load_root(builder, root_r);
                    vec![cur_acc, elem_v, k_smi, cur_this_arr]
                } else {
                    vec![elem_v, k_smi, cur_this_arr]
                };
                let cb_slow_blk = builder.create_block();
                builder.set_cold_block(cb_slow_blk);
                emit_direct_call_sequence_ext(
                    builder,
                    state,
                    pc,
                    cur_cb,
                    undef_v,
                    &cb_args,
                    None,
                    None,
                    false,
                    false,
                    false,
                    cb_slow_blk,
                    loop_after_cb_blk,
                )?;

                builder.switch_to_block(cb_slow_blk);
                let args_ptr = builder.ins().stack_addr(state.ptr_ty, cb_args_slot, 0);
                for (i, &av) in cb_args.iter().enumerate() {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), av, args_ptr, (i * 8) as i32);
                }
                let call_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
                let cb_argc_v = builder.ins().iconst(types::I32, cb_args.len() as i64);
                let zero_ic = builder.ins().iconst(types::I32, 0);
                let call_inst = builder.ins().call_indirect(
                    state.sigs.call,
                    call_fn,
                    &[state.ctx_ptr, cur_cb, undef_v, args_ptr, cb_argc_v, zero_ic],
                );
                let slow_cb_ret = *builder.inst_results(call_inst).first()?;
                state.reload_fuel(builder);
                state.reload_fast_meta(builder);
                state.check_helper_error_flushed(builder, pc + 1);
                builder.def_var(state.tmp_i64, slow_cb_ret);
                builder.ins().jump(loop_after_cb_blk, &[]);

                // 9. Handle callback return value.
                builder.switch_to_block(loop_after_cb_blk);
                let cb_ret = builder.use_var(state.tmp_i64);
                let emit_inline_truthy =
                    |builder: &mut FunctionBuilder<'_>, val: Value| -> Option<Value> {
                        let is_bool = state.is_bool(builder, val);
                        let is_smi = state.is_int(builder, val);
                        let fast_bool_blk = builder.create_block();
                        let check_smi_blk = builder.create_block();
                        let fast_smi_blk = builder.create_block();
                        let slow_t_blk = builder.create_block();
                        let join_blk = builder.create_block();
                        let out_p = builder.append_block_param(join_blk, types::I32);

                        builder
                            .ins()
                            .brif(is_bool, fast_bool_blk, &[], check_smi_blk, &[]);
                        builder.switch_to_block(fast_bool_blk);
                        let b_i32 = builder.ins().ireduce(types::I32, val);
                        let b_bit = builder.ins().band_imm_s(b_i32, 1);
                        builder.ins().jump(join_blk, &[BlockArg::Value(b_bit)]);

                        builder.switch_to_block(check_smi_blk);
                        builder
                            .ins()
                            .brif(is_smi, fast_smi_blk, &[], slow_t_blk, &[]);
                        builder.switch_to_block(fast_smi_blk);
                        let s_i32 = builder.ins().ireduce(types::I32, val);
                        let s_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, s_i32, 0);
                        let s_res = builder.ins().uextend(types::I32, s_nz);
                        builder.ins().jump(join_blk, &[BlockArg::Value(s_res)]);

                        builder.switch_to_block(slow_t_blk);
                        let t_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, is_truthy));
                        let t_inst = builder.ins().call_indirect(
                            state.sigs.is_truthy,
                            t_fn,
                            &[state.ctx_ptr, val],
                        );
                        let t_res = *builder.inst_results(t_inst).first()?;
                        builder.ins().jump(join_blk, &[BlockArg::Value(t_res)]);

                        builder.switch_to_block(join_blk);
                        Some(out_p)
                    };
                match builtin_id {
                    BuiltinId::ArrayForEach => {
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                    BuiltinId::ArrayMap => {
                        let out_arr = load_root(builder, root_r);
                        let push_fn =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, array_push_one));
                        let _ = builder.ins().call_indirect(
                            state.sigs.array_push_one,
                            push_fn,
                            &[state.ctx_ptr, out_arr, cb_ret],
                        );
                        state.reload_fast_meta(builder);
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                    BuiltinId::ArrayFilter => {
                        let t = emit_inline_truthy(builder, cb_ret)?;
                        let t_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, t, 0);
                        let push_blk = builder.create_block();
                        builder.ins().brif(t_nz, push_blk, &[], loop_next_blk, &[]);
                        builder.switch_to_block(push_blk);
                        let out_arr = load_root(builder, root_r);
                        let push_fn =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, array_push_one));
                        let _ = builder.ins().call_indirect(
                            state.sigs.array_push_one,
                            push_fn,
                            &[state.ctx_ptr, out_arr, elem_v],
                        );
                        state.reload_fast_meta(builder);
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                    BuiltinId::ArrayReduce => {
                        store_root(builder, root_r, cb_ret);
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                    BuiltinId::ArraySome => {
                        let t = emit_inline_truthy(builder, cb_ret)?;
                        let t_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, t, 0);
                        let found_blk = builder.create_block();
                        builder.ins().brif(t_nz, found_blk, &[], loop_next_blk, &[]);
                        builder.switch_to_block(found_blk);
                        let true_v = builder.ins().iconst(types::I64, TAG_BOOL | 1);
                        builder.def_var(state.tmp_i64, true_v);
                        builder.ins().jump(done_blk, &[]);
                    }
                    BuiltinId::ArrayFind => {
                        let t = emit_inline_truthy(builder, cb_ret)?;
                        let t_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, t, 0);
                        let found_blk = builder.create_block();
                        builder.ins().brif(t_nz, found_blk, &[], loop_next_blk, &[]);
                        builder.switch_to_block(found_blk);
                        builder.def_var(state.tmp_i64, elem_v);
                        builder.ins().jump(done_blk, &[]);
                    }
                    _ => {
                        builder.ins().jump(loop_next_blk, &[]);
                    }
                }

                // 10. Advance k.
                builder.switch_to_block(loop_next_blk);
                let next_k = builder.ins().iadd_imm_s(k, 1);
                builder.def_var(idx_var, next_k);
                builder.ins().jump(loop_hdr_blk, &[]);

                // 11. Loop exit value.
                builder.switch_to_block(loop_exit_blk);
                let exit_val = match builtin_id {
                    BuiltinId::ArraySome => builder.ins().iconst(types::I64, TAG_BOOL),
                    BuiltinId::ArrayMap | BuiltinId::ArrayFilter | BuiltinId::ArrayReduce => {
                        load_root(builder, root_r)
                    }
                    _ => undef_v,
                };
                builder.def_var(state.tmp_i64, exit_val);
                builder.ins().jump(done_blk, &[]);

                // Slow path (only reached before iteration 0 when any pre-guard fails).
                builder.switch_to_block(slow_blk);
                let args_ptr = if argc > 0 {
                    let slot = state.args_slot?;
                    let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
                    for (i, &arg_v) in arg_vals.iter().enumerate() {
                        builder
                            .ins()
                            .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
                    }
                    ptr
                } else {
                    builder.ins().iconst(state.ptr_ty, 0)
                };
                state.emit_flush_regs(builder, state.live_mask(pc));
                state.flush_fuel(builder);
                let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
                let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
                let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
                let call_inst = builder.ins().call_indirect(
                    state.sigs.call,
                    fn_ptr,
                    &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
                );
                let slow_ret = *builder.inst_results(call_inst).first()?;
                state.reload_fuel(builder);
                state.reload_fast_meta(builder);
                state.check_helper_error_flushed(builder, pc + 1);
                builder.def_var(state.tmp_i64, slow_ret);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(done_blk);
                let final_ret = builder.use_var(state.tmp_i64);
                state.write_reg(builder, dst, final_ret, pc + 1)?;
                return Some(false);
            }
        }
    }
    if let Some(builtin_id) = expected_builtin_id {
        let supported = matches!(
            (builtin_id, argc),
            (crate::ic::BuiltinId::ArrayPush, 1)
                | (crate::ic::BuiltinId::ArrayPop, 0)
                | (crate::ic::BuiltinId::ObjectAssign, 2)
                | (crate::ic::BuiltinId::StringCharAt, 1)
                | (crate::ic::BuiltinId::StringCharCodeAt, 1)
                | (crate::ic::BuiltinId::StringSlice, 2)
                | (crate::ic::BuiltinId::RegExpTest, 1)
                | (crate::ic::BuiltinId::RegExpExec, 1)
                | (crate::ic::BuiltinId::StringReplace, 2)
                | (crate::ic::BuiltinId::MathFloor, 1)
                | (crate::ic::BuiltinId::MathAbs, 1)
                | (crate::ic::BuiltinId::MathSqrt, 1)
                | (crate::ic::BuiltinId::MathSin, 1)
                | (crate::ic::BuiltinId::MathCos, 1)
                | (crate::ic::BuiltinId::MathMin, 2)
                | (crate::ic::BuiltinId::MathMax, 2)
                | (crate::ic::BuiltinId::MathImul, 2)
        );
        if supported {
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let check_blk = builder.create_block();
            let done_blk = builder.create_block();

            // 1-instruction callee guard: `callee_v == ctx.builtin_fn_bits[id.index()] && != 0`.
            let b_off = (offset_of!(JitContext, builtin_fn_bits) + builtin_id.index() * 8) as i32;
            let expected_bits =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
            let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
            let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
            let callee_ok = builder.ins().band(nonzero, eq);
            builder.ins().brif(callee_ok, check_blk, &[], slow_blk, &[]);

            builder.switch_to_block(check_blk);
            let emit_ret_or_slow = |builder: &mut FunctionBuilder<'_>, ret: Value| {
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, ret, TAG_EMPTY);
                let ok_blk = builder.create_block();
                builder.ins().brif(is_empty, slow_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                builder.def_var(state.tmp_i64, ret);
                builder.ins().jump(done_blk, &[]);
            };
            match (builtin_id, argc) {
                (crate::ic::BuiltinId::ArrayPush, 1) => {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let is_arr =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                    let ap_ptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, array_props_len_ptr) as i32,
                    );
                    let ap_len = builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), ap_ptr, 0);
                    let no_props = builder.ins().icmp_imm_s(IntCC::Equal, ap_len, 0);
                    let proto_clean = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, object_proto_clean) as i32,
                    );
                    let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
                    let ok = builder.ins().band(is_arr, no_props);
                    let ok = builder.ins().band(ok, clean_ok);
                    let inline_blk = builder.create_block();
                    let helper_blk = builder.create_block();
                    builder.set_cold_block(helper_blk);
                    builder.ins().brif(ok, inline_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(inline_blk);
                    let new_len =
                        emit_inline_array_push_fast(builder, state, this_v, arg0_v, helper_blk);
                    let new_len_u64 = builder.ins().uextend(types::I64, new_len);
                    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
                    let ret_inline = builder.ins().bor(tag_int, new_len_u64);
                    builder.def_var(state.tmp_i64, ret_inline);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(helper_blk);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, array_push_one));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.array_push_one,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, arg0_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::ArrayPop, 0) => {
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let is_arr =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                    let ap_ptr = builder.ins().load(
                        state.ptr_ty,
                        MemFlagsData::trusted(),
                        state.ctx_ptr,
                        offset_of!(JitContext, array_props_len_ptr) as i32,
                    );
                    let ap_len = builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), ap_ptr, 0);
                    let no_props = builder.ins().icmp_imm_s(IntCC::Equal, ap_len, 0);
                    let ok = builder.ins().band(is_arr, no_props);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, array_pop));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.array_pop,
                        fn_ptr,
                        &[state.ctx_ptr, this_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::ObjectAssign, 2) => {
                    let target_v = arg_vals[0];
                    let src_v = arg_vals[1];
                    let t_prefix = builder.ins().ushr_imm_u(target_v, 32);
                    let t_is_obj =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, t_prefix, OBJECT_HANDLE_PREFIX);
                    let s_prefix = builder.ins().ushr_imm_u(src_v, 32);
                    let s_is_obj =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, s_prefix, OBJECT_HANDLE_PREFIX);
                    let both_obj = builder.ins().band(t_is_obj, s_is_obj);
                    let call_blk = builder.create_block();
                    builder.ins().brif(both_obj, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, object_assign_one));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.object_assign_one,
                        fn_ptr,
                        &[state.ctx_ptr, target_v, src_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::StringCharAt, 1) => {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let is_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                    let is_smi = state.is_int(builder, arg0_v);
                    let ok = builder.ins().band(is_str, is_smi);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    let idx_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, string_char_at));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.string_char_at,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, idx_i32],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::StringCharCodeAt, 1) => {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, prefix, want_str);
                    let is_smi = state.is_int(builder, arg0_v);
                    let ok = builder.ins().band(is_str, is_smi);
                    let check_slot_blk = builder.create_block();
                    let check_meta_blk = builder.create_block();
                    let fast_load_blk = builder.create_block();
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, check_slot_blk, &[], slow_blk, &[]);

                    // Inline ASCII fast path via String arena header (STR_FLAG_ASCII + data_ptr != 0).
                    builder.switch_to_block(check_slot_blk);
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, state.arena_base, 0);
                    let cell_off = builder.ins().ireduce(types::I32, this_v);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    let addr_ok = builder.ins().band(arena_ok, cell_ok);
                    builder
                        .ins()
                        .brif(addr_ok, check_meta_blk, &[], call_blk, &[]);

                    builder.switch_to_block(check_meta_blk);
                    let str_hdr = emit_arena_hdr(builder, state, cell_off);
                    let flags = builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), str_hdr, 7);
                    let ascii_bit = builder
                        .ins()
                        .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_ASCII.bits()));
                    let is_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
                    let packed_bit = builder
                        .ins()
                        .band_imm_s(flags, i64::from(crate::heap::STR_FLAG_PACKED_ASCII.bits()));
                    let is_packed = builder.ins().icmp_imm_s(IntCC::NotEqual, packed_bit, 0);
                    let raw_data_ptr =
                        builder
                            .ins()
                            .load(state.ptr_ty, MemFlagsData::trusted(), str_hdr, 24);
                    let inline_data_ptr = builder.ins().iadd_imm_s(str_hdr, 24);
                    let data_ptr = builder
                        .ins()
                        .select(is_packed, inline_data_ptr, raw_data_ptr);
                    let has_ptr = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
                    let len_u32 =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
                    let idx_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let idx_nonneg =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx_i32, 0);
                    let idx_lt_len = builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, idx_i32, len_u32);
                    let meta_ok = builder.ins().band(is_ascii, has_ptr);
                    let meta_ok = builder.ins().band(meta_ok, idx_nonneg);
                    let meta_ok = builder.ins().band(meta_ok, idx_lt_len);
                    builder
                        .ins()
                        .brif(meta_ok, fast_load_blk, &[], call_blk, &[]);

                    builder.switch_to_block(fast_load_blk);
                    let idx_ext = builder.ins().uextend(types::I64, idx_i32);
                    let byte_ptr = builder.ins().iadd(data_ptr, idx_ext);
                    let byte = builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), byte_ptr, 0);
                    let byte_u64 = builder.ins().uextend(types::I64, byte);
                    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
                    let boxed_byte = builder.ins().bor(byte_u64, tag_int);
                    builder.def_var(state.tmp_i64, boxed_byte);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(call_blk);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, string_char_code_at));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.string_char_code_at,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, arg0_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::StringSlice, 2) => {
                    let arg0_v = arg_vals[0];
                    let arg1_v = arg_vals[1];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let is_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                    let s0 = state.is_int(builder, arg0_v);
                    let s1 = state.is_int(builder, arg1_v);
                    let smis_ok = builder.ins().band(s0, s1);
                    let ok = builder.ins().band(is_str, smis_ok);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    let start_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let end_i32 = builder.ins().ireduce(types::I32, arg1_v);
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, string_slice));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.string_slice,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, start_i32, end_i32],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    state.reload_fast_meta(builder);
                    state.check_helper_error(builder, pc);
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::RegExpTest, 1) => {
                    let arg0_v = arg_vals[0];
                    let re_prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_re = builder.ins().iconst(types::I64, REGEXP_HANDLE_PREFIX);
                    let is_re = builder.ins().icmp(IntCC::Equal, re_prefix, want_re);
                    let arg_prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, arg_prefix, want_str);
                    let ok = builder.ins().band(is_re, is_str);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, regexp_test));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.regexp_test,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, arg0_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    state.check_helper_error(builder, pc);
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::RegExpExec, 1) => {
                    let arg0_v = arg_vals[0];
                    let re_prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_re = builder.ins().iconst(types::I64, REGEXP_HANDLE_PREFIX);
                    let is_re = builder.ins().icmp(IntCC::Equal, re_prefix, want_re);
                    let arg_prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, arg_prefix, want_str);
                    let ok = builder.ins().band(is_re, is_str);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, regexp_exec));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.regexp_exec,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, arg0_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    state.reload_fast_meta(builder);
                    state.check_helper_error(builder, pc);
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::StringReplace, 2) => {
                    let arg0_v = arg_vals[0];
                    let arg1_v = arg_vals[1];
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let want_re = builder.ins().iconst(types::I64, REGEXP_HANDLE_PREFIX);
                    let this_prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let is_this_str = builder.ins().icmp(IntCC::Equal, this_prefix, want_str);
                    let repl_prefix = builder.ins().ushr_imm_u(arg1_v, 32);
                    let is_repl_str = builder.ins().icmp(IntCC::Equal, repl_prefix, want_str);
                    let search_prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let is_search_re = builder.ins().icmp(IntCC::Equal, search_prefix, want_re);
                    let is_search_str = builder.ins().icmp(IntCC::Equal, search_prefix, want_str);
                    let is_search_ok = builder.ins().bor(is_search_re, is_search_str);
                    let recv_ok = builder.ins().band(is_this_str, is_repl_str);
                    let ok = builder.ins().band(recv_ok, is_search_ok);
                    let call_blk = builder.create_block();
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    state.emit_flush_regs(builder, state.live_mask(pc));
                    let fn_ptr =
                        state.load_helper_fn(builder, offset_of!(JitHelpers, string_replace));
                    let call_inst = builder.ins().call_indirect(
                        state.sigs.string_replace,
                        fn_ptr,
                        &[state.ctx_ptr, this_v, arg0_v, arg1_v],
                    );
                    let ret = *builder.inst_results(call_inst).first()?;
                    state.reload_fast_meta(builder);
                    state.check_helper_error(builder, pc);
                    emit_ret_or_slow(builder, ret);
                }
                (crate::ic::BuiltinId::MathFloor, 1) => {
                    let arg0_v = arg_vals[0];
                    let is_smi = state.is_int(builder, arg0_v);
                    let smi_blk = builder.create_block();
                    let f64_check_blk = builder.create_block();
                    builder.ins().brif(is_smi, smi_blk, &[], f64_check_blk, &[]);
                    builder.switch_to_block(smi_blk);
                    builder.def_var(state.tmp_i64, arg0_v);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(f64_check_blk);
                    let is_f64 = state.is_f64(builder, arg0_v);
                    let f64_blk = builder.create_block();
                    builder.ins().brif(is_f64, f64_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(f64_blk);
                    let x = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), arg0_v);
                    let y = if state.has_native_floor {
                        builder.ins().floor(x)
                    } else {
                        let fn_ptr =
                            state.load_helper_fn(builder, offset_of!(JitHelpers, math_floor));
                        let call = builder
                            .ins()
                            .call_indirect(state.sigs.math_floor, fn_ptr, &[x]);
                        builder.inst_results(call)[0]
                    };
                    let boxed = state.box_f64(builder, y);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_blk, &[]);
                }
                (crate::ic::BuiltinId::MathAbs, 1) => {
                    let arg0_v = arg_vals[0];
                    let is_smi = state.is_int(builder, arg0_v);
                    let smi_blk = builder.create_block();
                    let f64_check_blk = builder.create_block();
                    builder.ins().brif(is_smi, smi_blk, &[], f64_check_blk, &[]);
                    builder.switch_to_block(smi_blk);
                    let x_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let is_min = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, x_i32, i32::MIN as i64);
                    let smi_ok_blk = builder.create_block();
                    let smi_min_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(is_min, smi_min_blk, &[], smi_ok_blk, &[]);
                    builder.switch_to_block(smi_min_blk);
                    let min_f64 = builder.ins().f64const(2_147_483_648.0);
                    let min_boxed = state.box_f64(builder, min_f64);
                    builder.def_var(state.tmp_i64, min_boxed);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(smi_ok_blk);
                    let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, x_i32, 0);
                    let neg_x = builder.ins().ineg(x_i32);
                    let abs_i = builder.ins().select(is_neg, neg_x, x_i32);
                    let y_i64 = state.box_i32(builder, abs_i);
                    builder.def_var(state.tmp_i64, y_i64);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(f64_check_blk);
                    let is_f64 = state.is_f64(builder, arg0_v);
                    let f64_blk = builder.create_block();
                    builder.ins().brif(is_f64, f64_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(f64_blk);
                    let x = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), arg0_v);
                    let y = builder.ins().fabs(x);
                    let boxed = state.box_f64(builder, y);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_blk, &[]);
                }
                (crate::ic::BuiltinId::MathSqrt, 1) => {
                    let arg0_v = arg_vals[0];
                    let is_smi = state.is_int(builder, arg0_v);
                    let smi_blk = builder.create_block();
                    let f64_check_blk = builder.create_block();
                    builder.ins().brif(is_smi, smi_blk, &[], f64_check_blk, &[]);
                    builder.switch_to_block(smi_blk);
                    let x_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let x_f64 = builder.ins().fcvt_from_sint(types::F64, x_i32);
                    let y_f64 = builder.ins().sqrt(x_f64);
                    let y_i64 = state.box_f64(builder, y_f64);
                    builder.def_var(state.tmp_i64, y_i64);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(f64_check_blk);
                    let is_f64 = state.is_f64(builder, arg0_v);
                    let f64_blk = builder.create_block();
                    builder.ins().brif(is_f64, f64_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(f64_blk);
                    let x = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), arg0_v);
                    let y = builder.ins().sqrt(x);
                    let boxed = state.box_f64(builder, y);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_blk, &[]);
                }
                (crate::ic::BuiltinId::MathSin, 1) | (crate::ic::BuiltinId::MathCos, 1) => {
                    let arg0_v = arg_vals[0];
                    let is_num = state.is_number(builder, arg0_v);
                    let call_blk = builder.create_block();
                    builder.ins().brif(is_num, call_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(call_blk);
                    let is_smi = state.is_int(builder, arg0_v);
                    let i_val = builder.ins().ireduce(types::I32, arg0_v);
                    let i_f64 = builder.ins().fcvt_from_sint(types::F64, i_val);
                    let raw_f64 = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), arg0_v);
                    let x = builder.ins().select(is_smi, i_f64, raw_f64);
                    let (fn_off, sig) = if builtin_id == crate::ic::BuiltinId::MathSin {
                        (offset_of!(JitHelpers, math_sin), state.sigs.math_sin)
                    } else {
                        (offset_of!(JitHelpers, math_cos), state.sigs.math_cos)
                    };
                    let fn_ptr = state.load_helper_fn(builder, fn_off);
                    let call = builder.ins().call_indirect(sig, fn_ptr, &[x]);
                    let y = builder.inst_results(call)[0];
                    let boxed = state.box_f64(builder, y);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_blk, &[]);
                }
                (crate::ic::BuiltinId::MathMin, 2) | (crate::ic::BuiltinId::MathMax, 2) => {
                    let is_min = builtin_id == crate::ic::BuiltinId::MathMin;
                    let a_v = arg_vals[0];
                    let b_v = arg_vals[1];
                    let ia = state.is_int(builder, a_v);
                    let ib = state.is_int(builder, b_v);
                    let both_int = builder.ins().band(ia, ib);
                    let smi_blk = builder.create_block();
                    let num_check_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(both_int, smi_blk, &[], num_check_blk, &[]);

                    builder.switch_to_block(smi_blk);
                    let ai = builder.ins().ireduce(types::I32, a_v);
                    let bi = builder.ins().ireduce(types::I32, b_v);
                    let icc = if is_min {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    let cond = builder.ins().icmp(icc, ai, bi);
                    let res_i = builder.ins().select(cond, ai, bi);
                    let boxed_i = state.box_i32(builder, res_i);
                    builder.def_var(state.tmp_i64, boxed_i);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(num_check_blk);
                    let na = state.is_number(builder, a_v);
                    let nb = state.is_number(builder, b_v);
                    let both_num = builder.ins().band(na, nb);
                    let f64_blk = builder.create_block();
                    builder.ins().brif(both_num, f64_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(f64_blk);
                    let ai_n = builder.ins().ireduce(types::I32, a_v);
                    let bi_n = builder.ins().ireduce(types::I32, b_v);
                    let ai_f = builder.ins().fcvt_from_sint(types::F64, ai_n);
                    let bi_f = builder.ins().fcvt_from_sint(types::F64, bi_n);
                    let af_raw = builder.ins().bitcast(types::F64, MemFlagsData::new(), a_v);
                    let bf_raw = builder.ins().bitcast(types::F64, MemFlagsData::new(), b_v);
                    let fa = builder.ins().select(ia, ai_f, af_raw);
                    let fb = builder.ins().select(ib, bi_f, bf_raw);

                    let is_unord = builder.ins().fcmp(FloatCC::Unordered, fa, fb);
                    let nan_blk = builder.create_block();
                    let ord_blk = builder.create_block();
                    builder.ins().brif(is_unord, nan_blk, &[], ord_blk, &[]);

                    builder.switch_to_block(nan_blk);
                    let canon_nan = builder.ins().iconst(types::I64, CANONICAL_NAN);
                    builder.def_var(state.tmp_i64, canon_nan);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(ord_blk);
                    let is_eq = builder.ins().fcmp(FloatCC::Equal, fa, fb);
                    let eq_blk = builder.create_block();
                    let neq_blk = builder.create_block();
                    builder.ins().brif(is_eq, eq_blk, &[], neq_blk, &[]);

                    builder.switch_to_block(eq_blk);
                    let bits_a = builder.ins().bitcast(types::I64, MemFlagsData::new(), fa);
                    let bits_b = builder.ins().bitcast(types::I64, MemFlagsData::new(), fb);
                    let eq_bits = if is_min {
                        builder.ins().bor(bits_a, bits_b)
                    } else {
                        builder.ins().band(bits_a, bits_b)
                    };
                    let eq_f = builder
                        .ins()
                        .bitcast(types::F64, MemFlagsData::new(), eq_bits);
                    let eq_boxed = state.box_f64(builder, eq_f);
                    builder.def_var(state.tmp_i64, eq_boxed);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(neq_blk);
                    let fcc = if is_min {
                        FloatCC::LessThan
                    } else {
                        FloatCC::GreaterThan
                    };
                    let fcond = builder.ins().fcmp(fcc, fa, fb);
                    let res_f = builder.ins().select(fcond, fa, fb);
                    let boxed_f = state.box_f64(builder, res_f);
                    builder.def_var(state.tmp_i64, boxed_f);
                    builder.ins().jump(done_blk, &[]);
                }
                (crate::ic::BuiltinId::MathImul, 2) => {
                    let a_v = arg_vals[0];
                    let b_v = arg_vals[1];
                    let ia = state.is_int(builder, a_v);
                    let ib = state.is_int(builder, b_v);
                    let both_int = builder.ins().band(ia, ib);
                    let smi_blk = builder.create_block();
                    let num_check_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(both_int, smi_blk, &[], num_check_blk, &[]);

                    builder.switch_to_block(smi_blk);
                    let ai = builder.ins().ireduce(types::I32, a_v);
                    let bi = builder.ins().ireduce(types::I32, b_v);
                    let prod = builder.ins().imul(ai, bi);
                    let boxed = state.box_i32(builder, prod);
                    builder.def_var(state.tmp_i64, boxed);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(num_check_blk);
                    let na = state.is_number(builder, a_v);
                    let nb = state.is_number(builder, b_v);
                    let both_num = builder.ins().band(na, nb);
                    let num_blk = builder.create_block();
                    builder.ins().brif(both_num, num_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(num_blk);
                    let num_to_i32 =
                        |builder: &mut FunctionBuilder<'_>, val: Value, is_i: Value| -> Value {
                            let i_blk = builder.create_block();
                            let f_blk = builder.create_block();
                            let join = builder.create_block();
                            let out = builder.append_block_param(join, types::I32);
                            builder.ins().brif(is_i, i_blk, &[], f_blk, &[]);
                            builder.switch_to_block(i_blk);
                            let iv = builder.ins().ireduce(types::I32, val);
                            builder.ins().jump(join, &[iv.into()]);
                            builder.switch_to_block(f_blk);
                            let fv = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
                            let cv = state.f64_to_i32_untagged(builder, fv);
                            builder.ins().jump(join, &[cv.into()]);
                            builder.switch_to_block(join);
                            out
                        };
                    let ai32 = num_to_i32(builder, a_v, ia);
                    let bi32 = num_to_i32(builder, b_v, ib);
                    let prod_n = builder.ins().imul(ai32, bi32);
                    let boxed_n = state.box_i32(builder, prod_n);
                    builder.def_var(state.tmp_i64, boxed_n);
                    builder.ins().jump(done_blk, &[]);
                }
                _ => {}
            }

            // Slow path: fall back to `jit_call`.
            builder.switch_to_block(slow_blk);
            let args_ptr = if argc > 0 {
                let slot = state.args_slot?;
                let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
                for (i, &arg_v) in arg_vals.iter().enumerate() {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
                }
                ptr
            } else {
                builder.ins().iconst(state.ptr_ty, 0)
            };
            state.emit_flush_regs(builder, state.live_mask(pc));
            state.flush_fuel(builder);
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
            let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
            let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
            let call_inst = builder.ins().call_indirect(
                state.sigs.call,
                fn_ptr,
                &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
            );
            let slow_ret = *builder.inst_results(call_inst).first()?;
            state.reload_fuel(builder);
            state.reload_fast_meta(builder);
            state.check_helper_error_flushed(builder, pc + 1);
            builder.def_var(state.tmp_i64, slow_ret);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(done_blk);
            let final_ret = builder.use_var(state.tmp_i64);
            state.write_reg(builder, dst, final_ret, pc + 1)?;
            return Some(false);
        }
    }
    let call_target = state
        .proto
        .call_ics
        .get(call_ic_idx as usize)
        .map(|ic| ic.target);
    let expected_proto_id = match call_target {
        Some(crate::ic::CallTarget::JsProto { proto_id }) => Some(proto_id),
        _ => None,
    };

    let inline_callee = match call_target {
        None | Some(crate::ic::CallTarget::Uninitialized) => {
            state.record_inline_stat(|s| s.refused_no_feedback += 1);
            None
        }
        Some(crate::ic::CallTarget::PolyJs { .. }) => None,
        Some(crate::ic::CallTarget::JsProto { proto_id }) => {
            if let Some(callee_view) = (state.lookup_callee)(proto_id) {
                let ops = callee_view.proto.code.len();
                if state.is_large_fn && !state.optimize && ops > TINY_INLINE_MAX_OPS {
                    state.record_inline_stat(|s| s.refused_large_fn_no_opt += 1);
                    None
                } else if !is_pure_inline_callee_with_lookup(callee_view.proto, state.lookup_callee)
                {
                    state.record_inline_stat(|s| s.refused_not_pure += 1);
                    None
                } else if !state.try_spend_inline_budget(ops) {
                    state.record_inline_stat(|s| s.refused_budget += 1);
                    None
                } else {
                    state.record_inline_stat(|s| s.calls_inlined += 1);
                    Some((proto_id, callee_view))
                }
            } else if state.is_large_fn && !state.optimize {
                state.record_inline_stat(|s| s.refused_large_fn_no_opt += 1);
                None
            } else {
                state.record_inline_stat(|s| s.refused_no_snapshot += 1);
                None
            }
        }
        Some(_) => {
            state.record_inline_stat(|s| s.refused_not_js_proto += 1);
            None
        }
    };

    if let Some((target_proto_id, callee_view)) = inline_callee {
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let body_blk = builder.create_block();

        let (_fn_off, fn_hdr) =
            emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
        let actual_proto_id = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
        let fn_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
        let direct_bit = builder
            .ins()
            .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
        let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
        let proto_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_proto_id, i64::from(target_proto_id));
        let fn_state =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
        let fn_realm_idx = builder
            .ins()
            .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
        let ctx_realm_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, realm_index) as i32,
        );
        let same_realm = builder
            .ins()
            .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
        let fn_ok = builder.ins().band(is_direct, proto_ok);
        let fn_ok = builder.ins().band(fn_ok, same_realm);
        builder.ins().brif(fn_ok, body_blk, &[], slow_blk, &[]);

        builder.switch_to_block(body_blk);
        let callee_ctx_off = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
        let effective_this = if callee_view.proto.is_strict {
            this_v
        } else {
            let is_undef = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, this_v, TAG_UNDEFINED);
            let is_null = builder.ins().icmp_imm_s(IntCC::Equal, this_v, TAG_NULL);
            let is_nullish = builder.ins().bor(is_undef, is_null);
            let global_this_bits = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, global_this_bits) as i32,
            );
            let has_global =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, global_this_bits, TAG_UNDEFINED);
            let coerce_this = builder.ins().band(is_nullish, has_global);
            builder.ins().select(coerce_this, global_this_bits, this_v)
        };
        let this_fact = state.get_shape_fact(this_v);
        emit_inlined_pure_callee(
            builder,
            state,
            callee_view,
            target_proto_id,
            pc,
            effective_this,
            this_fact,
            Some(callee_ctx_off),
            &arg_vals,
            slow_blk,
            done_blk,
        );

        builder.switch_to_block(slow_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let args_ptr = if let Some(slot) = state.args_slot {
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let ic_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let call_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let call_inst = builder.ins().call_indirect(
            state.sigs.call,
            call_fn,
            &[state.ctx_ptr, callee_v, this_v, args_ptr, argc_v, ic_v],
        );
        let slow_ret = *builder.inst_results(call_inst).first()?;
        state.reload_fuel(builder);
        state.reload_fast_meta(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        // Reset after check_helper_error_flushed so slow-helper errors preserve inlined_site_id.
        let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX as i32));
        builder.ins().store(
            MemFlagsData::trusted(),
            no_site,
            state.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        builder.def_var(state.tmp_i64, slow_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let final_ret = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_ret, pc + 1)?;
        return Some(false);
    }

    let bound_call_ic = state
        .proto
        .call_ics
        .get(call_ic_idx as usize)
        .and_then(|ic| match ic.target {
            crate::ic::CallTarget::BoundFn { .. } => state.proto.bound_call_ic(call_ic_idx),
            _ => None,
        });
    if let Some(info) = bound_call_ic {
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let dyn_hit_blk = builder.create_block();

        // Check `ctx.last_bound_call` (cleared on every minor and full GC in `finish_gc_sweep`)
        // instead of baking raw weak `callee_bits`/`target_bits` immediates into machine code.
        let lb_base = offset_of!(JitContext, last_bound_call);
        let lb_callee = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (lb_base + offset_of!(crate::ic::BoundCallIc, callee_bits)) as i32,
        );
        let lb_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, lb_callee, 0);
        let lb_callee_eq = builder.ins().icmp(IntCC::Equal, callee_v, lb_callee);
        let lb_pid = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (lb_base + offset_of!(crate::ic::BoundCallIc, target_proto_id)) as i32,
        );
        let lb_pid_eq =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, lb_pid, i64::from(info.target_proto_id));
        let lb_argc = builder.ins().load(
            types::I8,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (lb_base + offset_of!(crate::ic::BoundCallIc, bound_argc)) as i32,
        );
        let lb_argc_eq =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, lb_argc, i64::from(info.bound_argc));
        let lb_ok1 = builder.ins().band(lb_nz, lb_callee_eq);
        let lb_ok2 = builder.ins().band(lb_pid_eq, lb_argc_eq);
        let lb_ok = builder.ins().band(lb_ok1, lb_ok2);
        builder.ins().brif(lb_ok, dyn_hit_blk, &[], slow_blk, &[]);

        builder.switch_to_block(dyn_hit_blk);
        let dyn_target_v = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (lb_base + offset_of!(crate::ic::BoundCallIc, target_bits)) as i32,
        );
        let dyn_bound_this_v = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            (lb_base + offset_of!(crate::ic::BoundCallIc, bound_this_bits)) as i32,
        );
        #[cfg(feature = "ic-check")]
        emit_ic_check_bound_call(
            builder,
            state,
            callee_v,
            dyn_target_v,
            dyn_bound_this_v,
            call_ic_idx,
            1,
        );
        let mut dyn_combined_args =
            Vec::with_capacity(usize::from(info.bound_argc) + arg_vals.len());
        let lb_args_off = lb_base + offset_of!(crate::ic::BoundCallIc, bound_args);
        for i in 0..usize::from(info.bound_argc) {
            dyn_combined_args.push(builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                (lb_args_off + i * 8) as i32,
            ));
        }
        dyn_combined_args.extend_from_slice(&arg_vals);
        emit_direct_call_sequence(
            builder,
            state,
            pc,
            dyn_target_v,
            dyn_bound_this_v,
            &dyn_combined_args,
            Some(info.target_proto_id),
            true,
            slow_blk,
            done_blk,
        )?;

        builder.switch_to_block(slow_blk);
        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[
                state.ctx_ptr,
                callee_v,
                this_v,
                args_ptr,
                argc_v,
                call_ic_idx_v,
            ],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let final_ret = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_ret, pc + 1)?;
        return Some(false);
    }

    let is_global_string_call = this_reg.is_none() && argc == 1 && {
        let start = (pc as usize).saturating_sub(16);
        let mut found = false;
        for &prev_op in state.proto.code[start..pc as usize].iter().rev() {
            if let OpCode::GetGlobal {
                dst: g_dst,
                name_idx,
                ..
            } = prev_op
                && g_dst == callee
            {
                found =
                    state.proto.constants.get(name_idx as usize).is_some_and(
                        |c| matches!(c, Constant::String(s) if s.as_ref() == "String"),
                    );
                break;
            }
            if matches!(
                prev_op,
                OpCode::Move { dst, .. }
                    | OpCode::LoadConst { dst, .. }
                    | OpCode::GetPropIc { dst, .. }
                    | OpCode::GetGlobal { dst, .. }
                    | OpCode::GetIndex { dst, .. }
                    | OpCode::Call { dst, .. }
                    | OpCode::CallMethod { dst, .. }
                    | OpCode::MakeClosure { dst, .. }
                    if dst == callee
            ) {
                break;
            }
        }
        found
    };
    if is_global_string_call {
        let fast_blk = builder.create_block();
        let is_str_blk = builder.create_block();
        let check_int_blk = builder.create_block();
        let int_blk = builder.create_block();
        let slow_blk = builder.create_block();
        let done_blk = builder.create_block();

        let is_str_ctor_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, is_string_ctor));
        let is_ctor_inst = builder.ins().call_indirect(
            state.sigs.is_string_ctor,
            is_str_ctor_fn,
            &[state.ctx_ptr, callee_v],
        );
        let is_ctor_res = *builder.inst_results(is_ctor_inst).first()?;
        let is_ctor = builder.ins().icmp_imm_s(IntCC::NotEqual, is_ctor_res, 0);
        builder.ins().brif(is_ctor, fast_blk, &[], slow_blk, &[]);

        builder.switch_to_block(fast_blk);
        let arg0 = arg_vals[0];
        let prefix = builder.ins().ushr_imm_s(arg0, 32);
        let is_str = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
        builder
            .ins()
            .brif(is_str, is_str_blk, &[], check_int_blk, &[]);

        builder.switch_to_block(is_str_blk);
        builder.def_var(state.tmp_i64, arg0);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(check_int_blk);
        let masked = builder.ins().band_imm_s(arg0, TAG_PREFIX_MASK);
        let is_int = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
        builder.ins().brif(is_int, int_blk, &[], slow_blk, &[]);

        builder.switch_to_block(int_blk);
        let arg_i32 = builder.ins().ireduce(types::I32, arg0);
        let small_int_tbl_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, small_int_strs_ptr) as i32,
        );
        let has_tbl = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, small_int_tbl_ptr, 0);
        let in_range = builder.ins().icmp_imm_s(
            IntCC::UnsignedLessThan,
            arg_i32,
            crate::vm::SMALL_INT_STR_CACHE_LEN as i64,
        );
        let cache_ok = builder.ins().band(has_tbl, in_range);
        let int_hit_blk = builder.create_block();
        let int_miss_blk = builder.create_block();
        builder
            .ins()
            .brif(cache_ok, int_hit_blk, &[], int_miss_blk, &[]);

        builder.switch_to_block(int_hit_blk);
        let idx_ext = if state.ptr_ty == types::I32 {
            arg_i32
        } else {
            builder.ins().uextend(state.ptr_ty, arg_i32)
        };
        let off = builder.ins().ishl_imm_s(idx_ext, 3);
        let entry_ptr = builder.ins().iadd(small_int_tbl_ptr, off);
        let cached_bits = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), entry_ptr, 0);
        builder.def_var(state.tmp_i64, cached_bits);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(int_miss_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let i32_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, i32_to_str));
        let i32_inst =
            builder
                .ins()
                .call_indirect(state.sigs.i32_to_str, i32_fn, &[state.ctx_ptr, arg_i32]);
        let str_ret = *builder.inst_results(i32_inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, str_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(slow_blk);
        let slot = state.args_slot?;
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        builder.ins().store(MemFlagsData::trusted(), arg0, ptr, 0);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, 1);
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[state.ctx_ptr, callee_v, this_v, ptr, argc_v, call_ic_idx_v],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let final_ret = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_ret, pc + 1)?;
        return Some(false);
    }

    let call_target = state
        .proto
        .call_ics
        .get(call_ic_idx as usize)
        .map(|ic| ic.target);
    let is_host_target = matches!(
        call_target,
        Some(crate::ic::CallTarget::HostMethod { .. } | crate::ic::CallTarget::FastHost { .. })
    );
    let method_name: Option<&str> = if this_reg.is_some() {
        let start = (pc as usize).saturating_sub(16);
        let mut found = None;
        for &prev_op in state.proto.code[start..pc as usize].iter().rev() {
            if let OpCode::GetPropIc {
                dst: p_dst,
                name_idx,
                ..
            } = prev_op
                && p_dst == callee
            {
                found = state
                    .proto
                    .constants
                    .get(name_idx as usize)
                    .and_then(|c| match c {
                        Constant::String(s) => Some(s.as_ref()),
                        _ => None,
                    });
                break;
            }
            if matches!(
                prev_op,
                OpCode::Move { dst, .. }
                    | OpCode::LoadConst { dst, .. }
                    | OpCode::GetPropIc { dst, .. }
                    | OpCode::GetGlobal { dst, .. }
                    | OpCode::GetIndex { dst, .. }
                    | OpCode::Call { dst, .. }
                    | OpCode::CallMethod { dst, .. }
                    | OpCode::MakeClosure { dst, .. }
                    if dst == callee
            ) {
                break;
            }
        }
        found
    } else {
        None
    };
    let is_native_or_bound_target = matches!(
        call_target,
        Some(crate::ic::CallTarget::NativeBuiltin { .. } | crate::ic::CallTarget::BoundFn { .. })
    );
    if is_native_or_bound_target {
        // Unhandled NativeBuiltin or BoundFn target: jump straight to `jit_call`
        // without emitting any dead JS direct-call / `fn.call` / `fn.apply` blocks.
        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[
                state.ctx_ptr,
                callee_v,
                this_v,
                args_ptr,
                argc_v,
                call_ic_idx_v,
            ],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        state.write_reg(builder, dst, slow_ret, pc + 1)?;
        return Some(false);
    }
    if !is_host_target {
        let slow_blk = builder.create_block();
        let done_blk = builder.create_block();
        let emit_fn_call = this_reg.is_some()
            && expected_proto_id.is_none()
            && argc >= 1
            && matches!(method_name, None | Some("call" | "apply"))
            && matches!(
                call_target,
                None | Some(
                    crate::ic::CallTarget::Uninitialized | crate::ic::CallTarget::Polymorphic
                )
            );
        if emit_fn_call {
            // Fast path for `f.call(thisArg, ...args)` and `f.apply(thisArg, arr)`
            // when the callee is the built-in `Function.prototype.call`/`apply`.
            let try_direct_blk = builder.create_block();
            let fn_call_blk = builder.create_block();
            let fn_call_bits = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, fn_call_bits) as i32,
            );
            let call_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_call_bits, 0);
            let call_eq = builder.ins().icmp(IntCC::Equal, callee_v, fn_call_bits);
            let is_fn_call = builder.ins().band(call_nz, call_eq);
            let not_fn_call_blk = builder.create_block();
            builder
                .ins()
                .brif(is_fn_call, fn_call_blk, &[], not_fn_call_blk, &[]);

            builder.switch_to_block(fn_call_blk);
            emit_direct_call_sequence(
                builder,
                state,
                pc,
                this_v,
                arg_vals[0],
                &arg_vals[1..],
                None,
                false,
                slow_blk,
                done_blk,
            )?;

            builder.switch_to_block(not_fn_call_blk);
            if argc == 2 {
                let fn_apply_blk = builder.create_block();
                let fn_apply_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    state.ctx_ptr,
                    offset_of!(JitContext, fn_apply_bits) as i32,
                );
                let apply_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_apply_bits, 0);
                let apply_eq = builder.ins().icmp(IntCC::Equal, callee_v, fn_apply_bits);
                let is_fn_apply = builder.ins().band(apply_nz, apply_eq);
                builder
                    .ins()
                    .brif(is_fn_apply, fn_apply_blk, &[], try_direct_blk, &[]);

                builder.switch_to_block(fn_apply_blk);
                let (args_slot_ptr, args_len_i32) =
                    emit_load_dense_array_args(builder, state, arg_vals[1], false, slow_blk);
                emit_direct_call_sequence_ext(
                    builder,
                    state,
                    pc,
                    this_v,
                    arg_vals[0],
                    &[],
                    Some((args_slot_ptr, args_len_i32)),
                    None,
                    false,
                    false,
                    false,
                    slow_blk,
                    done_blk,
                )?;
            } else {
                builder.ins().jump(try_direct_blk, &[]);
            }
            builder.switch_to_block(try_direct_blk);
        }
        let poly_js_targets =
            state
                .proto
                .call_ics
                .get(call_ic_idx as usize)
                .and_then(|ic| match ic.target {
                    crate::ic::CallTarget::PolyJs { targets, len } => Some((targets, len)),
                    _ => None,
                });
        if let Some((targets, len)) = poly_js_targets {
            let (_fn_off, fn_hdr) =
                emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
            let actual_proto_id =
                builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
            let fn_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
            let direct_bit = builder
                .ins()
                .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
            let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
            let fn_state =
                builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
            let fn_realm_idx = builder
                .ins()
                .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
            let ctx_realm_idx = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                state.ctx_ptr,
                offset_of!(JitContext, realm_index) as i32,
            );
            let same_realm = builder
                .ins()
                .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
            let poly_inline_ok = builder.ins().band(is_direct, same_realm);
            let this_fact = state.get_shape_fact(this_v);
            let mut shared_direct_blk: Option<Block> = None;
            if usize::from(len) > MAX_INLINE_POLY_ARMS {
                let dropped = (usize::from(len) - MAX_INLINE_POLY_ARMS) as u32;
                state.record_inline_stat(|s| s.refused_poly_cap += dropped);
            }
            for &target_pid in &targets[..usize::from(len).min(MAX_INLINE_POLY_ARMS)] {
                let hit_blk = builder.create_block();
                let next_blk = builder.create_block();
                let pid_eq =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, actual_proto_id, i64::from(target_pid));
                builder.ins().brif(pid_eq, hit_blk, &[], next_blk, &[]);
                builder.switch_to_block(hit_blk);
                let poly_inline_callee =
                    if let Some(callee_view) = (state.lookup_callee)(target_pid) {
                        let ops = callee_view.proto.code.len();
                        if state.is_large_fn && !state.optimize && ops > TINY_INLINE_MAX_OPS {
                            state.record_inline_stat(|s| s.refused_large_fn_no_opt += 1);
                            None
                        } else if !is_pure_inline_callee_with_lookup(
                            callee_view.proto,
                            state.lookup_callee,
                        ) {
                            state.record_inline_stat(|s| s.refused_not_pure += 1);
                            None
                        } else if !state.try_spend_inline_budget(ops) {
                            state.record_inline_stat(|s| s.refused_budget += 1);
                            None
                        } else {
                            state.record_inline_stat(|s| s.calls_inlined += 1);
                            Some(callee_view)
                        }
                    } else if state.is_large_fn && !state.optimize {
                        state.record_inline_stat(|s| s.refused_large_fn_no_opt += 1);
                        None
                    } else {
                        state.record_inline_stat(|s| s.refused_no_snapshot += 1);
                        None
                    };
                if let Some(callee_view) = poly_inline_callee {
                    let inline_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(poly_inline_ok, inline_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(inline_blk);
                    let callee_ctx_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
                    let effective_this = if callee_view.proto.is_strict {
                        this_v
                    } else {
                        let is_undef =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, this_v, TAG_UNDEFINED);
                        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, this_v, TAG_NULL);
                        let is_nullish = builder.ins().bor(is_undef, is_null);
                        let global_this_bits = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            state.ctx_ptr,
                            offset_of!(JitContext, global_this_bits) as i32,
                        );
                        let has_global = builder.ins().icmp_imm_s(
                            IntCC::NotEqual,
                            global_this_bits,
                            TAG_UNDEFINED,
                        );
                        let coerce_this = builder.ins().band(is_nullish, has_global);
                        builder.ins().select(coerce_this, global_this_bits, this_v)
                    };
                    emit_inlined_pure_callee(
                        builder,
                        state,
                        callee_view,
                        target_pid,
                        pc,
                        effective_this,
                        this_fact,
                        Some(callee_ctx_off),
                        &arg_vals,
                        slow_blk,
                        done_blk,
                    );
                } else {
                    let target_blk =
                        *shared_direct_blk.get_or_insert_with(|| builder.create_block());
                    builder.ins().jump(target_blk, &[]);
                }
                builder.switch_to_block(next_blk);
            }
            builder.ins().jump(slow_blk, &[]);
            if let Some(target_blk) = shared_direct_blk {
                builder.switch_to_block(target_blk);
                emit_direct_call_sequence(
                    builder, state, pc, callee_v, this_v, &arg_vals, None, false, slow_blk,
                    done_blk,
                )?;
            }
        } else if matches!(
            call_target,
            None | Some(crate::ic::CallTarget::Uninitialized)
        ) && (!state.optimize
            || (state.collect_uninit_call_ic && call_ic_idx != u16::MAX))
        {
            builder.ins().jump(slow_blk, &[]);
        } else {
            emit_direct_call_sequence(
                builder,
                state,
                pc,
                callee_v,
                this_v,
                &arg_vals,
                expected_proto_id,
                false,
                slow_blk,
                done_blk,
            )?;
        }

        // Slow path: existing `jit_call` trampoline.
        builder.switch_to_block(slow_blk);
        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[
                state.ctx_ptr,
                callee_v,
                this_v,
                args_ptr,
                argc_v,
                call_ic_idx_v,
            ],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let final_ret = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_ret, pc + 1)?;
        return Some(false);
    }

    let expected_host_method =
        state
            .proto
            .call_ics
            .get(call_ic_idx as usize)
            .and_then(|ic| match ic.target {
                crate::ic::CallTarget::HostMethod {
                    native_id,
                    callee_bits,
                } => Some((native_id, callee_bits)),
                _ => None,
            });
    let expected_fast_host = state
        .proto
        .call_ics
        .get(call_ic_idx as usize)
        .and_then(|ic| match ic.target {
            crate::ic::CallTarget::FastHost {
                fast_id,
                callee_bits,
            } => Some((fast_id, callee_bits)),
            _ => None,
        });
    if let Some((fast_id, callee_bits)) = expected_fast_host {
        let fast_blk = builder.create_block();
        let hit_blk = builder.create_block();
        let slow_blk = builder.create_block();
        let done_blk = builder.create_block();

        let expected_v = builder.ins().iconst(types::I64, callee_bits as i64);
        let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_v);
        builder.ins().brif(eq, fast_blk, &[], slow_blk, &[]);

        builder.switch_to_block(fast_blk);
        #[cfg(feature = "ic-check")]
        emit_ic_check_host_call(builder, state, callee_v, fast_id, call_ic_idx, 1);
        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        let fast_id_v = builder.ins().iconst(types::I32, i64::from(fast_id));
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call_fast_host));
        let inst = builder.ins().call_indirect(
            state.sigs.call_fast_host,
            fn_ptr,
            &[state.ctx_ptr, fast_id_v, this_v, args_ptr, argc_v],
        );
        let fast_ret = *builder.inst_results(inst).first()?;
        let status = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, fast_status) as i32,
        );
        let ok = builder.ins().icmp_imm_s(IntCC::Equal, status, 0);
        builder.ins().brif(ok, hit_blk, &[], slow_blk, &[]);

        builder.switch_to_block(hit_blk);
        builder.def_var(state.tmp_i64, fast_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(slow_blk);
        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[
                state.ctx_ptr,
                callee_v,
                this_v,
                args_ptr,
                argc_v,
                call_ic_idx_v,
            ],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let res = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, res, pc + 1)?;
        return Some(false);
    }
    if let Some((native_id, callee_bits)) = expected_host_method {
        let fast_blk = builder.create_block();
        let slow_blk = builder.create_block();
        let done_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let ret_param = builder.append_block_param(done_blk, types::I64);

        let args_ptr = if argc > 0 {
            let slot = state.args_slot?;
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &arg_v) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
            }
            ptr
        } else {
            builder.ins().iconst(state.ptr_ty, 0)
        };
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
        let expected_v = builder.ins().iconst(types::I64, callee_bits as i64);
        let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_v);
        builder.ins().brif(eq, fast_blk, &[], slow_blk, &[]);

        builder.switch_to_block(fast_blk);
        #[cfg(feature = "ic-check")]
        emit_ic_check_host_call(builder, state, callee_v, native_id, call_ic_idx, 0);
        let native_id_v = builder.ins().iconst(types::I32, i64::from(native_id));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call_host_method));
        let inst = builder.ins().call_indirect(
            state.sigs.call_host_method,
            fn_ptr,
            &[state.ctx_ptr, native_id_v, this_v, args_ptr, argc_v],
        );
        let fast_ret = *builder.inst_results(inst).first()?;
        builder.ins().jump(done_blk, &[BlockArg::Value(fast_ret)]);

        builder.switch_to_block(slow_blk);
        let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
        let inst = builder.ins().call_indirect(
            state.sigs.call,
            fn_ptr,
            &[
                state.ctx_ptr,
                callee_v,
                this_v,
                args_ptr,
                argc_v,
                call_ic_idx_v,
            ],
        );
        let slow_ret = *builder.inst_results(inst).first()?;
        builder.ins().jump(done_blk, &[BlockArg::Value(slow_ret)]);

        builder.switch_to_block(done_blk);
        state.reload_fuel(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        state.reload_fast_meta(builder);
        state.write_reg(builder, dst, ret_param, pc + 1)?;
        return Some(false);
    }

    let args_ptr = if argc > 0 {
        let slot = state.args_slot?;
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        for (i, &arg_v) in arg_vals.iter().enumerate() {
            builder
                .ins()
                .store(MemFlagsData::trusted(), arg_v, ptr, (i * 8) as i32);
        }
        ptr
    } else {
        builder.ins().iconst(state.ptr_ty, 0)
    };
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let argc_v = builder.ins().iconst(types::I32, i64::from(argc));
    let call_ic_idx_v = builder.ins().iconst(types::I32, i64::from(call_ic_idx));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, call));
    let inst = builder.ins().call_indirect(
        state.sigs.call,
        fn_ptr,
        &[
            state.ctx_ptr,
            callee_v,
            this_v,
            args_ptr,
            argc_v,
            call_ic_idx_v,
        ],
    );
    let ret = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    state.write_reg(builder, dst, ret, pc + 1)?;
    Some(false)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArithKind {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

fn emit_wrapping_fusion(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    fusion: WrappingFusion,
) -> Option<bool> {
    let a_int_info = state
        .active_i32_var(fusion.a)
        .map(|v| (v, false))
        .or_else(|| state.active_u32_var(fusion.a).map(|v| (v, true)));
    let b_int_info = state
        .active_i32_var(fusion.b)
        .map(|v| (v, false))
        .or_else(|| state.active_u32_var(fusion.b).map(|v| (v, true)));
    let res_i = if let (Some((av, a_is_u32)), Some((bv, b_is_u32))) = (a_int_info, b_int_info) {
        let ai = builder.use_var(av);
        let bi = builder.use_var(bv);
        match fusion.op {
            WrappingOp::Add => builder.ins().iadd(ai, bi),
            WrappingOp::Sub => builder.ins().isub(ai, bi),
            WrappingOp::Mul if !a_is_u32 && !b_is_u32 => {
                // On i32 overflow, fall back to exact IEEE-754 f64 multiply + ToInt32
                // because `f64` rounds products above 2^53 differently from `i32::wrapping_mul`.
                let (res_mul, overflow) = builder.ins().smul_overflow(ai, bi);
                let ovf_blk = builder.create_block();
                builder.set_cold_block(ovf_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I32);
                builder
                    .ins()
                    .brif(overflow, ovf_blk, &[], done_blk, &[res_mul.into()]);

                builder.switch_to_block(ovf_blk);
                let fa = builder.ins().fcvt_from_sint(types::F64, ai);
                let fb = builder.ins().fcvt_from_sint(types::F64, bi);
                let rf = builder.ins().fmul(fa, fb);
                let ri = state.f64_to_i32_untagged(builder, rf);
                builder.ins().jump(done_blk, &[ri.into()]);

                builder.switch_to_block(done_blk);
                out_param
            }
            WrappingOp::Mul if a_is_u32 && b_is_u32 => {
                // Exact u32 * u32 only when product < 2^53; otherwise IEEE-754 f64 mul.
                let a64 = builder.ins().uextend(types::I64, ai);
                let b64 = builder.ins().uextend(types::I64, bi);
                let prod = builder.ins().imul(a64, b64);
                let exact_limit = builder.ins().iconst(types::I64, 1i64 << 53);
                let is_exact = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, prod, exact_limit);
                let ovf_blk = builder.create_block();
                builder.set_cold_block(ovf_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I32);
                let lo = builder.ins().ireduce(types::I32, prod);
                builder
                    .ins()
                    .brif(is_exact, done_blk, &[lo.into()], ovf_blk, &[]);

                builder.switch_to_block(ovf_blk);
                let fa = builder.ins().fcvt_from_uint(types::F64, ai);
                let fb = builder.ins().fcvt_from_uint(types::F64, bi);
                let rf = builder.ins().fmul(fa, fb);
                let ri = state.f64_to_i32_untagged(builder, rf);
                builder.ins().jump(done_blk, &[ri.into()]);

                builder.switch_to_block(done_blk);
                out_param
            }
            WrappingOp::Mul => {
                // Mixed i32/u32: exact when |a * b| < 2^53; keep f64 path to match ECMA-262.
                let fa = if a_is_u32 {
                    builder.ins().fcvt_from_uint(types::F64, ai)
                } else {
                    builder.ins().fcvt_from_sint(types::F64, ai)
                };
                let fb = if b_is_u32 {
                    builder.ins().fcvt_from_uint(types::F64, bi)
                } else {
                    builder.ins().fcvt_from_sint(types::F64, bi)
                };
                let rf = builder.ins().fmul(fa, fb);
                state.f64_to_i32_untagged(builder, rf)
            }
        }
    } else if let Some(((unboxed_var, unboxed_is_u32), other_reg, unboxed_is_left)) =
        match (a_int_info, b_int_info) {
            (Some(ai), None) => Some((ai, fusion.b, true)),
            (None, Some(bi)) => Some((bi, fusion.a, false)),
            _ => None,
        }
    {
        let unboxed_i = builder.use_var(unboxed_var);
        let other = state.read_reg(builder, other_reg, pc)?;
        let other_is_int = state.is_int(builder, other);

        let fast_blk = builder.create_block();
        let num_blk = builder.create_block();
        let float_blk = builder.create_block();
        let deopt_blk = builder.create_block();
        builder.set_cold_block(deopt_blk);
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I32);

        builder
            .ins()
            .brif(other_is_int, fast_blk, &[], num_blk, &[]);

        builder.switch_to_block(fast_blk);
        let other_i = builder.ins().ireduce(types::I32, other);
        let (ai, bi) = if unboxed_is_left {
            (unboxed_i, other_i)
        } else {
            (other_i, unboxed_i)
        };
        match fusion.op {
            WrappingOp::Add => {
                let res = builder.ins().iadd(ai, bi);
                builder.ins().jump(done_blk, &[res.into()]);
            }
            WrappingOp::Sub => {
                let res = builder.ins().isub(ai, bi);
                builder.ins().jump(done_blk, &[res.into()]);
            }
            WrappingOp::Mul if !unboxed_is_u32 => {
                let (res_mul, overflow) = builder.ins().smul_overflow(ai, bi);
                let ovf_blk = builder.create_block();
                builder.set_cold_block(ovf_blk);
                builder
                    .ins()
                    .brif(overflow, ovf_blk, &[], done_blk, &[res_mul.into()]);

                builder.switch_to_block(ovf_blk);
                let fa = builder.ins().fcvt_from_sint(types::F64, ai);
                let fb = builder.ins().fcvt_from_sint(types::F64, bi);
                let rf = builder.ins().fmul(fa, fb);
                let ri = state.f64_to_i32_untagged(builder, rf);
                builder.ins().jump(done_blk, &[ri.into()]);
            }
            WrappingOp::Mul => {
                let unboxed_f = builder.ins().fcvt_from_uint(types::F64, unboxed_i);
                let other_f = builder.ins().fcvt_from_sint(types::F64, other_i);
                let (fa, fb) = if unboxed_is_left {
                    (unboxed_f, other_f)
                } else {
                    (other_f, unboxed_f)
                };
                let rf = builder.ins().fmul(fa, fb);
                let ri = state.f64_to_i32_untagged(builder, rf);
                builder.ins().jump(done_blk, &[ri.into()]);
            }
        }

        builder.switch_to_block(num_blk);
        let other_is_f64 = state.is_f64(builder, other);
        builder
            .ins()
            .brif(other_is_f64, float_blk, &[], deopt_blk, &[]);

        builder.switch_to_block(float_blk);
        let unboxed_f = if unboxed_is_u32 {
            builder.ins().fcvt_from_uint(types::F64, unboxed_i)
        } else {
            builder.ins().fcvt_from_sint(types::F64, unboxed_i)
        };
        let other_f = builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), other);
        let (fa, fb) = if unboxed_is_left {
            (unboxed_f, other_f)
        } else {
            (other_f, unboxed_f)
        };
        let rf = match fusion.op {
            WrappingOp::Add => builder.ins().fadd(fa, fb),
            WrappingOp::Sub => builder.ins().fsub(fa, fb),
            WrappingOp::Mul => builder.ins().fmul(fa, fb),
        };
        let ri = state.f64_to_i32_untagged(builder, rf);
        builder.ins().jump(done_blk, &[ri.into()]);

        builder.switch_to_block(deopt_blk);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(done_blk);
        out_param
    } else {
        let a = state.read_reg(builder, fusion.a, pc)?;
        let b = state.read_reg(builder, fusion.b, pc)?;
        let ia = state.is_int(builder, a);
        let ib = state.is_int(builder, b);
        let both_int = builder.ins().band(ia, ib);

        let fast_blk = builder.create_block();
        let num_blk = builder.create_block();
        let unbox_blk = builder.create_block();
        let float_blk = builder.create_block();
        let fa_param = builder.append_block_param(float_blk, types::F64);
        let fb_param = builder.append_block_param(float_blk, types::F64);
        let deopt_blk = builder.create_block();
        builder.set_cold_block(deopt_blk);
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I32);

        builder.ins().brif(both_int, fast_blk, &[], num_blk, &[]);

        builder.switch_to_block(fast_blk);
        let ai = builder.ins().ireduce(types::I32, a);
        let bi = builder.ins().ireduce(types::I32, b);
        match fusion.op {
            WrappingOp::Add => {
                let res = builder.ins().iadd(ai, bi);
                builder.ins().jump(done_blk, &[res.into()]);
            }
            WrappingOp::Sub => {
                let res = builder.ins().isub(ai, bi);
                builder.ins().jump(done_blk, &[res.into()]);
            }
            WrappingOp::Mul => {
                let (res_mul, overflow) = builder.ins().smul_overflow(ai, bi);
                let ovf_blk = builder.create_block();
                builder.set_cold_block(ovf_blk);
                builder
                    .ins()
                    .brif(overflow, ovf_blk, &[], done_blk, &[res_mul.into()]);

                builder.switch_to_block(ovf_blk);
                let fa = builder.ins().fcvt_from_sint(types::F64, ai);
                let fb = builder.ins().fcvt_from_sint(types::F64, bi);
                builder.ins().jump(float_blk, &[fa.into(), fb.into()]);
            }
        }

        builder.switch_to_block(num_blk);
        let na = state.is_number(builder, a);
        let nb = state.is_number(builder, b);
        let both_num = builder.ins().band(na, nb);
        builder.ins().brif(both_num, unbox_blk, &[], deopt_blk, &[]);

        builder.switch_to_block(unbox_blk);
        let unbox_known_num = |builder: &mut FunctionBuilder<'_>, v: Value| -> Value {
            let is_i = state.is_int(builder, v);
            let int_blk = builder.create_block();
            let f64_blk = builder.create_block();
            let cont_blk = builder.create_block();
            let out = builder.append_block_param(cont_blk, types::F64);
            builder.ins().brif(is_i, int_blk, &[], f64_blk, &[]);

            builder.switch_to_block(int_blk);
            let i32_val = builder.ins().ireduce(types::I32, v);
            let as_f64 = builder.ins().fcvt_from_sint(types::F64, i32_val);
            builder.ins().jump(cont_blk, &[as_f64.into()]);

            builder.switch_to_block(f64_blk);
            let raw_f64 = builder.ins().bitcast(types::F64, MemFlagsData::new(), v);
            builder.ins().jump(cont_blk, &[raw_f64.into()]);

            builder.switch_to_block(cont_blk);
            out
        };
        let fa = unbox_known_num(builder, a);
        let fb = unbox_known_num(builder, b);
        builder.ins().jump(float_blk, &[fa.into(), fb.into()]);

        builder.switch_to_block(float_blk);
        let rf = match fusion.op {
            WrappingOp::Add => builder.ins().fadd(fa_param, fb_param),
            WrappingOp::Sub => builder.ins().fsub(fa_param, fb_param),
            WrappingOp::Mul => builder.ins().fmul(fa_param, fb_param),
        };
        let ri = state.f64_to_i32_untagged(builder, rf);
        builder.ins().jump(done_blk, &[ri.into()]);

        builder.switch_to_block(deopt_blk);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(done_blk);
        out_param
    };
    if fusion.unsigned {
        if let Some(dst_var) = state.active_u32_var(fusion.dst) {
            builder.def_var(dst_var, res_i);
        } else {
            let boxed = state.box_u32(builder, res_i);
            state.write_reg(builder, fusion.dst, boxed, fusion.end_pc as u32)?;
        }
    } else if let Some(dst_var) = state.active_i32_var(fusion.dst) {
        builder.def_var(dst_var, res_i);
    } else {
        let boxed = state.box_i32(builder, res_i);
        state.write_reg(builder, fusion.dst, boxed, fusion.end_pc as u32)?;
    }
    Some(false)
}

fn emit_arith(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    kind: ArithKind,
) -> Option<bool> {
    if matches!(
        kind,
        ArithKind::Add | ArithKind::Sub | ArithKind::Mul | ArithKind::Div
    ) {
        let a_f64 = state
            .active_f64_var(a_reg)
            .map(|v| builder.use_var(v))
            .or_else(|| state.get_local_f64(a_reg));
        let b_f64 = state
            .active_f64_var(b_reg)
            .map(|v| builder.use_var(v))
            .or_else(|| state.get_local_f64(b_reg));
        let a_i32 = state.active_i32_var(a_reg);
        let b_i32 = state.active_i32_var(b_reg);
        let a_u32 = state.active_u32_var(a_reg);
        let b_u32 = state.active_u32_var(b_reg);
        let dst_f64 = state.active_f64_var(dst);
        let can_local_f64 = state.val_var(dst as usize).is_some()
            && (dst as usize) < 64
            && !state.boxed_mask.get(dst as usize).copied().unwrap_or(true)
            && state.active_i32_var(dst).is_none()
            && state.active_u32_var(dst).is_none();
        if (a_f64.is_some()
            || b_f64.is_some()
            || dst_f64.is_some()
            || (kind == ArithKind::Div && (a_u32.is_some() || b_u32.is_some())))
            && (a_f64.is_some() || a_i32.is_some() || a_u32.is_some())
            && (b_f64.is_some() || b_i32.is_some() || b_u32.is_some())
            && (dst_f64.is_some() || can_local_f64)
        {
            let fa = if let Some(v) = a_f64 {
                v
            } else if let Some(v) = a_u32 {
                let uv = builder.use_var(v);
                builder.ins().fcvt_from_uint(types::F64, uv)
            } else {
                let v = a_i32?;
                let iv = builder.use_var(v);
                builder.ins().fcvt_from_sint(types::F64, iv)
            };
            let fb = if let Some(v) = b_f64 {
                v
            } else if let Some(v) = b_u32 {
                let uv = builder.use_var(v);
                builder.ins().fcvt_from_uint(types::F64, uv)
            } else {
                let v = b_i32?;
                let iv = builder.use_var(v);
                builder.ins().fcvt_from_sint(types::F64, iv)
            };
            let fres = match kind {
                ArithKind::Add => builder.ins().fadd(fa, fb),
                ArithKind::Sub => builder.ins().fsub(fa, fb),
                ArithKind::Mul => builder.ins().fmul(fa, fb),
                ArithKind::Div => builder.ins().fdiv(fa, fb),
                ArithKind::Mod => return None,
            };
            if let Some(dv) = dst_f64 {
                builder.def_var(dv, fres);
            } else {
                state.set_local_f64(dst, fres);
            }
            return Some(false);
        }
        // When one operand is already an unboxed f64 and the op always deopts
        // on non-numbers (Sub/Mul/Div), unbox the other operand once and cache
        // it in `local_f64` so subsequent uses stay unboxed.
        if matches!(kind, ArithKind::Sub | ArithKind::Mul | ArithKind::Div)
            && (a_f64.is_some() ^ b_f64.is_some())
            && (dst_f64.is_some() || can_local_f64)
        {
            let (fa, fb) = if let Some(fa) = a_f64 {
                let b_val = state.read_reg(builder, b_reg, pc)?;
                state.unbox_number_to_var(builder, b_val, state.tmp_f64_b, pc);
                let fb = builder.use_var(state.tmp_f64_b);
                if (b_reg as usize) < 64
                    && !state
                        .boxed_mask
                        .get(b_reg as usize)
                        .copied()
                        .unwrap_or(true)
                    && state.active_i32_var(b_reg).is_none()
                    && state.active_f64_var(b_reg).is_none()
                {
                    state.set_local_f64_clean(b_reg, fb);
                }
                (fa, fb)
            } else {
                let fb = b_f64?;
                let a_val = state.read_reg(builder, a_reg, pc)?;
                state.unbox_number_to_var(builder, a_val, state.tmp_f64_a, pc);
                let fa = builder.use_var(state.tmp_f64_a);
                if (a_reg as usize) < 64
                    && !state
                        .boxed_mask
                        .get(a_reg as usize)
                        .copied()
                        .unwrap_or(true)
                    && state.active_i32_var(a_reg).is_none()
                    && state.active_f64_var(a_reg).is_none()
                {
                    state.set_local_f64_clean(a_reg, fa);
                }
                (fa, fb)
            };
            let fres = match kind {
                ArithKind::Sub => builder.ins().fsub(fa, fb),
                ArithKind::Mul => builder.ins().fmul(fa, fb),
                ArithKind::Div => builder.ins().fdiv(fa, fb),
                _ => return None,
            };
            if let Some(dv) = dst_f64 {
                builder.def_var(dv, fres);
            } else {
                state.set_local_f64(dst, fres);
            }
            return Some(false);
        }
    }

    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;

    let float_blk = builder.create_block();
    let done_blk = builder.create_block();

    if matches!(
        kind,
        ArithKind::Add | ArithKind::Sub | ArithKind::Mul | ArithKind::Mod
    ) {
        let both_int = {
            let ia = state.is_int(builder, a);
            let ib = state.is_int(builder, b);
            builder.ins().band(ia, ib)
        };
        let int_blk = builder.create_block();
        builder.ins().brif(both_int, int_blk, &[], float_blk, &[]);

        builder.switch_to_block(int_blk);
        let ai = builder.ins().ireduce(types::I32, a);
        let bi = builder.ins().ireduce(types::I32, b);
        let ok_i = builder.create_block();
        let res_i = if matches!(kind, ArithKind::Mod) {
            let bi_zero = builder.ins().icmp_imm_s(IntCC::Equal, bi, 0);
            let ai_min = builder.ins().icmp_imm_s(IntCC::Equal, ai, i32::MIN as i64);
            let bi_neg1 = builder.ins().icmp_imm_s(IntCC::Equal, bi, -1);
            let min_neg1 = builder.ins().band(ai_min, bi_neg1);
            let bad_div = builder.ins().bor(bi_zero, min_neg1);
            let do_srem = builder.create_block();
            builder.ins().brif(bad_div, float_blk, &[], do_srem, &[]);

            builder.switch_to_block(do_srem);
            let rem = builder.ins().srem(ai, bi);
            let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, rem, 0);
            let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, ai, 0);
            let is_neg_zero = builder.ins().band(is_zero, is_neg);
            builder.ins().brif(is_neg_zero, float_blk, &[], ok_i, &[]);
            rem
        } else {
            let (res_i, overflow) = match kind {
                ArithKind::Add => builder.ins().sadd_overflow(ai, bi),
                ArithKind::Sub => builder.ins().ssub_overflow(ai, bi),
                ArithKind::Mul => builder.ins().smul_overflow(ai, bi),
                _ => (ai, builder.ins().iconst(types::I8, 1)),
            };
            if matches!(kind, ArithKind::Mul) {
                let check_neg_zero = builder.create_block();
                builder
                    .ins()
                    .brif(overflow, float_blk, &[], check_neg_zero, &[]);

                builder.switch_to_block(check_neg_zero);
                let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, res_i, 0);
                let either_or = builder.ins().bor(ai, bi);
                let has_neg = builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedLessThan, either_or, 0);
                let is_neg_zero = builder.ins().band(is_zero, has_neg);
                builder.ins().brif(is_neg_zero, float_blk, &[], ok_i, &[]);
            } else {
                builder.ins().brif(overflow, float_blk, &[], ok_i, &[]);
            }
            res_i
        };

        builder.switch_to_block(ok_i);
        let boxed = state.box_i32(builder, res_i);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_blk, &[]);
    } else {
        builder.ins().jump(float_blk, &[]);
    }

    builder.switch_to_block(float_blk);
    if matches!(kind, ArithKind::Add) {
        let both_num = {
            let na = state.is_number(builder, a);
            let nb = state.is_number(builder, b);
            builder.ins().band(na, nb)
        };
        let num_add_blk = builder.create_block();
        let slow_add_blk = builder.create_block();
        builder.set_cold_block(slow_add_blk);
        builder
            .ins()
            .brif(both_num, num_add_blk, &[], slow_add_blk, &[]);

        builder.switch_to_block(slow_add_blk);
        let both_bi = {
            let ba = state.is_bigint(builder, a);
            let bb = state.is_bigint(builder, b);
            builder.ins().band(ba, bb)
        };
        let bi_add_blk = builder.create_block();
        let add_slow_fallback_blk = builder.create_block();
        builder.set_cold_block(add_slow_fallback_blk);
        builder
            .ins()
            .brif(both_bi, bi_add_blk, &[], add_slow_fallback_blk, &[]);

        builder.switch_to_block(bi_add_blk);
        emit_bigint_binop_call(builder, state, pc, 0, a, b, add_slow_fallback_blk, done_blk)?;

        builder.switch_to_block(add_slow_fallback_blk);
        let str_add_slow_blk = builder.create_block();
        builder.set_cold_block(str_add_slow_blk);
        if state.optimize {
            let check_str_i32_blk = builder.create_block();
            let a_str = {
                let p = builder.ins().ushr_imm_s(a, 32);
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, p, STRING_HANDLE_PREFIX)
            };
            let b_str = {
                let p = builder.ins().ushr_imm_s(b, 32);
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, p, STRING_HANDLE_PREFIX)
            };
            let both_str = builder.ins().band(a_str, b_str);
            let str_str_blk = builder.create_block();
            builder
                .ins()
                .brif(both_str, str_str_blk, &[], check_str_i32_blk, &[]);

            builder.switch_to_block(str_str_blk);
            // Empty-string identity fast path (`len_a == 0 => b`, `len_b == 0 => a`).
            // Non-empty strings try the non-GC, non-flushing `add_str_str_leaf` helper first.
            let (_a_off, a_hdr) =
                emit_arena_kind_hdr(builder, state, a, STRING_HANDLE_PREFIX, str_add_slow_blk);
            let (_b_off, b_hdr) =
                emit_arena_kind_hdr(builder, state, b, STRING_HANDLE_PREFIX, str_add_slow_blk);
            let len_a = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), a_hdr, 12);
            let len_b = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), b_hdr, 12);
            let a_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 0);
            let b_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_b, 0);
            let any_empty = builder.ins().bor(a_empty, b_empty);
            let ret_empty_id_blk = builder.create_block();
            let str_str_leaf_blk = builder.create_block();
            builder
                .ins()
                .brif(any_empty, ret_empty_id_blk, &[], str_str_leaf_blk, &[]);

            builder.switch_to_block(ret_empty_id_blk);
            let empty_res = builder.ins().select(a_empty, b, a);
            builder.def_var(state.tmp_i64, empty_res);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(str_str_leaf_blk);
            let leaf_ss_fn =
                state.load_helper_fn(builder, offset_of!(JitHelpers, add_str_str_leaf));
            let leaf_ss_inst = builder.ins().call_indirect(
                state.sigs.add_slow,
                leaf_ss_fn,
                &[state.ctx_ptr, a, b],
            );
            let leaf_ss_res = *builder.inst_results(leaf_ss_inst).first()?;
            let leaf_ss_hit = builder.ins().icmp_imm_s(IntCC::NotEqual, leaf_ss_res, 0);
            let leaf_ss_ok_blk = builder.create_block();
            builder
                .ins()
                .brif(leaf_ss_hit, leaf_ss_ok_blk, &[], str_add_slow_blk, &[]);

            builder.switch_to_block(leaf_ss_ok_blk);
            builder.def_var(state.tmp_i64, leaf_ss_res);
            builder.ins().jump(done_blk, &[]);

            builder.switch_to_block(check_str_i32_blk);
            let b_int = state.is_int(builder, b);
            let a_str_b_int = builder.ins().band(a_str, b_int);
            let str_i32_leaf_blk = builder.create_block();
            builder
                .ins()
                .brif(a_str_b_int, str_i32_leaf_blk, &[], str_add_slow_blk, &[]);

            builder.switch_to_block(str_i32_leaf_blk);
            let leaf_si_fn =
                state.load_helper_fn(builder, offset_of!(JitHelpers, add_str_i32_leaf));
            let leaf_si_inst = builder.ins().call_indirect(
                state.sigs.add_slow,
                leaf_si_fn,
                &[state.ctx_ptr, a, b],
            );
            let leaf_si_res = *builder.inst_results(leaf_si_inst).first()?;
            let leaf_si_hit = builder.ins().icmp_imm_s(IntCC::NotEqual, leaf_si_res, 0);
            let leaf_si_ok_blk = builder.create_block();
            builder
                .ins()
                .brif(leaf_si_hit, leaf_si_ok_blk, &[], str_add_slow_blk, &[]);

            builder.switch_to_block(leaf_si_ok_blk);
            builder.def_var(state.tmp_i64, leaf_si_res);
            builder.ins().jump(done_blk, &[]);
        } else {
            builder.ins().jump(str_add_slow_blk, &[]);
        }

        builder.switch_to_block(str_add_slow_blk);
        runtime_ops::guard_window_operands(builder, state, pc, &[a, b]);
        let slow_res = runtime_ops::call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, add_slow),
            state.sigs.add_slow,
            &[state.ctx_ptr, a, b],
        )?;
        builder.def_var(state.tmp_i64, slow_res);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(num_add_blk);
    } else {
        let op_id = match kind {
            ArithKind::Add => 0,
            ArithKind::Sub => 1,
            ArithKind::Mul => 2,
            ArithKind::Div => 3,
            ArithKind::Mod => 4,
        };
        let both_num = {
            let na = state.is_number(builder, a);
            let nb = state.is_number(builder, b);
            builder.ins().band(na, nb)
        };
        let num_arith_blk = builder.create_block();
        let non_num_blk = builder.create_block();
        builder.set_cold_block(non_num_blk);
        builder
            .ins()
            .brif(both_num, num_arith_blk, &[], non_num_blk, &[]);

        builder.switch_to_block(non_num_blk);
        let both_bi = {
            let ba = state.is_bigint(builder, a);
            let bb = state.is_bigint(builder, b);
            builder.ins().band(ba, bb)
        };
        let bi_arith_blk = builder.create_block();
        let deopt_arith_blk = builder.create_block();
        builder.set_cold_block(deopt_arith_blk);
        builder
            .ins()
            .brif(both_bi, bi_arith_blk, &[], deopt_arith_blk, &[]);

        builder.switch_to_block(bi_arith_blk);
        emit_bigint_binop_call(builder, state, pc, op_id, a, b, deopt_arith_blk, done_blk)?;

        builder.switch_to_block(deopt_arith_blk);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(num_arith_blk);
    }
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fres = match kind {
        ArithKind::Add => builder.ins().fadd(fa, fb),
        ArithKind::Sub => builder.ins().fsub(fa, fb),
        ArithKind::Mul => builder.ins().fmul(fa, fb),
        ArithKind::Div => builder.ins().fdiv(fa, fb),
        ArithKind::Mod => {
            let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, float_mod));
            let inst = builder
                .ins()
                .call_indirect(state.sigs.float_mod, fn_ptr, &[fa, fb]);
            *builder.inst_results(inst).first()?
        }
    };
    if let Some(dv) = state.active_f64_var(dst) {
        builder.def_var(dv, fres);
        let after_blk = builder.create_block();
        builder.ins().jump(after_blk, &[]);

        builder.switch_to_block(done_blk);
        let out = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, out, pc + 1)?;
        builder.ins().jump(after_blk, &[]);

        builder.switch_to_block(after_blk);
        return Some(false);
    }
    let boxed_f = state.box_f64(builder, fres);
    builder.def_var(state.tmp_i64, boxed_f);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_inc_local(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    if let Some(dst_var) = state.active_i32_var(dst) {
        let ai = builder.use_var(dst_var);
        let one_i = builder.ins().iconst(types::I32, 1);
        if (dst as usize) < 64 && (state.active_no_overflow_inc_mask() & (1u64 << dst)) != 0 {
            let res_i = builder.ins().iadd(ai, one_i);
            builder.def_var(dst_var, res_i);
            return Some(false);
        }
        let (res_i, overflow) = builder.ins().sadd_overflow(ai, one_i);
        let ok_blk = builder.create_block();
        let ovf_blk = builder.create_block();
        builder.set_cold_block(ovf_blk);
        builder.ins().brif(overflow, ovf_blk, &[], ok_blk, &[]);
        builder.switch_to_block(ovf_blk);
        state.jump_deopt(builder, pc);
        builder.switch_to_block(ok_blk);
        builder.def_var(dst_var, res_i);
        return Some(false);
    }

    let a = state.read_reg(builder, dst, pc)?;
    let is_i = state.is_int(builder, a);
    let int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.ins().brif(is_i, int_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let one_i = builder.ins().iconst(types::I32, 1);
    let (res_i, overflow) = builder.ins().sadd_overflow(ai, one_i);
    let ok_i = builder.create_block();
    builder.ins().brif(overflow, float_blk, &[], ok_i, &[]);

    builder.switch_to_block(ok_i);
    let boxed = state.box_i32(builder, res_i);
    builder.def_var(state.tmp_i64, boxed);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(float_blk);
    emit_bigint_unary_guard(builder, state, pc, 17, a, done_blk)?;
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let one_bits = builder.ins().iconst(types::I64, 1.0_f64.to_bits() as i64);
    let one_f = builder
        .ins()
        .bitcast(types::F64, MemFlagsData::new(), one_bits);
    let fres = builder.ins().fadd(fa, one_f);
    let boxed_f = state.box_f64(builder, fres);
    builder.def_var(state.tmp_i64, boxed_f);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_dec_local(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    if let Some(dst_var) = state.active_i32_var(dst) {
        let ai = builder.use_var(dst_var);
        let one_i = builder.ins().iconst(types::I32, 1);
        let (res_i, overflow) = builder.ins().ssub_overflow(ai, one_i);
        let ok_blk = builder.create_block();
        let ovf_blk = builder.create_block();
        builder.set_cold_block(ovf_blk);
        builder.ins().brif(overflow, ovf_blk, &[], ok_blk, &[]);
        builder.switch_to_block(ovf_blk);
        state.jump_deopt(builder, pc);
        builder.switch_to_block(ok_blk);
        builder.def_var(dst_var, res_i);
        return Some(false);
    }

    let a = state.read_reg(builder, dst, pc)?;
    let is_i = state.is_int(builder, a);
    let int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.ins().brif(is_i, int_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let one_i = builder.ins().iconst(types::I32, 1);
    let (res_i, overflow) = builder.ins().ssub_overflow(ai, one_i);
    let ok_i = builder.create_block();
    builder.ins().brif(overflow, float_blk, &[], ok_i, &[]);

    builder.switch_to_block(ok_i);
    let boxed = state.box_i32(builder, res_i);
    builder.def_var(state.tmp_i64, boxed);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(float_blk);
    emit_bigint_unary_guard(builder, state, pc, 18, a, done_blk)?;
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let one_bits = builder.ins().iconst(types::I64, 1.0_f64.to_bits() as i64);
    let one_f = builder
        .ins()
        .bitcast(types::F64, MemFlagsData::new(), one_bits);
    let fres = builder.ins().fsub(fa, one_f);
    let boxed_f = state.box_f64(builder, fres);
    builder.def_var(state.tmp_i64, boxed_f);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_to_numeric(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    if let Some(src_var) = state.active_i32_var(src) {
        if dst == src {
            return Some(false);
        }
        let iv = builder.use_var(src_var);
        if let Some(dst_var) = state.active_i32_var(dst) {
            builder.def_var(dst_var, iv);
            return Some(false);
        }
        let boxed = state.box_i32(builder, iv);
        state.write_reg(builder, dst, boxed, pc + 1)?;
        return Some(false);
    }

    let a = state.read_reg(builder, src, pc)?;
    let is_num = state.is_number(builder, a);
    let is_bi = state.is_bigint(builder, a);
    let is_ok = builder.ins().bor(is_num, is_bi);
    let ok_blk = builder.create_block();
    let deopt_blk = builder.create_block();
    builder.set_cold_block(deopt_blk);
    builder.ins().brif(is_ok, ok_blk, &[], deopt_blk, &[]);

    builder.switch_to_block(deopt_blk);
    state.jump_deopt(builder, pc);

    builder.switch_to_block(ok_blk);
    if dst != src {
        state.write_reg(builder, dst, a, pc + 1)?;
    }
    Some(false)
}

#[derive(Clone, Copy)]
enum BitOp {
    And,
    Or,
    Xor,
    Shl,
    Shr,
    UShr,
}

#[allow(clippy::too_many_arguments)]
fn emit_bigint_binop_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op_id: u32,
    a: Value,
    b: Value,
    fallback_blk: Block,
    done_blk: Block,
) -> Option<()> {
    let op_v = builder.ins().iconst(types::I32, i64::from(op_id));
    let res = runtime_ops::call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, bigint_binop),
        state.sigs.bigint_binop,
        &[state.ctx_ptr, op_v, a, b],
    )?;
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, res, TAG_EMPTY);
    let ok_blk = builder.create_block();
    builder.ins().brif(is_empty, fallback_blk, &[], ok_blk, &[]);
    builder.switch_to_block(ok_blk);
    builder.def_var(state.tmp_i64, res);
    builder.ins().jump(done_blk, &[]);
    Some(())
}

/// Handles a `BigInt` operand of a unary operator.
///
/// A `BigInt` `a` is evaluated by the helper into `tmp_i64` and jumps to `done_blk`. The builder
/// is left in the block for every other value of `a`.
fn emit_bigint_unary_guard(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op_id: u32,
    a: Value,
    done_blk: Block,
) -> Option<()> {
    let is_bi = state.is_bigint(builder, a);
    let bi_blk = builder.create_block();
    let deopt_blk = builder.create_block();
    builder.set_cold_block(deopt_blk);
    let other_blk = builder.create_block();
    builder.ins().brif(is_bi, bi_blk, &[], other_blk, &[]);

    builder.switch_to_block(bi_blk);
    emit_bigint_binop_call(builder, state, pc, op_id, a, a, deopt_blk, done_blk)?;

    builder.switch_to_block(deopt_blk);
    state.jump_deopt(builder, pc);

    builder.switch_to_block(other_blk);
    Some(())
}

fn emit_bitwise(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    op: BitOp,
) -> Option<bool> {
    let bi_op_id = match op {
        BitOp::And => Some(5u32),
        BitOp::Or => Some(6u32),
        BitOp::Xor => Some(7u32),
        BitOp::Shl => Some(8u32),
        BitOp::Shr => Some(9u32),
        BitOp::UShr => None,
    };
    if let Some(op_id) = bi_op_id
        && state.active_i32_var(dst).is_none()
        && state.active_u32_var(dst).is_none()
        && state.active_i32_var(a_reg).is_none()
        && state.active_u32_var(a_reg).is_none()
        && state.active_f64_var(a_reg).is_none()
        && state.get_local_f64(a_reg).is_none()
        && state.active_i32_var(b_reg).is_none()
        && state.active_u32_var(b_reg).is_none()
        && state.active_f64_var(b_reg).is_none()
        && state.get_local_f64(b_reg).is_none()
    {
        let a = state.read_reg(builder, a_reg, pc)?;
        let b = state.read_reg(builder, b_reg, pc)?;
        let both_bi = {
            let ba = state.is_bigint(builder, a);
            let bb = state.is_bigint(builder, b);
            builder.ins().band(ba, bb)
        };
        let bi_blk = builder.create_block();
        let num_blk = builder.create_block();
        let deopt_blk = builder.create_block();
        builder.set_cold_block(deopt_blk);
        let done_blk = builder.create_block();
        builder.ins().brif(both_bi, bi_blk, &[], num_blk, &[]);

        builder.switch_to_block(bi_blk);
        emit_bigint_binop_call(builder, state, pc, op_id, a, b, deopt_blk, done_blk)?;

        builder.switch_to_block(deopt_blk);
        state.jump_deopt(builder, pc);

        builder.switch_to_block(num_blk);
        let ai = state.unbox_to_i32_or_deopt(builder, a, pc);
        let bi = state.unbox_to_i32_or_deopt(builder, b, pc);
        let res = match op {
            BitOp::And => builder.ins().band(ai, bi),
            BitOp::Or => builder.ins().bor(ai, bi),
            BitOp::Xor => builder.ins().bxor(ai, bi),
            BitOp::Shl => {
                let mask = builder.ins().iconst(types::I32, 31);
                let sh = builder.ins().band(bi, mask);
                builder.ins().ishl(ai, sh)
            }
            BitOp::Shr => {
                let mask = builder.ins().iconst(types::I32, 31);
                let sh = builder.ins().band(bi, mask);
                builder.ins().sshr(ai, sh)
            }
            BitOp::UShr => return None,
        };
        let boxed = state.box_i32(builder, res);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let out = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, out, pc + 1)?;
        return Some(false);
    }

    let ai = state.unbox_active_to_i32(builder, a_reg, pc)?;
    let bi = state.unbox_active_to_i32(builder, b_reg, pc)?;
    let res_i = match op {
        BitOp::And => Some(builder.ins().band(ai, bi)),
        BitOp::Or => Some(builder.ins().bor(ai, bi)),
        BitOp::Xor => Some(builder.ins().bxor(ai, bi)),
        BitOp::Shl => {
            let mask = builder.ins().iconst(types::I32, 31);
            let sh = builder.ins().band(bi, mask);
            Some(builder.ins().ishl(ai, sh))
        }
        BitOp::Shr => {
            let mask = builder.ins().iconst(types::I32, 31);
            let sh = builder.ins().band(bi, mask);
            Some(builder.ins().sshr(ai, sh))
        }
        BitOp::UShr => None,
    };
    if let Some(res) = res_i {
        if let Some(dst_var) = state.active_i32_var(dst) {
            builder.def_var(dst_var, res);
        } else {
            let boxed = state.box_i32(builder, res);
            state.write_reg(builder, dst, boxed, pc + 1)?;
        }
        return Some(false);
    }

    let mask = builder.ins().iconst(types::I32, 31);
    let sh = builder.ins().band(bi, mask);
    let res = builder.ins().ushr(ai, sh);
    if let Some(dst_u32) = state.active_u32_var(dst) {
        builder.def_var(dst_u32, res);
        return Some(false);
    }
    let boxed = state.box_u32(builder, res);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

fn emit_pos(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    if let Some(dst_f64) = state.active_f64_var(dst) {
        if let Some(src_f64) = state.active_f64_var(src) {
            let f = builder.use_var(src_f64);
            builder.def_var(dst_f64, f);
            return Some(false);
        }
        if let Some(src_i32) = state.active_i32_var(src) {
            let iv = builder.use_var(src_i32);
            let f = builder.ins().fcvt_from_sint(types::F64, iv);
            builder.def_var(dst_f64, f);
            return Some(false);
        }
        if let Some(src_u32) = state.active_u32_var(src) {
            let uv = builder.use_var(src_u32);
            let f = builder.ins().fcvt_from_uint(types::F64, uv);
            builder.def_var(dst_f64, f);
            return Some(false);
        }
    }
    let a = state.read_reg(builder, src, pc)?;
    if let Some(dv) = state.active_f64_var(dst) {
        state.unbox_number_to_var(builder, a, dv, pc);
        return Some(false);
    }
    let is_num = state.is_number(builder, a);
    let num_blk = builder.create_block();
    let non_num_blk = builder.create_block();
    let bool_blk = builder.create_block();
    let non_bool_blk = builder.create_block();
    let null_blk = builder.create_block();
    let deopt_here = builder.create_block();
    builder.set_cold_block(deopt_here);
    let ok_blk = builder.create_block();
    builder.ins().brif(is_num, num_blk, &[], non_num_blk, &[]);

    builder.switch_to_block(num_blk);
    builder.def_var(state.tmp_i64, a);
    builder.ins().jump(ok_blk, &[]);

    builder.switch_to_block(non_num_blk);
    let is_b = state.is_bool(builder, a);
    builder.ins().brif(is_b, bool_blk, &[], non_bool_blk, &[]);

    builder.switch_to_block(bool_blk);
    let one = builder.ins().iconst(types::I64, 1);
    let bit = builder.ins().band(a, one);
    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
    let bool_int = builder.ins().bor(tag_int, bit);
    builder.def_var(state.tmp_i64, bool_int);
    builder.ins().jump(ok_blk, &[]);

    builder.switch_to_block(non_bool_blk);
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, a, TAG_NULL);
    builder.ins().brif(is_null, null_blk, &[], deopt_here, &[]);

    builder.switch_to_block(null_blk);
    let zero_int = builder.ins().iconst(types::I64, TAG_INT);
    builder.def_var(state.tmp_i64, zero_int);
    builder.ins().jump(ok_blk, &[]);

    builder.switch_to_block(deopt_here);
    state.jump_deopt(builder, pc);

    builder.switch_to_block(ok_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_bit_not(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    if state.active_i32_var(dst).is_none()
        && state.active_u32_var(dst).is_none()
        && state.active_i32_var(src).is_none()
        && state.active_u32_var(src).is_none()
        && state.active_f64_var(src).is_none()
    {
        let a = state.read_reg(builder, src, pc)?;
        let done_blk = builder.create_block();
        emit_bigint_unary_guard(builder, state, pc, 16, a, done_blk)?;
        let ai = state.unbox_to_i32_or_deopt(builder, a, pc);
        let res = builder.ins().bnot(ai);
        let boxed = state.box_i32(builder, res);
        builder.def_var(state.tmp_i64, boxed);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let out = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, out, pc + 1)?;
        return Some(false);
    }
    let ai = state.unbox_active_to_i32(builder, src, pc)?;
    let res = builder.ins().bnot(ai);
    if let Some(dst_var) = state.active_i32_var(dst) {
        builder.def_var(dst_var, res);
    } else {
        let boxed = state.box_i32(builder, res);
        state.write_reg(builder, dst, boxed, pc + 1)?;
    }
    Some(false)
}

fn emit_neg(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    if let Some(src_f64) = state.active_f64_var(src) {
        let fa = builder.use_var(src_f64);
        let neg_f = builder.ins().fneg(fa);
        if let Some(dst_f64) = state.active_f64_var(dst) {
            builder.def_var(dst_f64, neg_f);
        } else {
            let boxed = state.box_f64(builder, neg_f);
            state.write_reg(builder, dst, boxed, pc + 1)?;
        }
        return Some(false);
    }
    let a = state.read_reg(builder, src, pc)?;
    if let Some(dv) = state.active_f64_var(dst) {
        state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
        let fa = builder.use_var(state.tmp_f64_a);
        let neg_f = builder.ins().fneg(fa);
        builder.def_var(dv, neg_f);
        return Some(false);
    }
    let done_blk = builder.create_block();
    let int_blk = builder.create_block();
    let int_ok_blk = builder.create_block();
    let non_int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let is_i = state.is_int(builder, a);
    builder.ins().brif(is_i, int_blk, &[], non_int_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let not_zero = builder.ins().icmp_imm_s(IntCC::NotEqual, ai, 0);
    let not_min = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, ai, i64::from(i32::MIN));
    let safe_int = builder.ins().band(not_zero, not_min);
    builder
        .ins()
        .brif(safe_int, int_ok_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_ok_blk);
    let neg_i = builder.ins().ineg(ai);
    let boxed_i = state.box_i32(builder, neg_i);
    builder.def_var(state.tmp_i64, boxed_i);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(non_int_blk);
    emit_bigint_unary_guard(builder, state, pc, 15, a, done_blk)?;
    builder.ins().jump(float_blk, &[]);

    builder.switch_to_block(float_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let neg_f = builder.ins().fneg(fa);
    let boxed = state.box_f64(builder, neg_f);
    builder.def_var(state.tmp_i64, boxed);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let out = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

fn emit_not(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let a = state.read_reg(builder, src, pc)?;
    state.eval_truthy_to_var(builder, a, pc);
    let truthy = builder.use_var(state.tmp_bool);
    let falsy = builder.ins().bxor_imm_u(truthy, 1);
    let boxed = state.box_bool(builder, falsy);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

fn num_cmp_parts(op: OpCode) -> Option<(u16, u16, u16, IntCC, FloatCC)> {
    match op {
        OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
            Some((dst, a, b, IntCC::SignedLessThan, FloatCC::LessThan))
        }
        OpCode::LtEq { dst, a, b } => Some((
            dst,
            a,
            b,
            IntCC::SignedLessThanOrEqual,
            FloatCC::LessThanOrEqual,
        )),
        OpCode::Gt { dst, a, b } => {
            Some((dst, a, b, IntCC::SignedGreaterThan, FloatCC::GreaterThan))
        }
        OpCode::GtEq { dst, a, b } => Some((
            dst,
            a,
            b,
            IntCC::SignedGreaterThanOrEqual,
            FloatCC::GreaterThanOrEqual,
        )),
        _ => None,
    }
}

fn branch_parts(op: OpCode) -> Option<(u16, u32, bool)> {
    match op {
        OpCode::JumpIfFalse { cond, target } => Some((cond, target, false)),
        OpCode::JumpIfTrue { cond, target } => Some((cond, target, true)),
        _ => None,
    }
}

/// Compares two `BigInt` operands into `tmp_bool` and jumps to `done_blk`.
///
/// The helper never allocates for comparisons, so no register flush is needed.
#[allow(clippy::too_many_arguments)]
fn emit_bigint_cmp_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op_id: u32,
    a: Value,
    b: Value,
    done_blk: Block,
) -> Option<()> {
    let op_v = builder.ins().iconst(types::I32, i64::from(op_id));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, bigint_binop));
    let inst = builder.ins().call_indirect(
        state.sigs.bigint_binop,
        fn_ptr,
        &[state.ctx_ptr, op_v, a, b],
    );
    let res = *builder.inst_results(inst).first()?;
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, res, TAG_EMPTY);
    let ok_blk = builder.create_block();
    let deopt_blk = builder.create_block();
    builder.set_cold_block(deopt_blk);
    builder.ins().brif(is_empty, deopt_blk, &[], ok_blk, &[]);

    builder.switch_to_block(deopt_blk);
    state.jump_deopt(builder, pc);

    builder.switch_to_block(ok_blk);
    let flag = builder.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
    builder.def_var(state.tmp_bool, flag);
    builder.ins().jump(done_blk, &[]);
    Some(())
}

#[allow(clippy::too_many_arguments)]
fn emit_num_cmp_flag(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    a_reg: u16,
    b_reg: u16,
    icc: IntCC,
    fcc: FloatCC,
) -> Option<Value> {
    if let (Some(av), Some(bv)) = (state.active_i32_var(a_reg), state.active_i32_var(b_reg)) {
        let ai = builder.use_var(av);
        let bi = builder.use_var(bv);
        return Some(builder.ins().icmp(icc, ai, bi));
    }
    if let (Some(av), Some(bv)) = (state.active_u32_var(a_reg), state.active_u32_var(b_reg)) {
        let au = builder.use_var(av);
        let bu = builder.use_var(bv);
        return Some(builder.ins().icmp(icc.unsigned(), au, bu));
    }
    let a_f64 = state.active_f64_var(a_reg);
    let b_f64 = state.active_f64_var(b_reg);
    let a_i32 = state.active_i32_var(a_reg);
    let b_i32 = state.active_i32_var(b_reg);
    let a_u32 = state.active_u32_var(a_reg);
    let b_u32 = state.active_u32_var(b_reg);
    if (a_f64.is_some() || b_f64.is_some() || a_u32.is_some() || b_u32.is_some())
        && (a_f64.is_some() || a_i32.is_some() || a_u32.is_some())
        && (b_f64.is_some() || b_i32.is_some() || b_u32.is_some())
    {
        let fa = if let Some(v) = a_f64 {
            builder.use_var(v)
        } else if let Some(v) = a_u32 {
            let uv = builder.use_var(v);
            builder.ins().fcvt_from_uint(types::F64, uv)
        } else {
            let v = a_i32?;
            let iv = builder.use_var(v);
            builder.ins().fcvt_from_sint(types::F64, iv)
        };
        let fb = if let Some(v) = b_f64 {
            builder.use_var(v)
        } else if let Some(v) = b_u32 {
            let uv = builder.use_var(v);
            builder.ins().fcvt_from_uint(types::F64, uv)
        } else {
            let v = b_i32?;
            let iv = builder.use_var(v);
            builder.ins().fcvt_from_sint(types::F64, iv)
        };
        return Some(builder.ins().fcmp(fcc, fa, fb));
    }

    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;
    let both_int = {
        let ia = state.is_int(builder, a);
        let ib = state.is_int(builder, b);
        builder.ins().band(ia, ib)
    };
    let int_blk = builder.create_block();
    let float_blk = builder.create_block();
    let done_blk = builder.create_block();
    builder.ins().brif(both_int, int_blk, &[], float_blk, &[]);

    builder.switch_to_block(int_blk);
    let ai = builder.ins().ireduce(types::I32, a);
    let bi = builder.ins().ireduce(types::I32, b);
    let icmp = builder.ins().icmp(icc, ai, bi);
    builder.def_var(state.tmp_bool, icmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(float_blk);
    let op_id = match fcc {
        FloatCC::LessThan => 10,
        FloatCC::LessThanOrEqual => 11,
        FloatCC::GreaterThan => 12,
        FloatCC::GreaterThanOrEqual => 13,
        _ => return None,
    };
    let both_bi = {
        let ba = state.is_bigint(builder, a);
        let bb = state.is_bigint(builder, b);
        builder.ins().band(ba, bb)
    };
    let bi_blk = builder.create_block();
    let num_blk = builder.create_block();
    builder.ins().brif(both_bi, bi_blk, &[], num_blk, &[]);

    builder.switch_to_block(bi_blk);
    emit_bigint_cmp_call(builder, state, pc, op_id, a, b, done_blk)?;

    builder.switch_to_block(num_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fcmp = builder.ins().fcmp(fcc, fa, fb);
    builder.def_var(state.tmp_bool, fcmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    Some(builder.use_var(state.tmp_bool))
}

#[allow(clippy::too_many_arguments)]
fn emit_num_cmp(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    icc: IntCC,
    fcc: FloatCC,
) -> Option<bool> {
    let flag = emit_num_cmp_flag(builder, state, pc, a_reg, b_reg, icc, fcc)?;
    let boxed = state.box_bool(builder, flag);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

#[allow(clippy::too_many_arguments)]
fn emit_fused_num_cmp_branch(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    a_reg: u16,
    b_reg: u16,
    icc: IntCC,
    fcc: FloatCC,
    target: u32,
    jump_on_true: bool,
) -> Option<bool> {
    let flag = emit_num_cmp_flag(builder, state, pc, a_reg, b_reg, icc, fcc)?;
    let take = if jump_on_true {
        flag
    } else {
        builder.ins().bxor_imm_u(flag, 1)
    };
    emit_cond_branch_with_loop_edges(builder, state, pc + 1, blocks, next_block, take, target)
}

/// Compares two equal-length non-empty strings inline when both have cached
/// flat ASCII data pointers and `len <= 8`. Branches to `eq_blk`, `ne_blk`,
/// or `fallback_blk` (when either string is non-flat/non-ASCII or `len > 8`).
#[allow(clippy::too_many_arguments)]
fn emit_inline_flat_ascii_str_eq(
    builder: &mut FunctionBuilder<'_>,
    _state: &IrState<'_>,
    a_hdr: Value,
    b_hdr: Value,
    len: Value,
    eq_blk: Block,
    ne_blk: Block,
    fallback_blk: Block,
) {
    // Fast 3-instruction compare for 1..=8 byte packed ASCII strings (Inline/Flat/Shared/Sliced).
    // Longer packed ASCII inline strings (`9..=30` bytes) fall through to `str_eq`.
    let flags_a = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), a_hdr, 7);
    let flags_b = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), b_hdr, 7);
    let both_flags = builder.ins().band(flags_a, flags_b);
    let packed_bit = builder.ins().band_imm_s(
        both_flags,
        i64::from(crate::heap::STR_FLAG_PACKED_ASCII.bits()),
    );
    let both_packed = builder.ins().icmp_imm_s(IntCC::NotEqual, packed_bit, 0);
    let len_le8 = builder
        .ins()
        .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, len, 8);
    let fast_ok = builder.ins().band(both_packed, len_le8);
    let packed_blk = builder.create_block();
    builder
        .ins()
        .brif(fast_ok, packed_blk, &[], fallback_blk, &[]);

    builder.switch_to_block(packed_blk);
    let word_off = (crate::heap::STR_DATA_PTR_OFFSET * 8) as i32;
    let wa = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), a_hdr, word_off);
    let wb = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), b_hdr, word_off);
    let weq = builder.ins().icmp(IntCC::Equal, wa, wb);
    builder.ins().brif(weq, eq_blk, &[], ne_blk, &[]);
}

#[allow(clippy::too_many_arguments)]
fn emit_eq(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a_reg: u16,
    b_reg: u16,
    negate: bool,
    strict: bool,
) -> Option<bool> {
    let a = state.read_reg(builder, a_reg, pc)?;
    let b = state.read_reg(builder, b_reg, pc)?;

    let both_num = {
        let na = state.is_number(builder, a);
        let nb = state.is_number(builder, b);
        builder.ins().band(na, nb)
    };
    let num_blk = builder.create_block();
    let other_blk = builder.create_block();
    let simple_blk = builder.create_block();
    let done_blk = builder.create_block();

    builder.ins().brif(both_num, num_blk, &[], other_blk, &[]);

    builder.switch_to_block(num_blk);
    let both_int = {
        let ia = state.is_int(builder, a);
        let ib = state.is_int(builder, b);
        builder.ins().band(ia, ib)
    };
    let num_int_blk = builder.create_block();
    let num_f64_blk = builder.create_block();
    builder
        .ins()
        .brif(both_int, num_int_blk, &[], num_f64_blk, &[]);

    builder.switch_to_block(num_int_blk);
    let icc = if negate {
        IntCC::NotEqual
    } else {
        IntCC::Equal
    };
    let icmp = builder.ins().icmp(icc, a, b);
    builder.def_var(state.tmp_bool, icmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(num_f64_blk);
    state.unbox_number_to_var(builder, a, state.tmp_f64_a, pc);
    state.unbox_number_to_var(builder, b, state.tmp_f64_b, pc);
    let fa = builder.use_var(state.tmp_f64_a);
    let fb = builder.use_var(state.tmp_f64_b);
    let fcc = if negate {
        FloatCC::NotEqual
    } else {
        FloatCC::Equal
    };
    let fcmp = builder.ins().fcmp(fcc, fa, fb);
    builder.def_var(state.tmp_bool, fcmp);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(other_blk);
    if strict {
        let same_bits = builder.ins().icmp(IntCC::Equal, a, b);
        let eq_blk = builder.create_block();
        let diff_blk = builder.create_block();
        builder.ins().brif(same_bits, eq_blk, &[], diff_blk, &[]);

        builder.switch_to_block(eq_blk);
        let res_eq = builder.ins().iconst(types::I8, i64::from(!negate));
        builder.def_var(state.tmp_bool, res_eq);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(diff_blk);
        let ah = state.is_handle(builder, a);
        let bh = state.is_handle(builder, b);
        let ak = state.handle_kind(builder, a);
        let bk = state.handle_kind(builder, b);
        let str_k = i64::from(crate::value::HeapKind::String as u8);
        let bi_k = i64::from(crate::value::HeapKind::BigInt as u8);
        let a_str = {
            let k = builder.ins().icmp_imm_s(IntCC::Equal, ak, str_k);
            builder.ins().band(ah, k)
        };
        let b_str = {
            let k = builder.ins().icmp_imm_s(IntCC::Equal, bk, str_k);
            builder.ins().band(bh, k)
        };
        let both_str = builder.ins().band(a_str, b_str);
        let str_blk = builder.create_block();
        let c_bi = builder.create_block();
        builder.ins().brif(both_str, str_blk, &[], c_bi, &[]);

        builder.switch_to_block(str_blk);
        let str_call_blk = builder.create_block();
        let str_ne_blk = builder.create_block();
        let str_eq_blk = builder.create_block();
        let (_a_off, a_hdr) =
            emit_arena_kind_hdr(builder, state, a, STRING_HANDLE_PREFIX, str_call_blk);
        let (_b_off, b_hdr) =
            emit_arena_kind_hdr(builder, state, b, STRING_HANDLE_PREFIX, str_call_blk);
        let len_a = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), a_hdr, 12);
        let len_b = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), b_hdr, 12);
        let same_len = builder.ins().icmp(IntCC::Equal, len_a, len_b);
        let str_same_len_blk = builder.create_block();
        builder
            .ins()
            .brif(same_len, str_same_len_blk, &[], str_ne_blk, &[]);

        builder.switch_to_block(str_same_len_blk);
        let len_zero = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 0);
        let str_nz_blk = builder.create_block();
        builder
            .ins()
            .brif(len_zero, str_eq_blk, &[], str_nz_blk, &[]);

        builder.switch_to_block(str_nz_blk);
        emit_inline_flat_ascii_str_eq(
            builder,
            state,
            a_hdr,
            b_hdr,
            len_a,
            str_eq_blk,
            str_ne_blk,
            str_call_blk,
        );

        builder.switch_to_block(str_ne_blk);
        let res_str_ne = builder.ins().iconst(types::I8, i64::from(negate));
        builder.def_var(state.tmp_bool, res_str_ne);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(str_eq_blk);
        let res_str_eq = builder.ins().iconst(types::I8, i64::from(!negate));
        builder.def_var(state.tmp_bool, res_str_eq);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(str_call_blk);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, str_eq));
        let inst = builder
            .ins()
            .call_indirect(state.sigs.str_eq, fn_ptr, &[state.ctx_ptr, a, b]);
        let eq_i32 = builder.inst_results(inst)[0];
        let s_eq = builder.ins().icmp_imm_s(IntCC::NotEqual, eq_i32, 0);
        let s_cmp = if negate {
            builder.ins().bxor_imm_u(s_eq, 1)
        } else {
            s_eq
        };
        builder.def_var(state.tmp_bool, s_cmp);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(c_bi);
        let a_bi = {
            let k = builder.ins().icmp_imm_s(IntCC::Equal, ak, bi_k);
            builder.ins().band(ah, k)
        };
        let b_bi = {
            let k = builder.ins().icmp_imm_s(IntCC::Equal, bk, bi_k);
            builder.ins().band(bh, k)
        };
        // A `BigInt` is never strictly equal to a value of another type.
        let both_bi = builder.ins().band(a_bi, b_bi);
        let bi_eq_blk = builder.create_block();
        builder.ins().brif(both_bi, bi_eq_blk, &[], simple_blk, &[]);

        builder.switch_to_block(bi_eq_blk);
        if negate {
            let ne_blk = builder.create_block();
            emit_bigint_cmp_call(builder, state, pc, 14, a, b, ne_blk)?;
            builder.switch_to_block(ne_blk);
            let eq = builder.use_var(state.tmp_bool);
            let ne = builder.ins().bxor_imm_u(eq, 1);
            builder.def_var(state.tmp_bool, ne);
            builder.ins().jump(done_blk, &[]);
        } else {
            emit_bigint_cmp_call(builder, state, pc, 14, a, b, done_blk)?;
        }

        builder.switch_to_block(simple_blk);
        let res_ne = builder.ins().iconst(types::I8, i64::from(negate));
        builder.def_var(state.tmp_bool, res_ne);
        builder.ins().jump(done_blk, &[]);
    } else {
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let after_blk = builder.create_block();
        let non_null_blk = builder.create_block();
        let one_null_blk = builder.create_block();
        let handle_blk = builder.create_block();
        let handle_diff_blk = builder.create_block();
        let non_handle_blk = builder.create_block();
        let ret_true_blk = builder.create_block();
        let ret_false_blk = builder.create_block();

        let an = state.is_nullish(builder, a);
        let bn = state.is_nullish(builder, b);
        let any_n = builder.ins().bor(an, bn);
        builder
            .ins()
            .brif(any_n, simple_blk, &[], non_null_blk, &[]);

        builder.switch_to_block(simple_blk);
        let both_n = builder.ins().band(an, bn);
        builder
            .ins()
            .brif(both_n, ret_true_blk, &[], one_null_blk, &[]);

        // Exactly one operand is nullish: equal only if the other is [[IsHTMLDDA]] (NativeFn).
        builder.switch_to_block(one_null_blk);
        let non_n = builder.ins().select(an, b, a);
        let non_n_h = state.is_handle(builder, non_n);
        let non_n_k = state.handle_kind(builder, non_n);
        let is_native_k = builder.ins().icmp_imm_s(
            IntCC::Equal,
            non_n_k,
            i64::from(crate::value::HeapKind::NativeFn as u8),
        );
        let maybe_dda = builder.ins().band(non_n_h, is_native_k);
        builder
            .ins()
            .brif(maybe_dda, slow_blk, &[], ret_false_blk, &[]);

        builder.switch_to_block(non_null_blk);
        let ah = state.is_handle(builder, a);
        let bh = state.is_handle(builder, b);
        let both_h = builder.ins().band(ah, bh);
        builder
            .ins()
            .brif(both_h, handle_blk, &[], non_handle_blk, &[]);

        builder.switch_to_block(handle_blk);
        let same_h = builder.ins().icmp(IntCC::Equal, a, b);
        builder
            .ins()
            .brif(same_h, ret_true_blk, &[], handle_diff_blk, &[]);

        builder.switch_to_block(handle_diff_blk);
        let ak = state.handle_kind(builder, a);
        let bk = state.handle_kind(builder, b);
        let obj_k = i64::from(crate::value::HeapKind::Object as u8);
        let arr_k = i64::from(crate::value::HeapKind::Array as u8);
        let fn_k = i64::from(crate::value::HeapKind::Function as u8);
        let a_is_obj = {
            let o = builder.ins().icmp_imm_s(IntCC::Equal, ak, obj_k);
            let ar = builder.ins().icmp_imm_s(IntCC::Equal, ak, arr_k);
            let f = builder.ins().icmp_imm_s(IntCC::Equal, ak, fn_k);
            let oar = builder.ins().bor(o, ar);
            builder.ins().bor(oar, f)
        };
        let b_is_obj = {
            let o = builder.ins().icmp_imm_s(IntCC::Equal, bk, obj_k);
            let ar = builder.ins().icmp_imm_s(IntCC::Equal, bk, arr_k);
            let f = builder.ins().icmp_imm_s(IntCC::Equal, bk, fn_k);
            let oar = builder.ins().bor(o, ar);
            builder.ins().bor(oar, f)
        };
        let both_obj = builder.ins().band(a_is_obj, b_is_obj);
        builder
            .ins()
            .brif(both_obj, ret_false_blk, &[], slow_blk, &[]);

        builder.switch_to_block(non_handle_blk);
        let ab = state.is_bool(builder, a);
        let bb = state.is_bool(builder, b);
        let both_b = builder.ins().band(ab, bb);
        let bool_blk = builder.create_block();
        builder.ins().brif(both_b, bool_blk, &[], slow_blk, &[]);

        builder.switch_to_block(bool_blk);
        let same_b = builder.ins().icmp(IntCC::Equal, a, b);
        let b_cmp = if negate {
            builder.ins().bxor_imm_u(same_b, 1)
        } else {
            same_b
        };
        builder.def_var(state.tmp_bool, b_cmp);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(ret_true_blk);
        let res_t = builder.ins().iconst(types::I8, i64::from(!negate));
        builder.def_var(state.tmp_bool, res_t);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(ret_false_blk);
        let res_f = builder.ins().iconst(types::I8, i64::from(negate));
        builder.def_var(state.tmp_bool, res_f);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(slow_blk);
        emit_single_op_fallback(builder, state, pc, Some(dst))?;
        builder.ins().jump(after_blk, &[]);

        builder.switch_to_block(done_blk);
        let flag = builder.use_var(state.tmp_bool);
        let boxed = state.box_bool(builder, flag);
        state.write_reg(builder, dst, boxed, pc + 1)?;
        builder.ins().jump(after_blk, &[]);

        builder.switch_to_block(after_blk);
        return Some(false);
    }

    builder.switch_to_block(done_blk);
    let flag = builder.use_var(state.tmp_bool);
    let boxed = state.box_bool(builder, flag);
    state.write_reg(builder, dst, boxed, pc + 1)?;
    Some(false)
}

fn emit_loop_back(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    target: u32,
) -> Option<bool> {
    let blk = blocks.get(target as usize).copied().flatten()?;
    state.record_edge_facts(blk);

    // Non-hoistable cooperative stop check: lowers to a plain `mov` on x86_64
    // and `ldar` on aarch64, while `AtomicLoad` prevents LICM/egraph hoisting.
    let stop_word =
        builder
            .ins()
            .atomic_load(types::I64, MemFlagsData::trusted(), state.stop_word_ptr);
    let stop_bit = builder.ins().band_imm_u(stop_word, 1);
    let is_stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
    let stop_prep = builder.create_block();
    builder.set_cold_block(stop_prep);
    let after_stop = builder.create_block();
    builder
        .ins()
        .brif(is_stopped, stop_prep, &[], after_stop, &[]);

    builder.switch_to_block(stop_prep);
    state.emit_flush_regs(builder, state.live_mask(pc));
    let stop_pc_v = builder.ins().iconst(types::I32, i64::from(pc));
    builder
        .ins()
        .jump(state.fuel_exhausted_block, &[BlockArg::Value(stop_pc_v)]);

    builder.switch_to_block(after_stop);
    if !state.has_fuel_limit {
        builder.ins().jump(blk, &[]);
        return Some(true);
    }
    let fuel = builder.use_var(state.fuel_var);
    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
    let exhausted_prep = builder.create_block();
    builder.set_cold_block(exhausted_prep);
    let cont = builder.create_block();
    builder.ins().brif(is_empty, exhausted_prep, &[], cont, &[]);

    builder.switch_to_block(exhausted_prep);
    state.emit_flush_regs(builder, state.live_mask(pc));
    let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
    builder
        .ins()
        .jump(state.fuel_exhausted_block, &[BlockArg::Value(pc_v)]);

    builder.switch_to_block(cont);
    let next_fuel = builder.ins().iadd_imm_s(fuel, -1);
    builder.def_var(state.fuel_var, next_fuel);
    builder.ins().jump(blk, &[]);
    Some(true)
}

fn emit_cond_branch_with_loop_edges(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    cond: Value,
    target: u32,
) -> Option<bool> {
    let target_usize = target as usize;
    let fall_usize = (pc as usize) + 1;
    let active = state.active_loop_range.get();
    let target_exits = active.is_some_and(|(h, b)| target_usize < h || target_usize > b);
    let fall_exits = active.is_some_and(|(h, b)| fall_usize < h || fall_usize > b);

    let target_dest = if target_exits || active.is_none() {
        state
            .preheader_by_header
            .get(target_usize)
            .copied()
            .flatten()
            .or_else(|| blocks.get(target_usize).copied().flatten())?
    } else {
        blocks.get(target_usize).copied().flatten()?
    };
    let fall_dest = if fall_exits || active.is_none() {
        state
            .preheader_by_header
            .get(fall_usize)
            .copied()
            .flatten()
            .or(next_block)?
    } else {
        next_block?
    };

    state.record_edge_facts(target_dest);
    state.record_edge_facts(fall_dest);
    if !target_exits && !fall_exits {
        builder.ins().brif(cond, target_dest, &[], fall_dest, &[]);
        return Some(true);
    }

    let t_blk = if target_exits {
        builder.create_block()
    } else {
        target_dest
    };
    let f_blk = if fall_exits {
        builder.create_block()
    } else {
        fall_dest
    };
    builder.ins().brif(cond, t_blk, &[], f_blk, &[]);
    if target_exits {
        builder.switch_to_block(t_blk);
        state.box_active_modified_to_val_vars(builder);
        builder.ins().jump(target_dest, &[]);
    }
    if fall_exits {
        builder.switch_to_block(f_blk);
        state.box_active_modified_to_val_vars(builder);
        builder.ins().jump(fall_dest, &[]);
    }
    Some(true)
}

#[allow(clippy::too_many_arguments)]
fn emit_branch(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    cond: u16,
    target: u32,
    on_true: bool,
) -> Option<bool> {
    let val = state.read_reg(builder, cond, pc)?;
    state.eval_truthy_to_var(builder, val, pc);
    let truthy = builder.use_var(state.tmp_bool);
    let take = if on_true {
        truthy
    } else {
        builder.ins().bxor_imm_u(truthy, 1)
    };
    emit_cond_branch_with_loop_edges(builder, state, pc, blocks, next_block, take, target)
}

#[allow(clippy::too_many_arguments)]
fn emit_branch_nullish(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    val: u16,
    target: u32,
) -> Option<bool> {
    let v = state.read_reg(builder, val, pc)?;
    let is_nullish = state.is_nullish(builder, v);
    emit_cond_branch_with_loop_edges(builder, state, pc, blocks, next_block, is_nullish, target)
}

#[allow(clippy::too_many_arguments)]
fn emit_branch_undef(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    next_block: Option<Block>,
    val: u16,
    target: u32,
) -> Option<bool> {
    let v = state.read_reg(builder, val, pc)?;
    let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, v, TAG_UNDEFINED);
    emit_cond_branch_with_loop_edges(builder, state, pc, blocks, next_block, is_undef, target)
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::jit::runtime::DEFAULT_JIT_HELPERS;
    use crate::vm::{Frame, Vm, VmConfig};

    fn make_proto(
        param_count: u16,
        reg_count: u16,
        code: Vec<OpCode>,
        constants: Vec<Constant>,
    ) -> FunctionProto {
        let mut proto = FunctionProto::default();
        proto.param_count = param_count;
        proto.reg_count = reg_count;
        proto.code = std::sync::Arc::new(code);
        proto.constants = std::sync::Arc::new(constants);
        proto
    }

    fn run_proto(proto: FunctionProto, args: &[JsValue], this_val: JsValue) -> (Vm, JitOutcome) {
        let mut vm = Vm::new(VmConfig::default());
        crate::builtins::install_builtins(&mut vm).expect("install builtins");
        let reg_count = proto.reg_count as usize;
        let proto_id = vm.alloc_proto(proto.clone());
        let frame_idx = vm
            .push_frame(Frame::new(proto_id, 0, reg_count, this_val))
            .expect("push frame");

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        assert!(is_eligible(&proto), "expected proto to be JIT-eligible");
        let compiled = compiler.compile(&proto).expect("JIT compile succeeded");

        for (i, arg) in args.iter().enumerate() {
            vm.frame_regs_mut(frame_idx)[i] = *arg;
        }
        let typeof_bits = vm.ensure_typeof_bits().unwrap_or([0; 8]);
        let reg_base = vm.frames[frame_idx].reg_base;
        vm.heap.enable_fast_meta();
        let (fast_meta_ptr, fast_meta_len) = vm.heap.fast_meta_raw();
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let (global_ics_ptr, global_ics_len) = vm.global_ic_raw(proto_id);
        let global_epoch_ptr = std::ptr::addr_of!(vm.heap.global_value_epoch);
        let global_struct_epoch_ptr = std::ptr::addr_of!(vm.heap.global_struct_epoch);
        let scalar_repl_ver_ptr = vm.cur_realm.scalar_repl_cell.version_ptr();
        let for_in_ver_ptr = std::ptr::addr_of!(vm.cur_realm.for_in_proto_ver);
        let string_proto_ver_ptr = vm
            .string_proto_cell()
            .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
        let array_props_len_ptr = std::ptr::addr_of!(vm.array_props_len);
        vm.ensure_jit_reg_headroom();
        let direct_targets_ptr = vm.jit_direct_targets.as_ptr();
        let direct_targets_len = vm.jit_direct_targets.len();
        let frame_stack = vm.frames.prepare_jit(vm.max_call_depth);
        let reg_stack_base_ptr = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let reg_stack_cap = vm.reg_stack.len();
        let reg_top_ptr = std::ptr::addr_of_mut!(vm.reg_top);
        let global_this_bits = vm.cur_realm.global_this.to_bits();
        let stop_word_ptr = vm.stop_word_ptr();
        let mut ctx = JitContext {
            vm: &mut vm,
            frame_idx,
            proto_id,
            realm_index: 0,
            has_error: 0,
            reg_base,
            regs_ptr: reg_stack_base_ptr.wrapping_add(reg_base),
            reg_count,
            cur_args_base: 0,
            cur_argc: 0,
            fuel: 1000,
            out_bits: 0,
            resume_pc: 0,
            helpers: &DEFAULT_JIT_HELPERS,
            this_bits: this_val.to_bits(),
            fast_meta_ptr,
            fast_meta_len,
            inline_slots_ptr,
            slot_gen_ptr,
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            string_proto_idx: vm.cur_realm.string_proto.map_or(0, Handle::index),
            symbol_proto_idx: vm.cur_realm.symbol_proto.map_or(0, Handle::index),
            function_proto_idx: vm.fn_default_proto(false, false).map_or(0, Handle::index),
            array_props_len_ptr,
            global_ics_ptr,
            global_ics_len,
            ic_hits: 0,
            typeof_bits,
            ascii_chars_ptr: std::ptr::null(),
            small_int_strs_ptr: std::ptr::null(),
            builtin_fn_bits: [0; crate::ic::BUILTIN_ID_COUNT],
            fn_call_bits: 0,
            fn_apply_bits: 0,
            last_bound_call: crate::ic::BoundCallIc::EMPTY,
            iteration_intact_ptr: std::ptr::null(),
            fast_array_iters_ptr: std::ptr::null_mut(),
            direct_targets_ptr,
            direct_targets_len,
            frame_stack,
            reg_stack_base_ptr,
            reg_top_ptr,
            reg_stack_cap,
            native_stack_limit: 0,
            global_lex_ptr: std::ptr::null_mut(),
            global_lex_len: 0,
            global_dict_entries_ptr: std::ptr::null_mut(),
            global_dict_entries_len: 0,
            _global_dict_pad: 0,
            global_this_bits,
            vm_frames_depth: vm.frames.len() as u32,
            context_bits: 0,
            fast_status: 0,
            deopt_site_id: u32::MAX,
            pending_error: None,
            baseline_osr_budget: u64::MAX,
            arena_base: std::ptr::null_mut(),
            arena_mask: 0,
            alloc: crate::jit::runtime::JitAllocState::DISABLED,
            stop_word_ptr,
            mega_prop_cache_ptr: std::ptr::null(),
            obj_has_own_prop_bits: 0,
            object_proto_clean: 0,
            shape_enum_arrays_ptr: std::ptr::null(),
            shape_enum_arrays_len: 0,
            object_proto_idx: 0,
            for_in_proto_clean: 0,
        };
        let outcome = compiled.execute(&mut ctx);
        (vm, outcome)
    }

    #[test]
    fn jit_load_this_returns_frame_this() {
        let proto = make_proto(
            0,
            1,
            vec![OpCode::LoadThis { dst: 0 }, OpCode::Return { src: 0 }],
            Vec::new(),
        );
        let (_, outcome) = run_proto(proto, &[], JsValue::from_int(42));
        assert_eq!(outcome, JitOutcome::Value(JsValue::from_int(42).to_bits()));
    }

    #[test]
    fn jit_inlined_callee_records_multi_frame_deopt_site() {
        let callee = make_proto(
            1,
            3,
            vec![
                OpCode::LoadSmi { dst: 1, val: 1 },
                OpCode::Add { dst: 2, a: 0, b: 1 },
                OpCode::Return { src: 2 },
            ],
            Vec::new(),
        );
        let mut caller = make_proto(
            1,
            4,
            vec![
                OpCode::Nop,
                OpCode::Nop,
                OpCode::Nop,
                OpCode::Nop,
                OpCode::LoadUndef { dst: 1 },
                OpCode::Move { dst: 2, src: 0 },
                OpCode::Call {
                    dst: 3,
                    callee: 1,
                    base: 2,
                    argc: 1,
                    call_ic_idx: 0,
                },
                OpCode::Return { src: 3 },
            ],
            Vec::new(),
        );
        caller.call_ics.push(crate::ic::CallIc {
            target: crate::ic::CallTarget::JsProto { proto_id: 1 },
            call_count: 100,
        });
        let protos = vec![caller, callee];
        let mut compiler = JitCompiler::new().expect("create compiler");
        let dummy_cell = std::sync::Arc::new(crate::vm::ValidityCell::new(std::sync::Arc::new(
            std::sync::atomic::AtomicUsize::new(0),
        )));
        let dummy_guard = crate::vm::ValidityCellGuard::capture(dummy_cell);
        let compiled = compiler
            .compile_with_boxed(
                &protos[0],
                &[],
                &protos,
                &dummy_guard,
                None,
                true,
                false,
                true,
                None,
            )
            .expect("compile caller with inlined callee");
        assert!(
            compiled.deopt_sites().iter().any(|s| {
                s.frames.len() == 2
                    && s.frames[0].proto_id == 0
                    && s.frames[0].resume_pc == 6
                    && s.frames[1].proto_id == 1
                    && s.frames[1].resume_pc == 0
            }),
            "expected DeoptSite for inlined callee, got {:?}",
            compiled.deopt_sites()
        );
    }

    #[test]
    fn jit_load_const_string_allocates_string() {
        let proto = make_proto(
            0,
            1,
            vec![
                OpCode::LoadConst { dst: 0, idx: 0 },
                OpCode::Return { src: 0 },
            ],
            vec![Constant::String(std::sync::Arc::from("hello"))],
        );
        let (vm, outcome) = run_proto(proto, &[], JsValue::undefined());
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        assert_eq!(
            vm.heap.as_str(JsValue::from_bits(bits)).as_deref(),
            Some("hello")
        );
    }

    #[test]
    fn jit_jump_if_nullish_semantics() {
        let proto = make_proto(
            1,
            2,
            vec![
                OpCode::JumpIfNullish { val: 0, target: 2 },
                OpCode::Return { src: 0 },
                OpCode::LoadSmi { dst: 1, val: 99 },
                OpCode::Return { src: 1 },
            ],
            Vec::new(),
        );
        let (_, out_null) = run_proto(proto.clone(), &[JsValue::null()], JsValue::undefined());
        assert_eq!(out_null, JitOutcome::Value(JsValue::from_int(99).to_bits()));
        let (_, out_undef) =
            run_proto(proto.clone(), &[JsValue::undefined()], JsValue::undefined());
        assert_eq!(
            out_undef,
            JitOutcome::Value(JsValue::from_int(99).to_bits())
        );
        let (_, out_zero) = run_proto(proto, &[JsValue::from_int(0)], JsValue::undefined());
        assert_eq!(out_zero, JitOutcome::Value(JsValue::from_int(0).to_bits()));
    }

    #[test]
    fn jit_jump_if_undef_semantics() {
        let proto = make_proto(
            1,
            2,
            vec![
                OpCode::JumpIfUndef { val: 0, target: 2 },
                OpCode::Return { src: 0 },
                OpCode::LoadSmi { dst: 1, val: 7 },
                OpCode::Return { src: 1 },
            ],
            Vec::new(),
        );
        let (_, out_undef) =
            run_proto(proto.clone(), &[JsValue::undefined()], JsValue::undefined());
        assert_eq!(out_undef, JitOutcome::Value(JsValue::from_int(7).to_bits()));
        let (_, out_null) = run_proto(proto, &[JsValue::null()], JsValue::undefined());
        assert_eq!(out_null, JitOutcome::Value(JsValue::null().to_bits()));
    }

    #[test]
    fn jit_pos_passes_numbers_and_bails_on_non_number() {
        let proto = make_proto(
            1,
            2,
            vec![OpCode::Pos { dst: 1, src: 0 }, OpCode::Return { src: 1 }],
            Vec::new(),
        );
        let (_, out_smi) = run_proto(
            proto.clone(),
            &[JsValue::from_int(12)],
            JsValue::undefined(),
        );
        assert_eq!(out_smi, JitOutcome::Value(JsValue::from_int(12).to_bits()));
        let (_, out_f64) = run_proto(
            proto.clone(),
            &[JsValue::from_f64(3.5)],
            JsValue::undefined(),
        );
        assert_eq!(out_f64, JitOutcome::Value(JsValue::from_f64(3.5).to_bits()));
        let (_, out_bail) = run_proto(proto, &[JsValue::undefined()], JsValue::undefined());
        assert_eq!(out_bail, JitOutcome::Bailout { resume_pc: 0 });
    }

    #[test]
    fn jit_bitwise_and_ushr_large_result() {
        let make_bin = |op: fn(u16, u16, u16) -> OpCode| {
            make_proto(
                2,
                3,
                vec![op(2, 0, 1), OpCode::Return { src: 2 }],
                Vec::new(),
            )
        };
        let (_, out_and) = run_proto(
            make_bin(|dst, a, b| OpCode::BitAnd { dst, a, b }),
            &[JsValue::from_int(0b1101), JsValue::from_int(0b0111)],
            JsValue::undefined(),
        );
        assert_eq!(
            out_and,
            JitOutcome::Value(JsValue::from_int(0b0101).to_bits())
        );

        let (_, out_or) = run_proto(
            make_bin(|dst, a, b| OpCode::BitOr { dst, a, b }),
            &[JsValue::from_int(0b1001), JsValue::from_int(0b0110)],
            JsValue::undefined(),
        );
        assert_eq!(
            out_or,
            JitOutcome::Value(JsValue::from_int(0b1111).to_bits())
        );

        let (_, out_xor) = run_proto(
            make_bin(|dst, a, b| OpCode::BitXor { dst, a, b }),
            &[JsValue::from_int(0b1100), JsValue::from_int(0b1010)],
            JsValue::undefined(),
        );
        assert_eq!(
            out_xor,
            JitOutcome::Value(JsValue::from_int(0b0110).to_bits())
        );

        // Shift count masked by & 31: 1 << 33 === 1 << 1 === 2.
        let (_, out_shl) = run_proto(
            make_bin(|dst, a, b| OpCode::Shl { dst, a, b }),
            &[JsValue::from_int(1), JsValue::from_int(33)],
            JsValue::undefined(),
        );
        assert_eq!(out_shl, JitOutcome::Value(JsValue::from_int(2).to_bits()));

        let (_, out_shr) = run_proto(
            make_bin(|dst, a, b| OpCode::Shr { dst, a, b }),
            &[JsValue::from_int(-8), JsValue::from_int(2)],
            JsValue::undefined(),
        );
        assert_eq!(out_shr, JitOutcome::Value(JsValue::from_int(-2).to_bits()));

        // (-1) >>> 0 === 4294967295 (must be boxed as f64 since > i32::MAX).
        let (_, out_ushr_big) = run_proto(
            make_bin(|dst, a, b| OpCode::UShr { dst, a, b }),
            &[JsValue::from_int(-1), JsValue::from_int(0)],
            JsValue::undefined(),
        );
        assert_eq!(
            out_ushr_big,
            JitOutcome::Value(JsValue::from_f64(u32::MAX as f64).to_bits())
        );

        // (-1) >>> 1 === 2147483647 (fits in SMI).
        let (_, out_ushr_smi) = run_proto(
            make_bin(|dst, a, b| OpCode::UShr { dst, a, b }),
            &[JsValue::from_int(-1), JsValue::from_int(1)],
            JsValue::undefined(),
        );
        assert_eq!(
            out_ushr_smi,
            JitOutcome::Value(JsValue::from_int(i32::MAX).to_bits())
        );

        // Float operand converts via ToInt32 instead of bailing out.
        let (_, out_float) = run_proto(
            make_bin(|dst, a, b| OpCode::BitOr { dst, a, b }),
            &[JsValue::from_f64(1.5), JsValue::from_int(0)],
            JsValue::undefined(),
        );
        assert_eq!(out_float, JitOutcome::Value(JsValue::from_int(1).to_bits()));

        // Non-number operand triggers bailout at the bitwise PC.
        let (_, out_bail) = run_proto(
            make_bin(|dst, a, b| OpCode::BitAnd { dst, a, b }),
            &[JsValue::from_bool(true), JsValue::from_int(1)],
            JsValue::undefined(),
        );
        assert_eq!(out_bail, JitOutcome::Bailout { resume_pc: 0 });

        let not_proto = make_proto(
            1,
            2,
            vec![OpCode::BitNot { dst: 1, src: 0 }, OpCode::Return { src: 1 }],
            Vec::new(),
        );
        let (_, out_not) = run_proto(not_proto, &[JsValue::from_int(0)], JsValue::undefined());
        assert_eq!(out_not, JitOutcome::Value(JsValue::from_int(-1).to_bits()));
    }

    #[test]
    fn jit_typeof_new_object_and_new_array() {
        let typeof_proto = make_proto(
            1,
            2,
            vec![OpCode::Typeof { dst: 1, src: 0 }, OpCode::Return { src: 1 }],
            Vec::new(),
        );
        let (vm, outcome) = run_proto(
            typeof_proto.clone(),
            &[JsValue::from_int(5)],
            JsValue::undefined(),
        );
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        assert_eq!(
            vm.heap.as_str(JsValue::from_bits(bits)).as_deref(),
            Some("number")
        );

        let (vm, outcome) = run_proto(typeof_proto, &[JsValue::null()], JsValue::undefined());
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        assert_eq!(
            vm.heap.as_str(JsValue::from_bits(bits)).as_deref(),
            Some("object")
        );

        let obj_proto = make_proto(
            0,
            1,
            vec![OpCode::NewObject { dst: 0 }, OpCode::Return { src: 0 }],
            Vec::new(),
        );
        let (vm, outcome) = run_proto(obj_proto, &[], JsValue::undefined());
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        let handle = JsValue::from_bits(bits).as_handle().expect("object handle");
        assert!(vm.heap.obj(handle).is_some());

        let empty_arr_proto = make_proto(
            0,
            1,
            vec![
                OpCode::NewArray {
                    dst: 0,
                    start: 0,
                    count: 0,
                },
                OpCode::Return { src: 0 },
            ],
            Vec::new(),
        );
        let (vm, outcome) = run_proto(empty_arr_proto, &[], JsValue::undefined());
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        let handle = JsValue::from_bits(bits).as_handle().expect("array handle");
        assert!(vm.heap.array(handle).is_some_and(|a| a.is_empty()));

        let arr_proto = make_proto(
            2,
            3,
            vec![
                OpCode::NewArray {
                    dst: 2,
                    start: 0,
                    count: 2,
                },
                OpCode::Return { src: 2 },
            ],
            Vec::new(),
        );
        let (vm, outcome) = run_proto(
            arr_proto,
            &[JsValue::from_int(10), JsValue::from_int(20)],
            JsValue::undefined(),
        );
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        let handle = JsValue::from_bits(bits).as_handle().expect("array handle");
        match vm.heap.array(handle) {
            Some(a) => {
                assert_eq!(a.len(), 2);
                assert_eq!(a[0].to_bits(), JsValue::from_int(10).to_bits());
                assert_eq!(a[1].to_bits(), JsValue::from_int(20).to_bits());
            }
            None => panic!("expected array, got {:?}", vm.heap.kind_of(handle)),
        }
    }

    fn exec_on_vm(
        vm: &mut Vm,
        compiled: &CompiledNativeFn,
        proto_id: u32,
        reg_count: usize,
        args: &[JsValue],
    ) -> JitOutcome {
        let frame_idx = vm
            .push_frame(Frame::new(proto_id, 0, reg_count, JsValue::undefined()))
            .expect("push frame");
        for (i, arg) in args.iter().enumerate() {
            vm.frame_regs_mut(frame_idx)[i] = *arg;
        }
        let typeof_bits = vm.ensure_typeof_bits().unwrap_or([0; 8]);
        let reg_base = vm.frames[frame_idx].reg_base;
        vm.heap.enable_fast_meta();
        let (fast_meta_ptr, fast_meta_len) = vm.heap.fast_meta_raw();
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let (global_ics_ptr, global_ics_len) = vm.global_ic_raw(proto_id);
        let global_epoch_ptr = std::ptr::addr_of!(vm.heap.global_value_epoch);
        let global_struct_epoch_ptr = std::ptr::addr_of!(vm.heap.global_struct_epoch);
        let scalar_repl_ver_ptr = vm.cur_realm.scalar_repl_cell.version_ptr();
        let for_in_ver_ptr = std::ptr::addr_of!(vm.cur_realm.for_in_proto_ver);
        let string_proto_ver_ptr = vm
            .string_proto_cell()
            .map_or_else(crate::vm::invalid_cell_version_ptr, |c| c.version_ptr());
        let array_props_len_ptr = std::ptr::addr_of!(vm.array_props_len);
        vm.ensure_jit_reg_headroom();
        let direct_targets_ptr = vm.jit_direct_targets.as_ptr();
        let direct_targets_len = vm.jit_direct_targets.len();
        let frame_stack = vm.frames.prepare_jit(vm.max_call_depth);
        let reg_stack_base_ptr = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let reg_stack_cap = vm.reg_stack.len();
        let reg_top_ptr = std::ptr::addr_of_mut!(vm.reg_top);
        let global_this_bits = vm.cur_realm.global_this.to_bits();
        // The inline fast paths read the real arena, as in production.
        let arena_mask = vm.heap.arena_mask();
        let arena_base = vm.heap.arena_base_mut();
        let alloc = vm
            .heap
            .jit_alloc_state(vm.cur_realm.object_proto, vm.cur_realm.array_proto);
        let stop_word_ptr = vm.stop_word_ptr();
        let mut ctx = JitContext {
            vm,
            frame_idx,
            proto_id,
            realm_index: 0,
            has_error: 0,
            reg_base,
            regs_ptr: reg_stack_base_ptr.wrapping_add(reg_base),
            reg_count,
            cur_args_base: 0,
            cur_argc: 0,
            fuel: 1000,
            out_bits: 0,
            resume_pc: 0,
            helpers: &DEFAULT_JIT_HELPERS,
            this_bits: JsValue::undefined().to_bits(),
            fast_meta_ptr,
            fast_meta_len,
            inline_slots_ptr,
            slot_gen_ptr,
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            string_proto_idx: vm.cur_realm.string_proto.map_or(0, Handle::index),
            symbol_proto_idx: vm.cur_realm.symbol_proto.map_or(0, Handle::index),
            function_proto_idx: vm.fn_default_proto(false, false).map_or(0, Handle::index),
            array_props_len_ptr,
            global_ics_ptr,
            global_ics_len,
            ic_hits: 0,
            typeof_bits,
            ascii_chars_ptr: std::ptr::null(),
            small_int_strs_ptr: std::ptr::null(),
            builtin_fn_bits: [0; crate::ic::BUILTIN_ID_COUNT],
            fn_call_bits: 0,
            fn_apply_bits: 0,
            last_bound_call: crate::ic::BoundCallIc::EMPTY,
            iteration_intact_ptr: std::ptr::null(),
            fast_array_iters_ptr: std::ptr::null_mut(),
            direct_targets_ptr,
            direct_targets_len,
            frame_stack,
            reg_stack_base_ptr,
            reg_top_ptr,
            reg_stack_cap,
            native_stack_limit: 0,
            global_lex_ptr: std::ptr::null_mut(),
            global_lex_len: 0,
            global_dict_entries_ptr: std::ptr::null_mut(),
            global_dict_entries_len: 0,
            _global_dict_pad: 0,
            global_this_bits,
            vm_frames_depth: vm.frames.len() as u32,
            context_bits: 0,
            fast_status: 0,
            deopt_site_id: u32::MAX,
            pending_error: None,
            baseline_osr_budget: u64::MAX,
            arena_base,
            arena_mask,
            alloc,
            stop_word_ptr,
            mega_prop_cache_ptr: std::ptr::null(),
            obj_has_own_prop_bits: 0,
            object_proto_clean: 0,
            shape_enum_arrays_ptr: std::ptr::null(),
            shape_enum_arrays_len: 0,
            object_proto_idx: 0,
            for_in_proto_clean: 0,
        };
        let outcome = compiled.execute(&mut ctx);
        vm.pop_frame();
        outcome
    }

    #[test]
    fn jit_get_and_set_prop_ic_fast_path_and_fallbacks() {
        use crate::ic::PropertyIc;

        let mut vm = Vm::new(VmConfig::default());
        crate::builtins::install_builtins(&mut vm).expect("install builtins");
        let o1_h = vm.heap.alloc_object(None).expect("alloc o1");
        let o1 = JsValue::from_handle(o1_h);
        vm.set_prop_ic(o1, "x", JsValue::from_int(10), 0, 0).ok();
        let (o1_shape, o1_slot) = match vm.heap.obj(o1_h) {
            Some(o) => (o.shape(), 0_u32),
            None => panic!("expected object, got {:?}", vm.heap.kind_of(o1_h)),
        };
        // Enable and populate fast meta directly via refresh_fast_meta.
        vm.heap.enable_fast_meta();
        vm.heap.refresh_fast_meta(o1_h);

        let mut ic = PropertyIc::new();
        ic.record(o1_shape, o1_slot);

        let mut get_proto = make_proto(
            1,
            2,
            vec![
                OpCode::GetPropIc {
                    dst: 1,
                    obj: 0,
                    name_idx: 0,
                    ic_idx: 0,
                },
                OpCode::Return { src: 1 },
            ],
            vec![Constant::String(std::sync::Arc::from("x"))],
        );
        get_proto.push_ic_for_test(ic.clone());

        let mut set_proto = make_proto(
            2,
            3,
            vec![
                OpCode::SetPropIc {
                    obj: 0,
                    name_idx: 0,
                    val: 1,
                    ic_idx: 0,
                },
                OpCode::Return { src: 1 },
            ],
            vec![Constant::String(std::sync::Arc::from("x"))],
        );
        set_proto.push_ic_for_test(ic);

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        let get_fn = compiler.compile(&get_proto).expect("compile get_prop");
        let set_fn = compiler.compile(&set_proto).expect("compile set_prop");

        let get_id = vm.alloc_proto(get_proto);
        let set_id = vm.alloc_proto(set_proto);

        // Fast-path hit on matching shape.
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 2, &[o1]),
            JitOutcome::Value(JsValue::from_int(10).to_bits())
        );

        // Fast-path write on matching shape, visible to subsequent read.
        assert_eq!(
            exec_on_vm(&mut vm, &set_fn, set_id, 3, &[o1, JsValue::from_int(42)]),
            JitOutcome::Value(JsValue::from_int(42).to_bits())
        );
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 2, &[o1]),
            JitOutcome::Value(JsValue::from_int(42).to_bits())
        );

        // Shape mismatch falls back to slow path.
        let o2_h = vm.heap.alloc_object(None).expect("alloc o2");
        let o2 = JsValue::from_handle(o2_h);
        vm.set_property(o2, "y", JsValue::from_int(1))
            .expect("set o2.y");
        vm.set_property(o2, "x", JsValue::from_int(77))
            .expect("set o2.x");
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 2, &[o2]),
            JitOutcome::Value(JsValue::from_int(77).to_bits())
        );

        // Frozen object invalidates fast meta and falls back to slow path.
        vm.heap
            .freeze_object(o1_h, &mut vm.shapes)
            .expect("freeze o1");
        vm.heap.refresh_fast_meta(o1_h);
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 2, &[o1]),
            JitOutcome::Value(JsValue::from_int(42).to_bits())
        );
        let _ = exec_on_vm(&mut vm, &set_fn, set_id, 3, &[o1, JsValue::from_int(999)]);
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 2, &[o1]),
            JitOutcome::Value(JsValue::from_int(42).to_bits())
        );
    }

    #[test]
    fn jit_array_index_fast_path_and_fallbacks() {
        let mut vm = Vm::new(VmConfig::default());
        crate::builtins::install_builtins(&mut vm).expect("install builtins");
        let arr_h = vm
            .heap
            .alloc_array(vec![
                JsValue::from_int(10),
                JsValue::from_int(20),
                JsValue::from_int(30),
            ])
            .expect("alloc array");
        vm.heap.enable_fast_meta();
        vm.heap.refresh_fast_meta(arr_h);
        let arr = JsValue::from_handle(arr_h);

        let get_proto = make_proto(
            2,
            3,
            vec![
                OpCode::GetIndex {
                    dst: 2,
                    obj: 0,
                    key: 1,
                },
                OpCode::Return { src: 2 },
            ],
            Vec::new(),
        );
        let set_proto = make_proto(
            3,
            3,
            vec![
                OpCode::SetIndex {
                    obj: 0,
                    key: 1,
                    val: 2,
                },
                OpCode::Return { src: 2 },
            ],
            Vec::new(),
        );

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        let get_fn = compiler.compile(&get_proto).expect("compile get_index");
        let set_fn = compiler.compile(&set_proto).expect("compile set_index");

        let get_id = vm.alloc_proto(get_proto);
        let set_id = vm.alloc_proto(set_proto);

        // Dense hit read and write.
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 3, &[arr, JsValue::from_int(1)]),
            JitOutcome::Value(JsValue::from_int(20).to_bits())
        );
        assert_eq!(
            exec_on_vm(
                &mut vm,
                &set_fn,
                set_id,
                3,
                &[arr, JsValue::from_int(1), JsValue::from_int(55)],
            ),
            JitOutcome::Value(JsValue::from_int(55).to_bits())
        );
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 3, &[arr, JsValue::from_int(1)]),
            JitOutcome::Value(JsValue::from_int(55).to_bits())
        );

        // Out-of-bounds miss falls back to slow path.
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 3, &[arr, JsValue::from_int(5)]),
            JitOutcome::Value(JsValue::undefined().to_bits())
        );

        // Negative index miss falls back to slow path.
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 3, &[arr, JsValue::from_int(-1)]),
            JitOutcome::Value(JsValue::undefined().to_bits())
        );

        // Sparse hole (`TAG_EMPTY`) miss falls back to slow path and yields `undefined`.
        if let Some(mut a) = vm.heap.array_mut(arr_h) {
            a[1] = JsValue::empty();
        }
        vm.heap.refresh_fast_meta(arr_h);
        assert_eq!(
            exec_on_vm(&mut vm, &get_fn, get_id, 3, &[arr, JsValue::from_int(1)]),
            JitOutcome::Value(JsValue::undefined().to_bits())
        );
    }

    #[test]
    fn jit_single_op_fallback_and_add_slow() {
        // Test "x" in obj, obj instanceof Object, ObjectKeys, new Array(3),
        // string concatenation ("a" + 1), and MakeClosure in one eligible proto.
        let mut vm = Vm::new(VmConfig::default());
        crate::builtins::install_builtins(&mut vm).expect("install builtins");
        let obj_ctor = vm
            .cur_realm
            .globals
            .get("Object")
            .copied()
            .expect("global Object constructor");
        let arr_ctor = vm
            .cur_realm
            .globals
            .get("Array")
            .copied()
            .expect("global Array constructor");
        let obj_h = vm
            .heap
            .alloc_object(vm.cur_realm.object_proto)
            .expect("alloc obj");
        let obj = JsValue::from_handle(obj_h);
        vm.set_property(obj, "x", JsValue::from_int(1))
            .expect("set obj.x");

        let child_proto = make_proto(
            0,
            1,
            vec![
                OpCode::LoadSmi { dst: 0, val: 9 },
                OpCode::Return { src: 0 },
            ],
            Vec::new(),
        );
        let child_proto_id = vm.alloc_proto(child_proto);

        // Reg layout:
        // r0 = obj, r1 = Object, r2 = Array, r3 = "x", r4 = 3, r5 = "a", r6 = 1
        // r7 = in_res, r8 = inst_res, r9 = keys, r10 = new_arr, r11 = str_res, r12 = closure
        let proto = make_proto(
            3,
            13,
            vec![
                OpCode::LoadConst { dst: 3, idx: 0 }, // "x"
                OpCode::LoadSmi { dst: 4, val: 3 },
                OpCode::LoadConst { dst: 5, idx: 1 }, // "a"
                OpCode::LoadSmi { dst: 6, val: 1 },
                OpCode::In { dst: 7, a: 3, b: 0 },
                OpCode::Instanceof { dst: 8, a: 0, b: 1 },
                OpCode::ObjectKeys {
                    dst: 9,
                    obj: 0,
                    snap: u16::MAX,
                },
                OpCode::New {
                    dst: 10,
                    callee: 2,
                    base: 4,
                    argc: 1,
                },
                OpCode::Add {
                    dst: 11,
                    a: 5,
                    b: 6,
                },
                OpCode::MakeClosure {
                    dst: 12,
                    proto_id: child_proto_id,
                },
                OpCode::NewArray {
                    dst: 0,
                    start: 7,
                    count: 6,
                },
                OpCode::Nop,
                OpCode::Nop,
                OpCode::Nop,
                OpCode::Nop,
                OpCode::Return { src: 0 },
            ],
            vec![
                Constant::String(std::sync::Arc::from("x")),
                Constant::String(std::sync::Arc::from("a")),
            ],
        );

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        assert!(
            is_eligible(&proto),
            "expected fallback + add_slow proto to be JIT-eligible"
        );
        let compiled = compiler.compile(&proto).expect("JIT compile succeeded");
        let proto_id = vm.alloc_proto(proto);

        let outcome = exec_on_vm(&mut vm, &compiled, proto_id, 13, &[obj, obj_ctor, arr_ctor]);
        let JitOutcome::Value(bits) = outcome else {
            panic!("expected value outcome, got {outcome:?}");
        };
        let out_h = JsValue::from_bits(bits).as_handle().expect("result array");
        let elems = match vm.heap.array(out_h) {
            Some(a) => a.to_vec(),
            None => panic!("expected array, got {:?}", vm.heap.kind_of(out_h)),
        };
        assert_eq!(elems.len(), 6);
        assert_eq!(elems[0].to_bits(), JsValue::from_bool(true).to_bits()); // "x" in obj
        assert_eq!(elems[1].to_bits(), JsValue::from_bool(true).to_bits()); // obj instanceof Object
        let keys_h = elems[2].as_handle().expect("keys array");
        match vm.heap.array(keys_h) {
            Some(k) => {
                assert_eq!(k.len(), 1);
                assert_eq!(vm.heap.as_str(k[0]).as_deref(), Some("x"));
            }
            None => panic!("expected keys array, got {:?}", vm.heap.kind_of(keys_h)),
        }
        let arr_h = elems[3].as_handle().expect("new Array(3)");
        match vm.heap.array(arr_h) {
            Some(a) => assert_eq!(a.len(), 3),
            None => panic!("expected Array(3), got {:?}", vm.heap.kind_of(arr_h)),
        }
        assert_eq!(vm.heap.as_str(elems[4]).as_deref(), Some("a1")); // "a" + 1
        let closure_val = elems[5];
        let closure_res = vm
            .call_value(closure_val, JsValue::undefined(), &[])
            .expect("call closure");
        assert_eq!(closure_res.to_bits(), JsValue::from_int(9).to_bits());
    }

    #[test]
    fn profitability_gate_skips_short_call_heavy_and_allows_loops() {
        let short_call = make_proto(
            0,
            2,
            vec![
                OpCode::Call {
                    dst: 0,
                    callee: 1,
                    base: 1,
                    argc: 0,
                    call_ic_idx: 0,
                },
                OpCode::Return { src: 0 },
            ],
            Vec::new(),
        );
        assert!(
            !is_eligible(&short_call),
            "short non-loop call-heavy function should be ineligible"
        );

        let loop_fn = make_proto(
            0,
            2,
            vec![
                OpCode::Call {
                    dst: 0,
                    callee: 1,
                    base: 1,
                    argc: 0,
                    call_ic_idx: 0,
                },
                OpCode::LoopBack { target: 0 },
                OpCode::Return { src: 0 },
            ],
            Vec::new(),
        );
        assert!(
            is_eligible(&loop_fn),
            "loop function should remain eligible"
        );
    }

    #[test]
    fn liveness_tracks_loop_carried_and_dead_regs() {
        // r0: sum (loop-carried)
        // r1: i (loop-carried)
        // r2: limit (loop-carried)
        // r3: dead temporary assigned once before loop and never read
        // r4: loop-local condition overwritten each iteration
        let code = vec![
            OpCode::LoadSmi { dst: 3, val: 99 },        // 0: dead def of r3
            OpCode::LoadSmi { dst: 0, val: 0 },         // 1: sum = 0
            OpCode::LoadSmi { dst: 1, val: 0 },         // 2: i = 0
            OpCode::LoadSmi { dst: 2, val: 10 },        // 3: limit = 10
            OpCode::Add { dst: 0, a: 0, b: 1 },         // 4: loop header: sum += i
            OpCode::IncLocal { dst: 1 },                // 5: i += 1
            OpCode::Lt { dst: 4, a: 1, b: 2 },          // 6: cond = i < limit
            OpCode::JumpIfFalse { cond: 4, target: 9 }, // 7: exit if !cond
            OpCode::LoopBack { target: 4 },             // 8: back-edge to header
            OpCode::Return { src: 0 },                  // 9: return sum
        ];
        let live = compute_liveness(&code, 5);
        // Before loop header (pc 4): r0, r1, r2 are live; r3 (dead) and r4 (clobbered) are not.
        assert_eq!(live[4].low_u64(), (1 << 0) | (1 << 1) | (1 << 2));
        // Before back-edge (pc 8): r0, r1, r2 are live across the back-edge.
        assert_eq!(live[8].low_u64(), (1 << 0) | (1 << 1) | (1 << 2));
        // Before JumpIfFalse (pc 7): r0, r1, r2, r4 are live.
        assert_eq!(live[7].low_u64(), (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4));
        // Before Return (pc 9): only r0 is live.
        assert_eq!(live[9].low_u64(), 1 << 0);
        // r3 is never live anywhere.
        assert!(live.iter().all(|m| !m.contains(3)));
    }

    #[test]
    fn jit_typed_array_const_smi_fast_path_and_oob_deopt() {
        fn alloc_f32(vm: &mut Vm, values: &[f32]) -> JsValue {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let buf_h = vm
                .heap
                .alloc(crate::heap::HeapObject::ArrayBuffer(Box::new(
                    crate::heap::JsArrayBuffer {
                        data: bytes,
                        max_byte_length: None,
                        dirty: true,
                        on_before_read: None,
                        detached: false,
                        immutable: false,
                    },
                )))
                .expect("alloc buffer");
            let ta_h = vm
                .heap
                .alloc(crate::heap::HeapObject::TypedArray(
                    crate::heap::JsTypedArray {
                        kind: crate::heap::TypedArrayKind::Float32,
                        buffer: buf_h,
                        byte_offset: 0,
                        length: values.len(),
                        auto_length: false,
                    },
                ))
                .expect("alloc Float32Array");
            vm.heap.refresh_fast_meta(ta_h);
            JsValue::from_handle(ta_h)
        }

        let mut vm = Vm::new(VmConfig::default());
        crate::builtins::install_builtins(&mut vm).expect("install builtins");
        vm.heap.enable_fast_meta();

        let mat_vals: [f32; 16] = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ];
        let mat16 = alloc_f32(&mut vm, &mat_vals);
        let short4 = alloc_f32(&mut vm, &[1.0, 2.0, 3.0, 4.0]);

        // r0: Float32Array input/output
        // Straight-line mat4-style loads at constant Smi indices 0, 4, 8, 12
        // and stores at constant Smi indices 0, 12.
        let code = vec![
            OpCode::LoadSmi { dst: 1, val: 0 }, // 0: k = 0
            OpCode::GetIndex {
                dst: 2,
                obj: 0,
                key: 1,
            }, // 1: cache push (checked_min_len=0)
            OpCode::LoadSmi { dst: 1, val: 4 }, // 2: k = 4
            OpCode::GetIndex {
                dst: 3,
                obj: 0,
                key: 1,
            }, // 3: Case B check len > 12, deopt on fail
            OpCode::LoadSmi { dst: 1, val: 8 }, // 4: k = 8
            OpCode::GetIndex {
                dst: 4,
                obj: 0,
                key: 1,
            }, // 5: Case A (unchecked)
            OpCode::LoadSmi { dst: 1, val: 12 }, // 6: k = 12
            OpCode::GetIndex {
                dst: 5,
                obj: 0,
                key: 1,
            }, // 7: Case A (unchecked)
            OpCode::Add { dst: 6, a: 2, b: 3 }, // 8: 1 + 5 = 6
            OpCode::Add { dst: 6, a: 6, b: 4 }, // 9: 6 + 9 = 15
            OpCode::Add { dst: 6, a: 6, b: 5 }, // 10: 15 + 13 = 28
            OpCode::LoadSmi { dst: 1, val: 0 }, // 11: k = 0
            OpCode::SetIndex {
                obj: 0,
                key: 1,
                val: 6,
            }, // 12: store 28 into r0[0]
            OpCode::LoadSmi { dst: 1, val: 12 }, // 13: k = 12
            OpCode::SetIndex {
                obj: 0,
                key: 1,
                val: 6,
            }, // 14: store 28 into r0[12]
            OpCode::GetIndex {
                dst: 7,
                obj: 0,
                key: 1,
            }, // 15: reload r0[12] = 28
            OpCode::Return { src: 7 },          // 16: return 28
        ];
        let mut proto = make_proto(1, 8, code, Vec::new());
        proto.index_feedback = vec![crate::bytecode::IDX_FB_TA_F32; proto.code.len()];

        // Unit check for scan_block_max_const_ta_idx.
        let block_starts = vec![false; proto.code.len()];
        let initial_smis: [Cell<Option<i32>>; 64] = [const { Cell::new(None) }; 64];
        initial_smis[1].set(Some(4));
        assert_eq!(
            scan_block_max_const_ta_idx(&proto, 3, 0, &block_starts, &initial_smis),
            Some(12)
        );
        assert_eq!(
            scan_block_max_const_ta_idx(&proto, 15, 0, &block_starts, &initial_smis),
            None
        );

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        let jit_fn = compiler.compile(&proto).expect("compile mat4 const ta");
        let proto_id = vm.alloc_proto(proto);

        // Fast path: Float32Array(16) executes straight-line and returns 28.0.
        let ok_out = exec_on_vm(&mut vm, &jit_fn, proto_id, 8, &[mat16]);
        assert_eq!(ok_out, JitOutcome::Value(JsValue::from_f64(28.0).to_bits()));

        // OOB path: Float32Array(4) bails out cleanly at pc 3 (len <= 12).
        let oob_out = exec_on_vm(&mut vm, &jit_fn, proto_id, 8, &[short4]);
        assert_eq!(oob_out, JitOutcome::Bailout { resume_pc: 3 });
    }

    #[test]
    fn has_rest_function_compiles_and_runs_in_cranelift() {
        // Equivalent to: function collect(first, ...rest) { return first + rest.length; }
        let code = vec![
            OpCode::GetPropIc {
                dst: 2,
                obj: 1,
                name_idx: 0,
                ic_idx: 0,
            },
            OpCode::Add { dst: 3, a: 0, b: 2 },
            OpCode::Return { src: 3 },
        ];
        let mut proto = make_proto(
            1,
            4,
            code,
            vec![Constant::String(std::sync::Arc::from("length"))],
        );
        proto.has_rest = true;

        assert!(is_eligible(&proto), "has_rest proto should be JIT-eligible");
        assert!(
            !is_pure_inline_callee(&proto),
            "has_rest proto must stay excluded from inlining"
        );

        let mut compiler = JitCompiler::new().expect("host JIT compiler");
        let _jit_fn = compiler.compile(&proto).expect("compile has_rest proto");

        let mut realm = crate::Realm::with_config(VmConfig {
            sync_jit: true,
            sync_tier2_budget_ns_per_sec: u64::MAX,
            hot_threshold: 4,
            baseline_threshold: u32::MAX,
            jit_loop_free_threshold: 4,
            ..VmConfig::default()
        })
        .expect("realm");
        let val = realm
            .eval(
                "function collect(first, ...rest) {
                     return first + rest.length + (rest.length > 0 ? rest[0] : 0);
                 }
                 let sum = 0;
                 for (let i = 0; i < 300; i++) {
                     sum += collect(10);
                     sum += collect(10, 2);
                     sum += collect(10, 1, 2, 3);
                 }
                 sum;",
            )
            .expect("eval has_rest");
        // Each iter: 10 + (10 + 1 + 2) + (10 + 3 + 1) = 37; 300 * 37 = 11100
        assert_eq!(val.as_number(), Some(11_100.0));
        assert!(
            realm.stats().native_jit_executions > 0,
            "has_rest callee should execute in Cranelift JIT"
        );
    }

    #[test]
    fn reg_set_inline_and_heap_ops() {
        let mut a = RegSet::new(128);
        assert!(a.is_empty());
        a.insert(0);
        a.insert(63);
        a.insert(64);
        a.insert(127);
        assert!(a.contains(0));
        assert!(a.contains(63));
        assert!(a.contains(64));
        assert!(a.contains(127));
        assert!(!a.contains(65));
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![0, 63, 64, 127]);
        assert_eq!(a.low_u64(), (1u64 << 0) | (1u64 << 63));

        let mut b = RegSet::new(300);
        b.insert(64);
        b.insert(260);
        assert!(matches!(b, RegSet::Heap(_)));
        assert!(a.union_with(&b));
        assert!(!a.union_with(&b));
        assert!(matches!(a, RegSet::Heap(_)));
        assert!(a.contains(260));

        a.diff_with(&b);
        assert!(!a.contains(64));
        assert!(!a.contains(260));
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![0, 63, 127]);

        a.remove(63);
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![0, 127]);
        a.intersect_with(&RegSet::fill_all(64));
        assert_eq!(a.iter_ones().collect::<Vec<_>>(), vec![0]);
    }
}
