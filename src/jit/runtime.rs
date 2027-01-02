//! Runtime context and `extern "C"` helper trampolines invoked by Cranelift JIT code.

#![allow(unsafe_code)]

use std::slice;

use crate::error::{EcmaError, EcmaResult};
use crate::gc::AllocCursor;
use crate::heap::FastSlotMeta;
use crate::ic::GlobalIcSlot;
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::{BuiltinFn, GlobalIcEntry, IterStep, NativeCallable, RuntimeOp, Vm};

/// `DirectCallTarget::has_rest` bit: callee has a `...rest` parameter.
pub const DT_FLAG_HAS_REST: u32 = 1 << 0;
/// `DirectCallTarget::has_rest` bit: callee uses unescaped `arguments` via frame-arg opcodes.
pub const DT_FLAG_UNESCAPED_ARGS: u32 = 1 << 1;
/// `DirectCallTarget::has_rest` bit: `fn_ptr` currently points to Baseline code (not Tier 2).
pub const DT_FLAG_IS_BASELINE: u32 = 1 << 2;
/// `DirectCallTarget::has_rest` bit: caller may skip `TAG_UNDEFINED` fill for `param_count..reg_count`.
pub(crate) const DT_FLAG_SKIP_LOCAL_INIT: u32 = 1 << 4;

/// Fixed-layout (`#[repr(C)]`) direct native-to-native call target descriptor.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DirectCallTarget {
    /// Compiled native entry pointer for plain calls, or null when ineligible,
    /// disabled, or a class constructor (which requires `new`).
    pub fn_ptr: *const u8,
    /// Register-passing fast direct call entry pointer `(ctx, this, a0, a1, a2, a3) -> u64`,
    /// or null when ineligible or disabled.
    pub fast_fn_ptr: *const u8,
    /// Compiled native entry pointer for `new` construction, or null when
    /// ineligible, disabled, non-constructor, or derived constructor.
    pub construct_fn_ptr: *const u8,
    /// Number of register slots required by the callee frame.
    pub reg_count: u32,
    /// Number of named formal parameters (excluding rest).
    pub param_count: u32,
    /// `1` if the callee takes `this` as passed (strict mode or arrow), `0` if it coerces.
    pub is_strict: u32,
    /// `1` if the callee has a rest parameter at register index `param_count`.
    pub has_rest: u32,
    /// `1` if the callee references `new.target` (`CALL_FLAG_USES_NEW_TARGET`).
    pub uses_new_target: u32,
    /// Number of direct native-to-native calls entered through this target since last flush.
    pub runs: u32,
    /// `runs` threshold at which native code calls `jit_report_direct_call_hot` (`u32::MAX` = disabled).
    pub run_limit: u32,
    /// Base pointer to `Vm::proto_global_ic[proto_id]`.
    pub global_ics_ptr: *const GlobalIcSlot,
    /// Number of entries in `global_ics_ptr`.
    pub global_ics_len: usize,
}

impl Default for DirectCallTarget {
    #[inline]
    fn default() -> Self {
        Self {
            fn_ptr: std::ptr::null(),
            fast_fn_ptr: std::ptr::null(),
            construct_fn_ptr: std::ptr::null(),
            reg_count: 0,
            param_count: 0,
            is_strict: 0,
            has_rest: 0,
            uses_new_target: 0,
            runs: 0,
            run_limit: u32::MAX,
            global_ics_ptr: std::ptr::null(),
            global_ics_len: 0,
        }
    }
}

/// Frame record pushed by direct native-to-native JIT calls.
///
/// Direct calls push the same `Frame` the interpreter uses, with `FRAME_JIT` set,
/// so deopt, GC rooting, and stack traces walk one stack.
pub type JitFrame = crate::vm::Frame;

/// Execution context passed as the sole argument to every Cranelift-compiled entry point.
#[repr(C)]
pub struct JitContext {
    /// Active VM pointer, valid for the duration of the native call.
    pub vm: *mut Vm,
    /// Active call-frame index inside `Vm::frames`.
    pub frame_idx: usize,
    /// Prototype ID of the executing bytecode function.
    pub proto_id: u32,
    /// Set to `1` by a trampoline when `pending_error` has been populated.
    pub has_error: i32,
    /// Base slot offset of this frame inside `Vm::reg_stack`.
    pub reg_base: usize,
    /// Pointer to the contiguous register buffer holding raw NaN-boxed `JsValue` bits.
    pub regs_ptr: *mut u64,
    /// Number of entries in `regs_ptr`.
    pub reg_count: usize,
    /// Slot offset in `Vm::reg_stack` where the current frame's unescaped arguments start.
    pub cur_args_base: usize,
    /// Number of caller-supplied arguments in the current frame.
    pub cur_argc: u32,
    /// Remaining cooperative fuel budget.
    pub fuel: u64,
    /// Return value bit pattern written before returning `JIT_STATUS_OK_VALUE`.
    pub out_bits: u64,
    /// Bytecode PC at which the interpreter resumes on deopt, error, or fuel exhaustion.
    pub resume_pc: u32,
    /// Pointer to the static table of `extern "C"` VM runtime helper trampolines.
    pub helpers: *const JitHelpers,
    /// Active call frame's `this` binding encoded as raw NaN-boxed `JsValue` bits.
    pub this_bits: u64,
    /// Base pointer to the heap's parallel [`FastSlotMeta`] side-table.
    pub fast_meta_ptr: *const FastSlotMeta,
    /// Number of entries in `fast_meta_ptr`.
    pub fast_meta_len: usize,
    /// Base pointer to the heap's parallel `inline_slots` slab (`[u64; 4]` per object).
    pub inline_slots_ptr: *mut u64,
    /// Base pointer to the heap's parallel `slot_gen` table for inline write barriers.
    pub slot_gen_ptr: *mut u8,
    /// Pointer to `Heap::global_value_epoch`.
    pub global_epoch_ptr: *const u64,
    /// Pointer to `Heap::global_struct_epoch`.
    pub global_struct_epoch_ptr: *const u64,
    /// Pointer to `Vm::scalar_repl_cell`'s `u32` version word.
    pub scalar_repl_ver_ptr: *const u32,
    /// Pointer to `Vm::for_in_proto_ver`.
    pub for_in_ver_ptr: *const u32,
    /// Pointer to `String.prototype`'s validity cell `u32` version word.
    pub string_proto_ver_ptr: *const u32,
    /// Handle index of active realm's `String.prototype` (`0` when unset).
    pub string_proto_idx: u32,
    /// Handle index of active realm's `Symbol.prototype` (`0` when unset).
    pub symbol_proto_idx: u32,
    /// Handle index of the root realm's `Function.prototype` (`0` when unset), the default
    /// prototype of functions without an explicit one.
    pub function_proto_idx: u32,
    /// Pointer to `Vm::array_props_len`.
    pub array_props_len_ptr: *const u64,
    /// Pointer to `Vm::iteration_intact`.
    pub iteration_intact_ptr: *const u8,
    /// Base pointer to `Vm::fast_array_iters`.
    pub fast_array_iters_ptr: *mut crate::heap::FastArrayIter,

    /// Base pointer to `Vm::proto_global_ic[proto_id]`.
    pub global_ics_ptr: *const GlobalIcSlot,
    /// Number of entries in `global_ics_ptr`.
    pub global_ics_len: usize,
    /// Base pointer to the active realm's `GlobalLexTable::cells`.
    pub global_lex_ptr: *mut crate::ic::GlobalLexCell,
    /// Number of entries in `global_lex_ptr`.
    pub global_lex_len: u32,
    /// Base pointer to realm 0 `globalThis`'s `DictProperties::entries` (`null` if not dict-mode).
    pub global_dict_entries_ptr: *mut u8,
    /// Number of entries in `global_dict_entries_ptr`.
    pub global_dict_entries_len: u32,
    /// Alignment padding after `global_dict_entries_len`.
    pub _global_dict_pad: u32,
    /// Number of native inline-cache hits accumulated during this JIT execution.
    pub ic_hits: u64,
    /// Cached raw NaN-boxed `JsValue` bits for ECMAScript `typeof` result strings.
    pub typeof_bits: [u64; 8],
    /// Pointer to 128 preallocated, GC-rooted ASCII single-character string bits (`JsValue::to_bits()`).
    pub ascii_chars_ptr: *const u64,
    /// Pointer to `SMALL_INT_STR_CACHE_LEN` preallocated, GC-rooted `"0".."1023"` string bits.
    pub small_int_strs_ptr: *const u64,
    /// Raw NaN-boxed `JsValue` bits of tagged native builtins, indexed by `BuiltinId::index()`.
    pub builtin_fn_bits: [u64; crate::ic::BUILTIN_ID_COUNT],
    /// Raw NaN-boxed `JsValue` bits of built-in `Function.prototype.call` (`0` when unset).
    pub fn_call_bits: u64,
    /// Raw NaN-boxed `JsValue` bits of built-in `Function.prototype.apply` (`0` when unset).
    pub fn_apply_bits: u64,
    /// Raw NaN-boxed `JsValue` bits of built-in `WeakMap.prototype.get` (`0` when unset).
    pub weakmap_get_bits: u64,
    /// Most recently observed monomorphic `BoundFn` target for zero-recompile rebinding.
    ///
    /// Cleared on GC sweep so it never retains dead handles across collections.
    pub last_bound_call: crate::ic::BoundCallIc,
    /// Base pointer to `Vm::jit_direct_targets`.
    pub direct_targets_ptr: *const DirectCallTarget,
    /// Number of entries in `direct_targets_ptr`.
    pub direct_targets_len: usize,
    /// Shared view of `Vm::frames`. Direct calls push `Frame` records through it.
    pub frame_stack: *mut crate::vm::FrameStackRaw,
    /// Base pointer to `Vm::reg_stack` buffer.
    pub reg_stack_base_ptr: *mut u64,
    /// Pointer to `Vm::reg_top`.
    pub reg_top_ptr: *mut usize,
    /// Initialized slot capacity of `reg_stack_base_ptr`.
    pub reg_stack_cap: usize,
    /// Native stack floor address (`Vm::native_stack_limit`); `0` disables the check.
    pub native_stack_limit: usize,
    /// Raw NaN-boxed bits of `Vm::global_this` for sloppy-mode `this` coercion.
    pub global_this_bits: u64,
    /// Active realm slot index (`RealmId::index()`) matching `Vm::current_realm`.
    pub realm_index: u32,
    /// Active `Vm::frames.len()` at entry to this native JIT frame.
    pub vm_frames_depth: u32,
    /// Active recursion depth of register-passing fast direct calls.
    pub fast_call_depth: u32,
    /// Raw NaN-boxed bits of the closure's captured `Context` handle (`0` when none).
    pub context_bits: u64,
    /// Status returned by the last `call_fast_host` / `call_fast_getter` invocation (`0` = ok).
    pub fast_status: i32,
    /// Index into `CompiledNativeFn::deopt_sites` on inlined error/bailout (`u32::MAX` when none).
    pub deopt_site_id: u32,
    /// Pointer to the active `CompiledNativeFn` while inside `exec_compiled_raw` (null otherwise).
    pub active_compiled: *const crate::jit::CompiledNativeFn,
    /// Frame pointer (`rbp`/`x29`) of the innermost active JIT native frame in this entry segment (`0` when none).
    pub jit_fp: usize,
    /// Non-zero while `jit_resume_child_in_place` runs after a direct child exited (`jit_fp` belongs to the caller).
    pub child_frame_exited: u8,
    /// Set to `1` by legacy Cranelift `error_block` (where `resume_pc` is `throw_pc + 1`).
    pub resume_pc_is_next: u32,
    /// Caller bytecode PC of the in-flight direct JIT->JIT call saved before `jit_resume_child_in_place`.
    pub caller_call_pc: u32,
    /// Pending ECMAScript error produced by a runtime trampoline.
    pub pending_error: Option<EcmaError>,
    /// Synthetic iteration budget for Baseline OSR tier-up (`u64::MAX` = unlimited).
    pub baseline_osr_budget: u64,
    /// Mutable base pointer to the GC arena word buffer (invariant for the VM's lifetime).
    pub arena_base: *mut u64,
    /// GC arena index mask (`len_words - 1`) for masked addressing.
    pub arena_mask: u32,
    /// Allocator state shared with `Heap` for inline object allocation.
    pub alloc: JitAllocState,
    /// Pointer to the VM's shared `Arc<AtomicU64>` stop word (`(turn << 1) | stop_bit`).
    pub stop_word_ptr: *const u64,
    /// Pointer to `Vm::mega_prop_cache` (`[MegaPropEntry; MEGA_PROP_CACHE_LEN]`).
    pub(crate) mega_prop_cache_ptr: *const crate::vm::MegaPropEntry,
    /// Raw NaN-boxed bits of `Object.prototype.hasOwnProperty` (`0` when mutated/missing).
    pub(crate) obj_has_own_prop_bits: u64,
    /// `1` when current realm's `Object.prototype` has only writable data props, else `0`.
    pub(crate) object_proto_clean: u32,
    /// Pointer to `Vm::shape_enum_arrays` (`u64` array handle bits indexed by `ShapeId::0`, `0` = uncached).
    pub shape_enum_arrays_ptr: *const u64,
    /// Length of `Vm::shape_enum_arrays`.
    pub shape_enum_arrays_len: usize,
    /// Handle index of current realm's `Object.prototype` (`0` when unset).
    pub object_proto_idx: u32,
    /// `1` iff current realm's `Object.prototype` has no enumerable keys on its chain, else `0`.
    pub for_in_proto_clean: u32,
}

/// Addresses that inline allocation reads and updates, shared with Rust so no
/// sync step exists.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitAllocState {
    /// Bump windows indexed by size class. Null disables inline allocation.
    pub cursors: *mut AllocCursor,
    /// `Gc::live_bytes`.
    pub live_bytes: *mut u64,
    /// `Gc::allocated_since_gc`.
    pub allocated_since_gc: *mut u64,
    /// Stress flag. Inline allocation is off while it is set.
    pub gc_stress: *const bool,
    /// Off-arena bytes counted against the heap budget.
    pub side_bytes: *const usize,
    /// Live-byte level of the next full GC.
    pub next_full_trigger: *const usize,
    /// Bytes of allocation between minor GCs.
    pub nursery_budget: u64,
    /// Handle index of `Object.prototype` (`0` when unset).
    pub object_proto: u64,
    /// Handle index of `Array.prototype` (`0` when unset).
    pub array_proto: u64,
}

impl JitAllocState {
    /// State that sends every allocation to the runtime helper.
    pub const DISABLED: Self = Self {
        cursors: std::ptr::null_mut(),
        live_bytes: std::ptr::null_mut(),
        allocated_since_gc: std::ptr::null_mut(),
        gc_stress: std::ptr::null(),
        side_bytes: std::ptr::null(),
        next_full_trigger: std::ptr::null(),
        nursery_budget: 0,
        object_proto: 0,
        array_proto: 0,
    };
}

/// Snapshot of per-entry dynamic `JitContext` fields saved/restored across re-entrant calls.
///
/// Buffer pointers (`fast_meta_ptr`, `inline_slots_ptr`, `slot_gen_ptr`, `global_ics_ptr`,
/// `direct_targets_ptr`, `frame_stack`, `reg_stack_base_ptr`, `regs_ptr`) and `fuel` are
/// excluded because an inner call may reallocate buffers or consume fuel; callers refresh
/// them from the live `Vm` when restoring a nested frame.
pub struct SavedJitEntry {
    /// Active call-frame index inside `Vm::frames`.
    pub frame_idx: usize,
    /// Prototype ID of the executing bytecode function.
    pub proto_id: u32,
    /// Set to `1` by a trampoline when `pending_error` has been populated.
    pub has_error: i32,
    /// Base slot offset of this frame inside `Vm::reg_stack`.
    pub reg_base: usize,
    /// Number of entries in `regs_ptr`.
    pub reg_count: usize,
    /// Slot offset in `Vm::reg_stack` where the current frame's unescaped arguments start.
    pub cur_args_base: usize,
    /// Number of caller-supplied arguments in the current frame.
    pub cur_argc: u32,
    /// Return value bit pattern written before returning `JIT_STATUS_OK_VALUE`.
    pub out_bits: u64,
    /// Bytecode PC at which the interpreter resumes on deopt, error, or fuel exhaustion.
    pub resume_pc: u32,
    /// Active call frame's `this` binding encoded as raw NaN-boxed `JsValue` bits.
    pub this_bits: u64,
    /// Number of native inline-cache hits accumulated during this JIT execution.
    pub ic_hits: u64,
    /// Active `Vm::frames.len()` at entry to this native JIT frame.
    pub vm_frames_depth: u32,
    /// Active recursion depth of register-passing fast direct calls.
    pub fast_call_depth: u32,
    /// Raw NaN-boxed bits of the closure's captured `Context` handle (`0` when none).
    pub context_bits: u64,
    /// Status returned by the last `call_fast_host` / `call_fast_getter` invocation (`0` = ok).
    pub fast_status: i32,
    /// Index into `CompiledNativeFn::deopt_sites` on inlined error/bailout (`u32::MAX` when none).
    pub deopt_site_id: u32,
    /// Pointer to the active `CompiledNativeFn` saved across nested JIT entry.
    pub active_compiled: *const crate::jit::CompiledNativeFn,
    /// Saved frame pointer of the outermost-active JIT frame in the outer entry segment.
    pub jit_fp: usize,
    /// Saved `child_frame_exited` flag across nested JIT entry.
    pub child_frame_exited: u8,
    /// Saved `caller_call_pc` across nested JIT entry.
    pub caller_call_pc: u32,
    /// Pending ECMAScript error produced by a runtime trampoline.
    pub pending_error: Option<EcmaError>,
    /// Synthetic iteration budget for Baseline OSR tier-up (`u64::MAX` = unlimited).
    pub baseline_osr_budget: u64,
}

impl JitContext {
    /// Allocates a persistent `JitContext` populated with VM-invariant fields.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_persistent(
        vm: *mut Vm,
        typeof_bits: [u64; 8],
        ascii_chars_ptr: *const u64,
        builtin_fn_bits: [u64; crate::ic::BUILTIN_ID_COUNT],
        fn_call_bits: u64,
        fn_apply_bits: u64,
        weakmap_get_bits: u64,
        global_epoch_ptr: *const u64,
        global_struct_epoch_ptr: *const u64,
        scalar_repl_ver_ptr: *const u32,
        for_in_ver_ptr: *const u32,
        string_proto_ver_ptr: *const u32,
        array_props_len_ptr: *const u64,
        reg_top_ptr: *mut usize,
        iteration_intact_ptr: *const u8,
        fast_array_iters_ptr: *mut crate::heap::FastArrayIter,

        global_this_bits: u64,
        arena_base: *mut u64,
        arena_mask: u32,
        alloc: JitAllocState,
        stop_word_ptr: *const u64,
        mega_prop_cache_ptr: *const crate::vm::MegaPropEntry,
    ) -> Self {
        Self {
            vm,
            frame_idx: 0,
            proto_id: 0,
            has_error: 0,
            reg_base: 0,
            regs_ptr: std::ptr::null_mut(),
            reg_count: 0,
            cur_args_base: 0,
            cur_argc: 0,
            fuel: 0,
            out_bits: JsValue::undefined().to_bits(),
            resume_pc: 0,
            helpers: std::ptr::addr_of!(DEFAULT_JIT_HELPERS),
            this_bits: JsValue::undefined().to_bits(),
            fast_meta_ptr: std::ptr::null(),
            fast_meta_len: 0,
            inline_slots_ptr: std::ptr::null_mut(),
            slot_gen_ptr: std::ptr::null_mut(),
            global_epoch_ptr,
            global_struct_epoch_ptr,
            scalar_repl_ver_ptr,
            for_in_ver_ptr,
            string_proto_ver_ptr,
            string_proto_idx: 0,
            symbol_proto_idx: 0,
            function_proto_idx: 0,
            array_props_len_ptr,
            global_ics_ptr: std::ptr::null(),
            iteration_intact_ptr,
            fast_array_iters_ptr,

            global_ics_len: 0,
            global_lex_ptr: std::ptr::null_mut(),
            global_lex_len: 0,
            global_dict_entries_ptr: std::ptr::null_mut(),
            global_dict_entries_len: 0,
            _global_dict_pad: 0,
            ic_hits: 0,
            typeof_bits,
            ascii_chars_ptr,
            small_int_strs_ptr: std::ptr::null(),
            builtin_fn_bits,
            fn_call_bits,
            fn_apply_bits,
            weakmap_get_bits,
            last_bound_call: crate::ic::BoundCallIc::EMPTY,
            direct_targets_ptr: std::ptr::null(),
            direct_targets_len: 0,
            frame_stack: std::ptr::null_mut(),
            reg_stack_base_ptr: std::ptr::null_mut(),
            reg_top_ptr,
            reg_stack_cap: 0,
            native_stack_limit: 0,
            global_this_bits,
            realm_index: 0,
            vm_frames_depth: 0,
            fast_call_depth: 0,
            context_bits: 0,
            fast_status: 0,
            deopt_site_id: u32::MAX,
            active_compiled: std::ptr::null(),
            jit_fp: 0,
            child_frame_exited: 0,
            resume_pc_is_next: 0,
            caller_call_pc: u32::MAX,
            pending_error: None,
            baseline_osr_budget: u64::MAX,
            arena_base,
            arena_mask,
            alloc,
            stop_word_ptr,
            mega_prop_cache_ptr,
            obj_has_own_prop_bits: 0,
            object_proto_clean: 0,
            shape_enum_arrays_ptr: std::ptr::null(),
            shape_enum_arrays_len: 0,
            object_proto_idx: 0,
            for_in_proto_clean: 0,
        }
    }

    /// Saves the dynamic per-entry fields before a nested JIT execution overwrites them.
    #[inline]
    pub fn save_entry(&mut self) -> SavedJitEntry {
        SavedJitEntry {
            frame_idx: self.frame_idx,
            proto_id: self.proto_id,
            has_error: self.has_error,
            reg_base: self.reg_base,
            reg_count: self.reg_count,
            cur_args_base: self.cur_args_base,
            cur_argc: self.cur_argc,
            out_bits: self.out_bits,
            resume_pc: self.resume_pc,
            this_bits: self.this_bits,
            ic_hits: self.ic_hits,
            vm_frames_depth: self.vm_frames_depth,
            fast_call_depth: self.fast_call_depth,
            context_bits: self.context_bits,
            fast_status: self.fast_status,
            deopt_site_id: self.deopt_site_id,
            active_compiled: self.active_compiled,
            jit_fp: self.jit_fp,
            child_frame_exited: self.child_frame_exited,
            caller_call_pc: self.caller_call_pc,
            pending_error: self.pending_error.take(),
            baseline_osr_budget: self.baseline_osr_budget,
        }
    }

    /// Restores dynamic per-entry fields saved by [`Self::save_entry`].
    #[inline]
    pub fn restore_entry(&mut self, saved: SavedJitEntry) {
        self.frame_idx = saved.frame_idx;
        self.proto_id = saved.proto_id;
        self.has_error = saved.has_error;
        self.reg_base = saved.reg_base;
        self.reg_count = saved.reg_count;
        self.cur_args_base = saved.cur_args_base;
        self.cur_argc = saved.cur_argc;
        self.out_bits = saved.out_bits;
        self.resume_pc = saved.resume_pc;
        self.this_bits = saved.this_bits;
        self.ic_hits = saved.ic_hits;
        self.vm_frames_depth = saved.vm_frames_depth;
        self.fast_call_depth = saved.fast_call_depth;
        self.context_bits = saved.context_bits;
        self.fast_status = saved.fast_status;
        self.deopt_site_id = saved.deopt_site_id;
        self.active_compiled = saved.active_compiled;
        self.jit_fp = saved.jit_fp;
        self.child_frame_exited = saved.child_frame_exited;
        self.caller_call_pc = saved.caller_call_pc;
        self.pending_error = saved.pending_error;
        self.baseline_osr_budget = saved.baseline_osr_budget;
    }
}

/// Function-pointer table of `extern "C"` helpers called from Cranelift-generated code.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct JitHelpers {
    /// IEEE-754 floating-point remainder (`a % b`).
    pub float_mod: extern "C" fn(f64, f64) -> f64,
    /// IEEE-754 `floor(x)` fallback when native floor instruction is unavailable.
    pub math_floor: extern "C" fn(f64) -> f64,
    /// IEEE-754 `sin(x)` leaf helper (never allocates, GCs, or throws).
    pub math_sin: extern "C" fn(f64) -> f64,
    /// IEEE-754 `cos(x)` leaf helper (never allocates, GCs, or throws).
    pub math_cos: extern "C" fn(f64) -> f64,
    /// Reads a global variable by constant-pool name index.
    pub get_global: extern "C" fn(*mut JitContext, u32, u32) -> u64,
    /// Writes a global variable by constant-pool name index.
    pub set_global: extern "C" fn(*mut JitContext, u32, u64) -> i32,
    /// Reads a named property via `Vm::get_prop_ic`.
    pub get_prop: extern "C" fn(*mut JitContext, u64, u32, u32) -> u64,
    /// Reads a static-key `super.prop` via `Vm::get_super_prop_ic`.
    pub get_super_prop: extern "C" fn(*mut JitContext, u64, u32, u64, u32) -> u64,
    /// Checks ES262 §10.5.8 `Proxy` `get` trap target invariants after a direct compiled trap call.
    pub proxy_get_invariant_check: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Writes a named property via `Vm::set_prop_ic`.
    pub set_prop: extern "C" fn(*mut JitContext, u64, u32, u64, u32) -> i32,
    /// Defines an own writable/enumerable/configurable data property via `Vm::define_own_prop_ic`.
    pub define_own_prop: extern "C" fn(*mut JitContext, u64, u32, u64, u32) -> i32,
    /// Reads a computed property via `Vm::get_index`.
    pub get_index: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Non-GC, non-flushing leaf lookup for own data properties on dict-mode `Object`s with `String` keys.
    /// Returns `TAG_EMPTY` on any miss so the caller falls back to `get_index`.
    pub get_index_dict_leaf: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Writes a computed property via `Vm::set_index`.
    pub set_index: extern "C" fn(*mut JitContext, u64, u64, u64) -> i32,
    /// Defines an own writable/enumerable/configurable data property via `Vm::define_own_index`.
    pub define_own_index: extern "C" fn(*mut JitContext, u64, u64, u64) -> i32,
    /// Invokes a JS or native callable via `Vm::call_value`.
    pub call: extern "C" fn(*mut JitContext, u64, u64, *const u64, u32, u32) -> u64,
    /// Invokes a monomorphic `NativeCallable::HostMethod` directly without a frame push.
    pub call_host_method: extern "C" fn(*mut JitContext, u32, u64, *const u64, u32) -> u64,
    /// Invokes a monomorphic `NativeCallable::HostMethodFast` directly with zero VM overhead.
    pub call_fast_host: extern "C" fn(*mut JitContext, u32, u64, *const u64, u32) -> u64,
    /// Invokes a monomorphic `NativeCallable::HostGetterFast` directly with zero VM overhead.
    pub call_fast_getter: extern "C" fn(*mut JitContext, u32, u64) -> u64,
    /// Reads slot `slot` from the context `depth` parent links above the active frame's context.
    pub load_ctx: extern "C" fn(*mut JitContext, u32, u32) -> u64,
    /// Writes slot `slot` in the context `depth` parent links above the active frame's context.
    pub store_ctx: extern "C" fn(*mut JitContext, u32, u32, u64) -> i32,
    /// Reads the active call frame's `this` binding.
    pub load_this: extern "C" fn(*mut JitContext) -> u64,
    /// Allocates and returns a string constant from `proto.constants[idx]`.
    pub load_const_str: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Evaluates ECMAScript `typeof` on a value.
    pub typeof_val: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Allocates an empty ordinary object.
    pub new_object: extern "C" fn(*mut JitContext) -> u64,
    /// Allocates an ordinary object with `shape_id` and up to 4 inline slots from `vals_ptr`.
    /// Returns `TAG_EMPTY` if `Object.prototype` is no longer clean (setter installed).
    pub new_object_with_shape_inline: extern "C" fn(*mut JitContext, u32, *const u64, u32) -> u64,
    /// Allocates an ordinary object with `shape_id` and up to 8 slot values (inline + overflow)
    /// copied from `vals_ptr[..count]`. Returns `TAG_EMPTY` on error.
    pub new_object_with_shape_vals: extern "C" fn(*mut JitContext, u32, *const u64, u32) -> u64,
    /// Allocates an array from `count` contiguous NaN-boxed elements at `elems_ptr`.
    pub new_array: extern "C" fn(*mut JitContext, *const u64, u32) -> u64,
    /// Evaluates non-numeric ECMAScript `+` (string concatenation, BigInt, coercion).
    pub add_slow: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Non-GC, non-flushing leaf string+string concatenation; returns `0` on miss/fallback.
    pub add_str_str_leaf: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Non-GC, non-flushing leaf string+i32 concatenation; returns `0` on miss/fallback.
    pub add_str_i32_leaf: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Evaluates a `BigInt` binary operation (`+ - * / % & | ^ << >>`) without flushing JIT regs.
    ///
    /// Returns `TAG_EMPTY` when either operand is not a `BigInt` handle.
    pub bigint_binop: extern "C" fn(*mut JitContext, u32, u64, u64) -> u64,
    /// Executes a single bytecode instruction at `pc` via `Vm::exec_one`.
    pub exec_single_op: extern "C" fn(*mut JitContext, u32) -> i32,
    /// Compares two `HeapKind::String` handles for equality without allocating or throwing.
    pub str_eq: extern "C" fn(*mut JitContext, u64, u64) -> i32,
    /// Evaluates ECMAScript `ToBoolean` without allocating or throwing.
    pub is_truthy: extern "C" fn(*mut JitContext, u64) -> i32,
    /// Exact ECMAScript `ToInt32` wraparound modulo `2^32`.
    pub to_int32: extern "C" fn(f64) -> i32,
    /// Resumes or propagates status when an in-place direct native-to-native child returns non-OK.
    pub resume_child_in_place: extern "C" fn(*mut JitContext, i32, u32, usize, u32, u64) -> u64,
    /// Handles a cold exit (bailout, fuel exhaustion, or error) from a register-passing fast direct call.
    pub fast_call_exit:
        extern "C" fn(*mut JitContext, u32, u32, u32, i32, u64, *const u64, u32) -> u64,
    /// Releases any pooled `FrameExtras` attached to a direct-called frame on return.
    pub release_frame_extras: extern "C" fn(*mut JitContext, usize),
    /// Grows `vm.frames` and/or `vm.reg_stack` in place so a direct JIT call can stay compiled.
    /// Returns `1` on success, `0` when `max_call_depth` or `MAX_REG_STACK` is exceeded.
    pub grow_call_buffers: extern "C" fn(*mut JitContext, usize) -> i32,
    /// Reports that a direct-call target reached `DirectCallTarget::run_limit`.
    /// Never allocates, triggers GC, throws, or mutates `ctx` / register state.
    pub report_direct_call_hot: extern "C" fn(*mut JitContext, u32),
    /// Pushes one value onto a plain dense array without pushing a frame.
    pub array_push_one: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Pops one value from a plain dense array without pushing a frame.
    pub array_pop: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Copies plain inline own properties from `src` into empty ordinary `target`.
    pub object_assign_one: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Copies plain inline own properties from `src1` and `src2` into empty ordinary `target`.
    pub object_assign_two: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Returns a cached single-ASCII-char string handle for `s.charAt(idx)`.
    pub string_char_at: extern "C" fn(*mut JitContext, u64, i32) -> u64,
    /// Returns the UTF-16 code unit for `s.charCodeAt(idx)` as a Smi or `NaN`.
    pub string_char_code_at: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Allocates and returns `s.slice(start, end)` for an ASCII string.
    pub string_slice: extern "C" fn(*mut JitContext, u64, i32, i32) -> u64,
    /// Direct `RegExp.prototype.test(str)` fast path (never triggers GC).
    pub regexp_test: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Direct `RegExp.prototype.exec(str)` fast path.
    pub regexp_exec: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Direct `String.prototype.replace(search, repl)` fast path for string/RegExp without `Symbol.replace`.
    pub string_replace: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Records an old-generation slot in `Heap::remembered_set` without allocating or throwing.
    pub write_barrier: extern "C" fn(*mut JitContext, u32),
    /// Records an old-generation arena `cell` in `Heap::remembered_set` without allocating or throwing.
    pub barrier_cell: extern "C" fn(*mut JitContext, u32),
    /// Performs a zero-allocation inline shape transition on a plain object (`1` hit, `0` miss).
    pub set_prop_transition:
        extern "C" fn(*mut JitContext, u64, u64, u32, u32, u32, u32, u64) -> u8,
    /// Reads a private member (`#name`): `(obj, name_idx, ic_idx, pc)`.
    pub get_private: extern "C" fn(*mut JitContext, u64, u32, u32, u32) -> u64,
    /// Writes a private field (`#name`): `(obj, name_idx, val, ic_idx, pc)`.
    pub set_private: extern "C" fn(*mut JitContext, u64, u32, u64, u32, u32) -> i32,
    /// Evaluates `lhs instanceof rhs`: `(lhs, rhs, pc)`.
    pub instanceof: extern "C" fn(*mut JitContext, u64, u64, u32) -> u64,
    /// Pushes, pops or copies the active context (`CONTEXT_OP_*`).
    pub context_op: extern "C" fn(*mut JitContext, u32, u32) -> i32,
    /// Allocates the closure for `OpCode::MakeClosure`.
    pub make_closure: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Reads the active frame's `new.target`.
    pub load_new_target: extern "C" fn(*mut JitContext) -> u64,
    /// Evaluates `#name in obj`: `(obj, name_idx, ic_idx, pc)`.
    pub has_private: extern "C" fn(*mut JitContext, u64, u32, u32, u32) -> u64,
    /// Loads a private accessor's getter/setter closure: `(obj, slot, is_setter)`.
    pub load_private_accessor: extern "C" fn(*mut JitContext, u64, u32, u32) -> u64,
    /// Runs a `RuntimeOp`: `(op, imm, a, b, pc)`.
    pub runtime_op: extern "C" fn(*mut JitContext, u32, u32, u64, u64, u32) -> u64,
    /// Evaluates `new`: `(callee, args_ptr, argc, pc)`.
    pub construct: extern "C" fn(*mut JitContext, u64, *const u64, u32, u32) -> u64,
    /// Runs one iterator step: `(iter, input, out, unboxed, pc)`, returns `ITER_STEP_*`.
    pub iterator_next: extern "C" fn(*mut JitContext, u64, u64, *mut u64, u32, u32) -> u32,
    /// Roots scalar-replaced values: `(vals_ptr, count)`, returns the mark.
    pub window_enter: extern "C" fn(*mut JitContext, *const u64, u32) -> u32,
    /// Unroots them: `(mark)`, returns `1` when the window must replay.
    pub window_exit: extern "C" fn(*mut JitContext, u32) -> i32,
    /// Installs a try handler: `(catch_target, catch_reg, finally_target)`.
    pub push_try: extern "C" fn(*mut JitContext, u32, u32, u32),
    /// Removes the innermost try handler.
    pub pop_try: extern "C" fn(*mut JitContext),
    /// Records a `TypeError` for a derived constructor returning a non-undefined primitive.
    pub throw_derived_ctor_return: extern "C" fn(*mut JitContext),
    /// Spread call: `(kind, callee, this, args_array, pc)`.
    pub call_spread: extern "C" fn(*mut JitContext, u32, u64, u64, u64, u32) -> u64,
    /// Allocates a rest-parameter array from `(args_ptr, count)`; returns `TAG_EMPTY` on error.
    pub alloc_rest_array: extern "C" fn(*mut JitContext, *const u64, u32) -> u64,
    /// Executes `callee.apply(this_arg, arguments)` using `ctx.cur_args_base..+ctx.cur_argc`.
    pub call_apply_args: extern "C" fn(*mut JitContext, u64, u64, u32) -> u64,
    /// Executes `callee(...r)` using `ctx.cur_args_base..+ctx.cur_argc`.
    pub call_spread_args: extern "C" fn(*mut JitContext, u64, u64, u32) -> u64,
    /// Executes `[].slice.call(arguments[, start[, end]])` using `ctx.cur_args_base..+ctx.cur_argc`.
    pub slice_args: extern "C" fn(*mut JitContext, u32, u64, u64) -> u64,
    /// Allocates a fresh instance for a non-derived constructor `callee`; returns `TAG_EMPTY` to fall back.
    pub alloc_ctor_instance: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Materializes a real `JsIterator` at `(kind, source_bits, index)`.
    pub materialize_iter: extern "C" fn(*mut JitContext, u32, u64, u32) -> u64,
    /// Steps a non-allocated `Map`/`Set` iterator directly without a `JsIterator` or result object.
    pub collection_iter_next:
        extern "C" fn(*mut JitContext, u32, u64, *mut u32, *mut u64, u32) -> u32,
    /// Coerces and concatenates `count` values at `args_ptr` into a single inline, flat, or UTF-16 string.
    pub concat_n: extern "C" fn(*mut JitContext, *const u64, u32, u32) -> u64,
    /// Reads an indexed element directly from a `HostCollection` without stringifying `idx`.
    pub host_collection_get_index: extern "C" fn(*mut JitContext, u64, u32) -> u64,
    /// Reads `.length` directly from a `HostCollection` when no own expando `"length"` exists.
    pub host_collection_length: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Reads a named property directly from a `HostCollection`.
    pub host_collection_get_named: extern "C" fn(*mut JitContext, u64, u32, u32) -> u64,
    /// Returns `1` if `obj_bits` is a `HostCollection` with `supports_named() && has_named_properties()`.
    /// Leaf helper: never allocates, GCs, throws, or mutates VM state.
    pub hc_has_named: extern "C" fn(*mut JitContext, u64) -> u32,
    /// Formats an `i32` into a stack buffer and allocates an inline ASCII JS string.
    pub i32_to_str: extern "C" fn(*mut JitContext, i32) -> u64,
    /// Returns `1` if `callee_bits` is the active realm's built-in `String` constructor.
    pub is_string_ctor: extern "C" fn(*mut JitContext, u64) -> i32,
    /// Fast path + full spec fallback for `Map.prototype.get(key)`.
    pub map_get: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Direct fast path for `WeakMap.prototype.get(key)` (returns `TAG_EMPTY` on miss).
    pub weakmap_get: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Map.prototype.set(key, val)`.
    pub map_set: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Map.prototype.has(key)`.
    pub map_has: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Set.prototype.has(key)`.
    pub set_has: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Set.prototype.add(val)`.
    pub set_add: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Array.prototype.join(sep)`.
    pub array_join: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Array.prototype.slice(start, end)`.
    pub array_slice: extern "C" fn(*mut JitContext, u64, u32, u64, u64) -> u64,
    /// Fast path + full spec fallback for `String.prototype.indexOf(search)`.
    pub string_index_of: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path for 0-arg `String.prototype.toLowerCase()` (returns `TAG_EMPTY` on slow path).
    pub string_to_lower_case: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Direct 0-arg `String.prototype.toLowerCase()` fast path (callee already guarded).
    pub string_to_lower_direct: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Fast path for 0-arg `String.prototype.trim()` (returns `TAG_EMPTY` on slow path).
    pub string_trim: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path for `Array.prototype.indexOf(x[, from])` (returns `TAG_EMPTY` on slow path).
    pub array_index_of: extern "C" fn(*mut JitContext, u64, u64, u64, i32, u64) -> u64,
    /// Fast path for `Array.prototype.splice(start, 1)` (returns `TAG_EMPTY` on slow path).
    pub array_splice_1: extern "C" fn(*mut JitContext, u64, u64, u64, u64) -> u64,
    /// Fast path for `Array.prototype.concat(other)` (returns `TAG_EMPTY` on slow path).
    pub array_concat_1: extern "C" fn(*mut JitContext, u64, u64, u64) -> u64,
    /// Fast path + full spec fallback for 1-arg `String.prototype.slice(start)`.
    pub string_slice_1: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for 1-arg `String.prototype.split(sep)`.
    pub string_split_1: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `parseInt(str, radix)`.
    pub parse_int_2: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for `Array.isArray(val)`.
    pub array_is_array: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Fast path + full spec fallback for `Object.prototype.hasOwnProperty(key)`.
    pub has_own_prop: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Leaf fast path for `Object.prototype.hasOwnProperty.call(obj, key)` (returns `TAG_EMPTY` on miss).
    pub has_own_prop_call: extern "C" fn(*mut JitContext, u64, u64) -> u64,
    /// Fast path + full spec fallback for 1-arg `String(val)`.
    pub string_ctor_1: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Allocates an empty dense JS array with initial capacity `cap`.
    pub array_new_dense: extern "C" fn(*mut JitContext, u32) -> u64,
    /// Returns `1` if `arr_bits` is an ordinary Array with intact default species and clean prototype.
    pub array_species_ok: extern "C" fn(*mut JitContext, u64) -> u32,
    /// Allocates an empty `Map` (`new Map()`).
    pub new_map_0: extern "C" fn(*mut JitContext) -> u64,
    /// Fast path + full spec fallback for 1-arg `new Array(len)`.
    pub new_array_1: extern "C" fn(*mut JitContext, u64) -> u64,
    /// Verifies a JIT/Baseline property IC hit against the uncached lookup.
    #[cfg(feature = "ic-check")]
    pub ic_check_prop_hit: extern "C" fn(*mut JitContext, u64, u32, u32, u32, u64, u32),
    /// Verifies a JIT/Baseline global IC hit against the uncached lookup.
    #[cfg(feature = "ic-check")]
    pub ic_check_global_hit: extern "C" fn(*mut JitContext, u32, u32, u64, u32),
    /// Verifies a JIT or Baseline direct `globalThis` `var_cell_ptr` read/write.
    #[cfg(feature = "ic-check")]
    pub ic_check_global_var_ptr: extern "C" fn(*mut JitContext, *mut u64, u32, u32, u32),
    /// Verifies a JIT host-call IC hit against the callee function's native id.
    #[cfg(feature = "ic-check")]
    pub ic_check_host_call: extern "C" fn(*mut JitContext, u64, u32, u32, u32, u32),
    /// Verifies a JIT bound-call IC hit against the bound function's target and `this`.
    #[cfg(feature = "ic-check")]
    pub ic_check_bound_call: extern "C" fn(*mut JitContext, u64, u64, u64, u32, u32, u32),
    /// Verifies a JIT `instanceof` IC hit against the uncached `instanceof` result.
    #[cfg(feature = "ic-check")]
    pub ic_check_instanceof: extern "C" fn(*mut JitContext, u64, u64, u32, u32, u32, u32),
    /// Verifies a JIT `new`/construct IC hit against the callee's target proto and prototype.
    #[cfg(feature = "ic-check")]
    pub ic_check_construct: extern "C" fn(*mut JitContext, u64, u32, u64, u32, u32, u32),
}

/// Shared immutable table of default VM runtime trampolines.
pub static DEFAULT_JIT_HELPERS: JitHelpers = JitHelpers {
    float_mod: jit_float_mod,
    math_floor: jit_math_floor,
    math_sin: jit_math_sin,
    math_cos: jit_math_cos,
    get_global: jit_get_global,
    set_global: jit_set_global,
    get_prop: jit_get_prop,
    get_super_prop: jit_get_super_prop,
    proxy_get_invariant_check: jit_proxy_get_invariant_check,
    set_prop: jit_set_prop,
    define_own_prop: jit_define_own_prop,
    get_index: jit_get_index,
    get_index_dict_leaf: jit_get_index_dict_leaf,
    set_index: jit_set_index,
    define_own_index: jit_define_own_index,
    call: jit_call,
    call_host_method: jit_call_host_method,
    call_fast_host: jit_call_fast_host,
    call_fast_getter: jit_call_fast_getter,
    load_ctx: jit_load_ctx,
    store_ctx: jit_store_ctx,
    load_this: jit_load_this,
    load_const_str: jit_load_const_str,
    typeof_val: jit_typeof_val,
    new_object: jit_new_object,
    new_object_with_shape_inline: jit_new_object_with_shape_inline,
    new_object_with_shape_vals: jit_new_object_with_shape_vals,
    new_array: jit_new_array,
    add_slow: jit_add_slow,
    add_str_str_leaf: jit_add_str_str_leaf,
    add_str_i32_leaf: jit_add_str_i32_leaf,
    bigint_binop: jit_bigint_binop,
    exec_single_op: jit_exec_single_op,
    str_eq: jit_str_eq,
    is_truthy: jit_is_truthy,
    to_int32: jit_to_int32,
    resume_child_in_place: jit_resume_child_in_place,
    fast_call_exit: jit_fast_call_exit,
    release_frame_extras: jit_release_frame_extras,
    grow_call_buffers: jit_grow_call_buffers,
    report_direct_call_hot: jit_report_direct_call_hot,
    array_push_one: jit_array_push_one,
    array_pop: jit_array_pop,
    object_assign_one: jit_object_assign_one,
    object_assign_two: jit_object_assign_two,
    string_char_at: jit_string_char_at,
    string_char_code_at: jit_string_char_code_at,
    string_slice: jit_string_slice,
    regexp_test: jit_regexp_test,
    regexp_exec: jit_regexp_exec,
    string_replace: jit_string_replace,
    write_barrier: jit_write_barrier,
    barrier_cell: jit_barrier_cell,
    set_prop_transition: jit_set_prop_transition,
    get_private: jit_get_private,
    set_private: jit_set_private,
    instanceof: jit_instanceof,
    context_op: jit_context_op,
    make_closure: jit_make_closure,
    load_new_target: jit_load_new_target,
    has_private: jit_has_private,
    load_private_accessor: jit_load_private_accessor,
    runtime_op: jit_runtime_op,
    construct: jit_construct,
    iterator_next: jit_iterator_next,
    window_enter: jit_window_enter,
    window_exit: jit_window_exit,
    push_try: jit_push_try,
    pop_try: jit_pop_try,
    throw_derived_ctor_return: jit_throw_derived_ctor_return,
    call_spread: jit_call_spread,
    alloc_rest_array: jit_alloc_rest_array,
    call_apply_args: jit_call_apply_args,
    call_spread_args: jit_call_spread_args,
    slice_args: jit_slice_args,
    alloc_ctor_instance: jit_alloc_ctor_instance,
    materialize_iter: jit_materialize_iter,
    collection_iter_next: jit_collection_iter_next,
    concat_n: jit_concat_n,
    host_collection_get_index: jit_host_collection_get_index,
    host_collection_length: jit_host_collection_length,
    host_collection_get_named: jit_host_collection_get_named,
    hc_has_named: jit_hc_has_named,
    i32_to_str: jit_i32_to_str,
    is_string_ctor: jit_is_string_ctor,
    map_get: jit_map_get,
    weakmap_get: jit_weakmap_get_direct,
    map_set: jit_map_set,
    map_has: jit_map_has,
    set_has: jit_set_has,
    set_add: jit_set_add,
    array_join: jit_array_join,
    array_slice: jit_array_slice,
    string_index_of: jit_string_index_of,
    string_to_lower_case: jit_string_to_lower_case,
    string_to_lower_direct: jit_string_to_lower_direct,
    string_trim: jit_string_trim,
    array_index_of: jit_array_index_of,
    array_splice_1: jit_array_splice_1,
    array_concat_1: jit_array_concat_1,
    string_slice_1: jit_string_slice_1,
    string_split_1: jit_string_split_1,
    parse_int_2: jit_parse_int_2,
    array_is_array: jit_array_is_array,
    has_own_prop: jit_has_own_prop,
    has_own_prop_call: jit_has_own_prop_call,
    string_ctor_1: jit_string_ctor_1,
    array_new_dense: jit_array_new_dense,
    array_species_ok: jit_array_species_ok,
    new_map_0: jit_new_map_0,
    new_array_1: jit_new_array_1,
    #[cfg(feature = "ic-check")]
    ic_check_prop_hit: jit_ic_check_prop_hit,
    #[cfg(feature = "ic-check")]
    ic_check_global_hit: jit_ic_check_global_hit,
    #[cfg(feature = "ic-check")]
    ic_check_global_var_ptr: jit_ic_check_global_var_ptr,
    #[cfg(feature = "ic-check")]
    ic_check_host_call: jit_ic_check_host_call,
    #[cfg(feature = "ic-check")]
    ic_check_bound_call: jit_ic_check_bound_call,
    #[cfg(feature = "ic-check")]
    ic_check_instanceof: jit_ic_check_instanceof,
    #[cfg(feature = "ic-check")]
    ic_check_construct: jit_ic_check_construct,
};

/// Verifies a JIT or Baseline inline-cache property hit against the uncached lookup.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_prop_hit(
    ctx: *mut JitContext,
    obj_bits: u64,
    proto_id: u32,
    name_idx: u32,
    ic_idx: u32,
    hit_bits: u64,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_own_ic",
        1 => "jit_proto_ic",
        2 => "baseline_own_ic",
        3 => "baseline_proto_ic",
        4 => "jit_runtime_ic",
        5 => "jit_dict_ic",
        _ => "jit_unknown_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_prop_const(
        JsValue::from_bits(obj_bits),
        effective_proto_id,
        name_idx,
        ic_idx as u16,
        JsValue::from_bits(hit_bits),
        "GetPropIc",
        kind,
    );
}

/// Verifies a JIT or Baseline inline-cache global hit against the uncached lookup.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_global_hit(
    ctx: *mut JitContext,
    proto_id: u32,
    name_idx: u32,
    hit_bits: u64,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_global_ic",
        1 => "baseline_global_ic",
        _ => "jit_unknown_global_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_global_const(
        effective_proto_id,
        name_idx,
        JsValue::from_bits(hit_bits),
        "GetGlobal",
        kind,
    );
}

/// Verifies a JIT or Baseline direct `globalThis` `var_cell_ptr` read or write
/// against a freshly computed `Vm::global_var_cell_info(name)`.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_ic_check_global_var_ptr(
    ctx: *mut JitContext,
    cached_ptr: *mut u64,
    proto_id: u32,
    name_idx: u32,
    is_write: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &mut *vm_ptr };
    let name_arc = vm.read_const_str_arc(effective_proto_id, name_idx as u16);
    let name = name_arc.as_deref().unwrap_or("");
    let computed = vm.global_var_cell_info(name);
    let ok = match computed {
        Some(crate::vm::GlobalVarSlot::ArenaPtr(computed_ptr, _, computed_writable)) => {
            computed_ptr == cached_ptr && (is_write == 0 || computed_writable != 0)
        }
        Some(crate::vm::GlobalVarSlot::DictIdx(idx, computed_writable)) => {
            let expected_ptr = vm.cur_realm.global_this.as_handle().and_then(|gt| {
                let cell = gt.index();
                vm.heap.side_tables().dict_props.get(&cell).map(|d| {
                    // SAFETY: `idx` comes from `dict.get_index(key)` which is in bounds.
                    let (base_ptr, _) = d.entries_ptr_len();
                    unsafe {
                        base_ptr
                            .add(idx as usize * crate::heap::DictProperties::ENTRY_STRIDE)
                            .add(crate::heap::DictProperties::ENTRY_VALUE_OFFSET)
                            .cast::<u64>()
                    }
                })
            });
            expected_ptr == Some(cached_ptr) && (is_write == 0 || computed_writable != 0)
        }
        None => false,
    };
    if !ok {
        eprintln!(
            "[ic-check] global var_cell_ptr mismatch proto={effective_proto_id} name={name:?} \
             is_write={is_write} cached_ptr={cached_ptr:p} computed={computed:?} \
             realm={} struct_epoch={}",
            vm.current_realm.index(),
            vm.heap.global_struct_epoch,
        );
        std::process::abort();
    }
}

/// Verifies a JIT host-call IC hit against the callee's native function identity.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_host_call(
    ctx: *mut JitContext,
    callee_bits: u64,
    expected_native_id: u32,
    proto_id: u32,
    call_ic_idx: u32,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_host_method_ic",
        1 => "jit_fast_host_ic",
        _ => "jit_unknown_host_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_host_call(
        callee_bits,
        expected_native_id,
        effective_proto_id,
        call_ic_idx as u16,
        kind,
    );
}

/// Verifies a JIT bound-call IC hit against the bound function's target and `this`.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_bound_call(
    ctx: *mut JitContext,
    callee_bits: u64,
    expected_target_bits: u64,
    expected_this_bits: u64,
    proto_id: u32,
    call_ic_idx: u32,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_bound_call_ic",
        1 => "jit_dyn_bound_call_ic",
        _ => "jit_unknown_bound_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_bound_call(
        callee_bits,
        expected_target_bits,
        expected_this_bits,
        effective_proto_id,
        call_ic_idx as u16,
        kind,
    );
}

/// Verifies a JIT `instanceof` IC hit against the uncached `instanceof` evaluation.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_instanceof(
    ctx: *mut JitContext,
    lhs_bits: u64,
    rhs_bits: u64,
    cached_res: u32,
    proto_id: u32,
    pc: u32,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_instanceof_ic",
        _ => "jit_unknown_instanceof_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_instanceof(
        JsValue::from_bits(lhs_bits),
        JsValue::from_bits(rhs_bits),
        cached_res != 0,
        effective_proto_id,
        pc,
        kind,
    );
}

/// Verifies a JIT construct IC hit against the callee's target proto and prototype property.
#[cfg(feature = "ic-check")]
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_ic_check_construct(
    ctx: *mut JitContext,
    callee_bits: u64,
    expected_target_proto_id: u32,
    expected_prototype_bits: u64,
    proto_id: u32,
    pc: u32,
    kind_code: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `vm` remain valid and exclusively borrowed for this synchronous call.
    let (vm_ptr, ctx_proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return;
    }
    let effective_proto_id = if proto_id == u32::MAX {
        ctx_proto_id
    } else {
        proto_id
    };
    let kind = match kind_code {
        0 => "jit_construct_ic",
        1 => "jit_new_direct_ic",
        _ => "jit_unknown_construct_ic",
    };
    // SAFETY: `vm_ptr` is valid for the duration of the JIT frame.
    let vm = unsafe { &*vm_ptr };
    vm.ic_check_verify_construct(
        callee_bits,
        expected_target_proto_id,
        expected_prototype_bits,
        effective_proto_id,
        pc,
        kind,
    );
}

#[inline]
fn record_rt_call_ctx(ctx: *mut JitContext, name: &'static str) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed
    // for the duration of this synchronous trampoline call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return;
    }
    // SAFETY: Exclusive mutable access to `Vm` for the duration of the check/increment.
    unsafe {
        (*vm_ptr).record_jit_runtime_call(name);
    }
}

/// Coerces and concatenates `count` values at `args_ptr` into a single inline, flat, or UTF-16 string.
///
/// When `is_template == 0` (`+` chain), non-primitive operands are first converted via
/// `ToPrimitive(val, "default")` before `ToString`. When `is_template != 0` (template
/// literal), operands are converted directly with `ToString`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_concat_n(
    ctx: *mut JitContext,
    args_ptr: *const u64,
    count: u32,
    is_template: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_concat_n");
    if count == 0 {
        return with_ctx_vm_gc_retry(
            ctx,
            JsValue::undefined().to_bits(),
            &[],
            |vm, _frame_idx, _proto_id| Ok(JsValue::from_handle(vm.heap.alloc_str("")?).to_bits()),
        );
    }
    if args_ptr.is_null() {
        return JsValue::undefined().to_bits();
    }
    // SAFETY: Caller guarantees `args_ptr` points to `count` valid `u64`-encoded `JsValue` slots.
    let raw = unsafe { std::slice::from_raw_parts(args_ptr, count as usize) };
    with_ctx_vm_gc_retry(
        ctx,
        JsValue::undefined().to_bits(),
        &[],
        |vm, _frame_idx, _proto_id| {
            let mut stack_vals = [JsValue::undefined(); 16];
            let mut heap_vals;
            let vals: &mut [JsValue] = if raw.len() <= stack_vals.len() {
                for (dst, &bits) in stack_vals.iter_mut().zip(raw.iter()) {
                    *dst = JsValue::from_bits(bits);
                }
                &mut stack_vals[..raw.len()]
            } else {
                heap_vals = Vec::with_capacity(raw.len());
                for &bits in raw {
                    heap_vals.push(JsValue::from_bits(bits));
                }
                &mut heap_vals
            };
            if vals.iter().any(|v| {
                v.as_int().is_none()
                    && v.as_bool().is_none()
                    && !v.is_nullish()
                    && !v.as_handle().is_some_and(|h| h.kind() == HeapKind::String)
            }) {
                vm.stats.jit_slow_concat_n += 1;
            }
            if is_template == 0
                && vals.iter().any(|v| {
                    v.as_handle().is_some_and(|h| {
                        !matches!(
                            h.kind(),
                            HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
                        )
                    })
                })
            {
                let saved_roots = vm.save_roots();
                let res = (|| {
                    for &v in vals.iter() {
                        if v.as_handle().is_some() {
                            vm.push_root(v);
                        }
                    }
                    for slot in vals.iter_mut() {
                        let v = *slot;
                        if let Some(h) = v.as_handle() {
                            if h.kind() == HeapKind::Symbol {
                                return Err(crate::error::EcmaError::TypeError(
                                    "Cannot convert a Symbol value to a string".into(),
                                ));
                            }
                            if !matches!(h.kind(), HeapKind::String | HeapKind::BigInt) {
                                let prim = vm.to_primitive_hint(v, "default")?;
                                if let Some(ph) = prim.as_handle()
                                    && ph.kind() == HeapKind::Symbol
                                {
                                    return Err(crate::error::EcmaError::TypeError(
                                        "Cannot convert a Symbol value to a string".into(),
                                    ));
                                }
                                if prim.as_handle().is_some() {
                                    vm.push_root(prim);
                                }
                                *slot = prim;
                            }
                        }
                    }
                    vm.concat_n_values(vals)
                })();
                vm.restore_roots(saved_roots);
                return Ok(res?.to_bits());
            }
            Ok(vm.concat_n_values(vals)?.to_bits())
        },
    )
}

/// Allocates a dense rest-parameter array containing `count` values from `args_ptr`.
///
/// Returns `JsValue::empty().to_bits()` on allocation error so the caller falls back
/// to the slow path.
/// Runtime fallback for `OpCode::CallApplyArgs` when the callee is not a direct JIT target
/// or when `Function.prototype.apply` / `callee.apply` may have been overridden.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_call_apply_args(
    ctx: *mut JitContext,
    callee_bits: u64,
    this_bits: u64,
    call_ic_idx: u32,
) -> u64 {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    let Some(vm) = (unsafe { c.vm.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    vm.record_jit_runtime_call("jit_call_apply_args");
    let args_base = c.cur_args_base;
    let argc = c.cur_argc as usize;
    let callee_val = JsValue::from_bits(callee_bits);
    let this_val = JsValue::from_bits(this_bits);
    let _ = vm;
    with_ctx_vm_rooted(
        ctx,
        JsValue::empty().to_bits(),
        |vm, _frame_idx, proto_id| {
            vm.with_temp_roots(&[callee_val, this_val], |vm| {
                vm.call_apply_args_value(
                    callee_val,
                    this_val,
                    args_base,
                    argc,
                    proto_id,
                    call_ic_idx as u16,
                )
                .map(JsValue::to_bits)
            })
        },
    )
}

/// Runtime fallback for `OpCode::CallSpreadArgs` when `Array.prototype[Symbol.iterator]`
/// was modified or when the callee is not a direct JIT target.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_call_spread_args(
    ctx: *mut JitContext,
    callee_bits: u64,
    this_bits: u64,
    call_ic_idx: u32,
) -> u64 {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    let Some(vm) = (unsafe { c.vm.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    vm.record_jit_runtime_call("jit_call_spread_args");
    let args_base = c.cur_args_base;
    let argc = c.cur_argc as usize;
    let callee_val = JsValue::from_bits(callee_bits);
    let this_val = JsValue::from_bits(this_bits);
    let _ = vm;
    with_ctx_vm_rooted(
        ctx,
        JsValue::empty().to_bits(),
        |vm, _frame_idx, proto_id| {
            vm.with_temp_roots(&[callee_val, this_val], |vm| {
                vm.call_spread_args_value(
                    callee_val,
                    this_val,
                    args_base,
                    argc,
                    proto_id,
                    call_ic_idx as u16,
                )
                .map(JsValue::to_bits)
            })
        },
    )
}

/// Runtime helper for `OpCode::SliceArgs` (`[].slice.call(arguments[, start[, end]])`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_slice_args(
    ctx: *mut JitContext,
    argc_mode: u32,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    let Some(c) = (unsafe { ctx.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    let args_base = c.cur_args_base;
    let argc = c.cur_argc as usize;
    let start_val = JsValue::from_bits(start_bits);
    let end_val = JsValue::from_bits(end_bits);
    let Some(vm) = (unsafe { c.vm.as_mut() }) else {
        return JsValue::undefined().to_bits();
    };
    vm.record_jit_runtime_call("jit_slice_args");
    let _ = vm;
    with_ctx_vm_rooted(
        ctx,
        JsValue::empty().to_bits(),
        |vm, _frame_idx, _proto_id| {
            vm.with_temp_roots(&[start_val, end_val], |vm| {
                vm.slice_args_value(args_base, argc, argc_mode as u8, start_val, end_val, false)
                    .map(JsValue::to_bits)
            })
        },
    )
}

/// Allocates a JS rest-parameter array from `count` NaN-boxed argument values at `args_ptr`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_alloc_rest_array(
    ctx: *mut JitContext,
    args_ptr: *const u64,
    count: u32,
) -> u64 {
    let empty_bits = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty_bits;
    }
    record_rt_call_ctx(ctx, "jit_alloc_rest_array");
    let raw: &[u64] = if count > 0 && !args_ptr.is_null() {
        // SAFETY: caller holds `count` initialized NaN-boxed values at `args_ptr`.
        unsafe { slice::from_raw_parts(args_ptr, count as usize) }
    } else {
        &[]
    };
    with_ctx_vm_rooted(ctx, empty_bits, |vm, _frame_idx, _proto_id| {
        vm.stats.jit_exit_rest_array_alloc += 1;
        let mark = vm.save_roots();
        for &bits in raw {
            vm.push_root(JsValue::from_bits(bits));
        }
        if vm.needs_gc_safepoint()
            && let Err(err) = vm.gc_safepoint()
        {
            vm.restore_roots(mark);
            return Err(err);
        }
        let alloc = |vm: &mut Vm| {
            if raw.len() <= crate::heap::INLINE_ARRAY_CAP {
                vm.heap.alloc_inline_array_bits(raw)
            } else {
                let mut elems = Vec::with_capacity(raw.len());
                for &bits in raw {
                    elems.push(JsValue::from_bits(bits));
                }
                vm.heap.alloc_array(elems)
            }
        };
        let res = match alloc(vm) {
            Err(EcmaError::OutOfMemory) => {
                vm.collect_garbage_with_reason(crate::vm::GcReason::OverLimit);
                alloc(vm)
            }
            other => other,
        };
        vm.restore_roots(mark);
        Ok(JsValue::from_handle(res?).to_bits())
    })
}

/// Allocates an ordinary instance object for a direct-callable non-derived constructor.
///
/// Returns `JsValue::empty().to_bits()` when `callee` is derived, non-constructor,
/// has a non-object own `prototype` override, or allocation fails, signaling the caller
/// to fall back to `jit_construct`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_alloc_ctor_instance(ctx: *mut JitContext, callee_bits: u64) -> u64 {
    let empty_bits = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty_bits;
    }
    record_rt_call_ctx(ctx, "jit_alloc_ctor_instance");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty_bits;
    }
    let Some(ch) = JsValue::from_bits(callee_bits).as_handle() else {
        return empty_bits;
    };
    if ch.kind() != HeapKind::Function {
        return empty_bits;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this synchronous trampoline call.
    let vm = unsafe { &mut *vm_ptr };
    let (proto_id, is_derived, is_non_ctor, cached_proto, props_bag) = match vm.heap.func(ch) {
        Some(f) => (
            f.proto_id(),
            f.super_ctor().is_some(),
            f.is_async() || f.is_generator() || vm.is_non_ctor_closure(f),
            f.prototype(),
            f.props(),
        ),
        None => return empty_bits,
    };
    if is_derived || is_non_ctor {
        return empty_bits;
    }
    if let Some(bag) = props_bag
        && let Some(prop_val) = vm.heap.get_own_property(bag, "prototype", &vm.shapes)
        && prop_val
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Object && cached_proto.is_some_and(|cp| cp != h))
    {
        return empty_bits;
    }
    let mark = vm.save_roots();
    vm.push_root(JsValue::from_handle(ch));
    let proto = match cached_proto {
        Some(p) => Some(p),
        None => match vm.ensure_fn_prototype(ch) {
            Ok(p) => p.or(vm.cur_realm.object_proto),
            Err(_) => {
                vm.restore_roots(mark);
                return empty_bits;
            }
        },
    };
    if let Some(p) = proto {
        vm.mark_proto_chain_as_prototype(p);
    }
    let overflow_cap = vm
        .protos
        .get(proto_id as usize)
        .map_or(0, Vm::proto_ctor_overflow_cap);
    let res = if overflow_cap > 0 {
        vm.heap.alloc_object_with_overflow_cap(proto, overflow_cap)
    } else {
        vm.heap.alloc_object(proto)
    };
    vm.restore_roots(mark);
    match res {
        Ok(inst) => JsValue::from_handle(inst).to_bits(),
        Err(_) => empty_bits,
    }
}

/// Records `obj_idx` in `Heap::remembered_set` when it belongs to the old generation.
///
/// Never allocates, triggers GC, or throws; safe to call without flushing JIT registers.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_write_barrier(ctx: *mut JitContext, obj_idx: u32) {
    if ctx.is_null() {
        return;
    }
    record_rt_call_ctx(ctx, "jit_write_barrier");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if !vm_ptr.is_null() {
            (*vm_ptr).heap.write_barrier(obj_idx as usize);
        }
    }
}

/// Records `cell` in `Heap::remembered_set` when it belongs to the old generation.
///
/// Never allocates, triggers GC, or throws; safe to call without flushing JIT registers.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_barrier_cell(ctx: *mut JitContext, cell: u32) {
    if ctx.is_null() {
        return;
    }
    record_rt_call_ctx(ctx, "jit_barrier_cell");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if !vm_ptr.is_null() {
            (*vm_ptr).heap.write_barrier(cell as usize);
        }
    }
}

/// Performs a zero-allocation inline shape transition on an ordinary object.
///
/// Returns `1` on hit and `0` on miss. Never allocates, triggers GC, or throws.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_set_prop_transition(
    ctx: *mut JitContext,
    obj_bits: u64,
    val_bits: u64,
    old_shape: u32,
    new_shape: u32,
    slot: u32,
    expected_proto_idx: u32,
    _expected_ver: u64,
) -> u8 {
    if ctx.is_null() {
        return 0;
    }
    record_rt_call_ctx(ctx, "jit_set_prop_transition");
    let Some(handle) = JsValue::from_bits(obj_bits).as_handle() else {
        return 0;
    };
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            return 0;
        }
        let vm = &mut *vm_ptr;
        let ok = if let Some(obj_proto) = vm.heap.obj(handle).and_then(|o| o.proto()) {
            obj_proto.index() == expected_proto_idx
                && vm.heap.transition_object_slot(
                    handle,
                    crate::shape::ShapeId(old_shape),
                    crate::shape::ShapeId(new_shape),
                    slot,
                    JsValue::from_bits(val_bits),
                    Some(obj_proto),
                )
        } else {
            expected_proto_idx == 0
                && vm.heap.transition_object_slot(
                    handle,
                    crate::shape::ShapeId(old_shape),
                    crate::shape::ShapeId(new_shape),
                    slot,
                    JsValue::from_bits(val_bits),
                    None,
                )
        };
        u8::from(ok)
    }
}

/// Runs an opcode helper that can run user code or collect garbage.
///
/// Records `pc + 1` as the active frame's `ip` for stack traces, hands the fuel
/// budget to the VM and back, roots `roots`, and collects when due. No
/// temporary frame or register is used.
#[inline]
fn with_ctx_vm_op<R>(
    ctx: *mut JitContext,
    default: R,
    pc: u32,
    roots: &[JsValue],
    f: impl FnOnce(&mut Vm, u32) -> Result<R, EcmaError>,
) -> R {
    if ctx.is_null() {
        return default;
    }
    // SAFETY: `ctx` is non-null and exclusively accessed for this call.
    let fuel = unsafe {
        (*ctx).resume_pc = pc;
        (*ctx).fuel
    };
    with_ctx_vm_rooted(ctx, default, |vm, frame_idx, proto_id| {
        let active = active_frame(vm, frame_idx);
        if let Some(frame) = vm.frames.get_mut(active) {
            frame.ip = pc as usize + 1;
        }
        vm.fuel = fuel;
        let res = vm.with_temp_roots(roots, |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            f(vm, proto_id)
        });
        // SAFETY: `ctx` remains valid after the helper body returns.
        unsafe {
            (*ctx).fuel = vm.fuel;
        }
        res
    })
}

/// Loads a private accessor's getter (`is_setter == 0`) or setter (`is_setter != 0`)
/// directly from the object's side table without allocating or throwing.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_load_private_accessor(
    ctx: *mut JitContext,
    obj_bits: u64,
    slot: u32,
    is_setter: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_load_private_accessor");
    // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return JsValue::undefined().to_bits();
    }
    // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
    let vm = unsafe { &*vm_ptr };
    let Some(handle) = JsValue::from_bits(obj_bits).as_handle() else {
        return JsValue::undefined().to_bits();
    };
    let Some(pair) = vm.heap.get_accessor(handle.index(), slot) else {
        return JsValue::undefined().to_bits();
    };
    let val = if is_setter == 0 {
        pair.getter
    } else {
        pair.setter
    };
    val.unwrap_or_else(JsValue::undefined).to_bits()
}

/// Reads a private member (`#name`) and records the site's inline cache.
pub extern "C" fn jit_get_private(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    ic_idx: u32,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_get_private");
    let obj = JsValue::from_bits(obj_bits);
    with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        &[obj],
        |vm, proto_id| {
            let ic_idx = ic_idx as u16;
            if let Some(v) = vm.try_get_private_ic(obj, proto_id, ic_idx) {
                return Ok(v.to_bits());
            }
            let key = vm.const_private_key(proto_id, name_idx as u16);
            let prev_kind = vm.jit_prop_exit_kind;
            vm.jit_prop_exit_kind = 3;
            let res = vm.exec_get_private(obj, key, proto_id, ic_idx);
            vm.jit_prop_exit_kind = prev_kind;
            Ok(res?.to_bits())
        },
    )
}

/// Writes a private field (`#name`) and records the site's inline cache.
pub extern "C" fn jit_set_private(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    val_bits: u64,
    ic_idx: u32,
    pc: u32,
) -> i32 {
    record_rt_call_ctx(ctx, "jit_set_private");
    let obj = JsValue::from_bits(obj_bits);
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_op(ctx, 1, pc, &[obj, val], |vm, proto_id| {
        let ic_idx = ic_idx as u16;
        if !vm.try_set_private_ic(obj, val, proto_id, ic_idx) {
            let key = vm.const_private_key(proto_id, name_idx as u16);
            let prev_kind = vm.jit_prop_exit_kind;
            vm.jit_prop_exit_kind = 4;
            let res = vm.exec_set_private(obj, key, val, proto_id, ic_idx);
            vm.jit_prop_exit_kind = prev_kind;
            res?;
        }
        Ok(0)
    })
}

/// Evaluates `#name in obj` and records the site's inline cache.
pub extern "C" fn jit_has_private(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    ic_idx: u32,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_has_private");
    let obj = JsValue::from_bits(obj_bits);
    with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        &[obj],
        |vm, proto_id| {
            vm.stats.jit_exit_private_method_or_in += 1;
            Ok(vm
                .op_has_private(proto_id, obj, name_idx as u16, ic_idx as u16)?
                .to_bits())
        },
    )
}

/// Evaluates `lhs instanceof rhs`.
pub extern "C" fn jit_instanceof(
    ctx: *mut JitContext,
    lhs_bits: u64,
    rhs_bits: u64,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_instanceof");
    let lhs = JsValue::from_bits(lhs_bits);
    let rhs = JsValue::from_bits(rhs_bits);
    with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        &[lhs, rhs],
        |vm, proto_id| {
            Ok(JsValue::from_bool(vm.exec_instanceof_ic(proto_id, pc, lhs, rhs)?).to_bits())
        },
    )
}

/// Runs the `RuntimeOp` with discriminant `op` on operands `a` and `b`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_runtime_op(
    ctx: *mut JitContext,
    op: u32,
    imm: u32,
    a_bits: u64,
    b_bits: u64,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_runtime_op");
    let a = JsValue::from_bits(a_bits);
    let b = JsValue::from_bits(b_bits);
    // `ForInHasKey` cannot allocate, throw, run user code, or collect; skip GC safepoint,
    // temp rooting, fuel sync, and context pointer refreshes.
    if op == RuntimeOp::ForInHasKey as u32 {
        return with_ctx_vm(
            ctx,
            JsValue::from_bool(false).to_bits(),
            |vm, _frame_idx, proto_id| {
                Ok(vm
                    .runtime_op(proto_id, RuntimeOp::ForInHasKey, imm, a, b)?
                    .to_bits())
            },
        );
    }
    with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        &[a, b],
        |vm, proto_id| {
            let op = RuntimeOp::from_code(op)
                .ok_or_else(|| EcmaError::TypeError(format!("invalid runtime op {op}")))?;
            if op == RuntimeOp::GetIterator {
                vm.stats.jit_slow_iter_step += 1;
            }
            if op == RuntimeOp::ObjectKeys
                && imm != 0
                && imm != u32::from(u16::MAX)
                && !ctx.is_null()
            {
                // SAFETY: `ctx` is valid during this synchronous helper call.
                let reg_base = unsafe { (*ctx).reg_base };
                let s0 = reg_base.saturating_add(imm as usize);
                if let Some(slot) = vm.reg_stack.get_mut(s0) {
                    *slot = JsValue::undefined();
                }
                if let Some(slot) = vm.reg_stack.get_mut(s0.saturating_add(1)) {
                    *slot = JsValue::undefined();
                }
            }
            Ok(vm.runtime_op(proto_id, op, imm, a, b)?.to_bits())
        },
    )
}

/// Evaluates `new callee(...args)` with `argc` arguments at `args_ptr`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_construct(
    ctx: *mut JitContext,
    callee_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_construct");
    let callee = JsValue::from_bits(callee_bits);
    let raw: &[u64] = if argc > 0 && !args_ptr.is_null() {
        // SAFETY: the Cranelift stack slot holds `argc` initialized values.
        unsafe { slice::from_raw_parts(args_ptr, argc as usize) }
    } else {
        &[]
    };
    // Callee plus arguments, on the stack for the common arities.
    const INLINE: usize = 9;
    let mut inline = [JsValue::undefined(); INLINE];
    let mut spill = Vec::new();
    let roots: &[JsValue] = if raw.len() < INLINE {
        inline[0] = callee;
        for (dst, &bits) in inline[1..].iter_mut().zip(raw) {
            *dst = JsValue::from_bits(bits);
        }
        &inline[..=raw.len()]
    } else {
        spill.reserve(raw.len() + 1);
        spill.push(callee);
        spill.extend(raw.iter().copied().map(JsValue::from_bits));
        &spill
    };
    with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        roots,
        |vm, proto_id| {
            vm.stats.jit_slow_construct += 1;
            vm.stats.jit_exit_construct_slow += 1;
            Ok(vm
                .exec_new_at_site(proto_id, pc, callee, &roots[1..])?
                .to_bits())
        },
    )
}

/// Roots the `count` scalar-replaced values at `vals_ptr` across a collecting
/// helper call. Returns the mark for [`jit_window_exit`].
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_window_enter(ctx: *mut JitContext, vals_ptr: *const u64, count: u32) -> u32 {
    record_rt_call_ctx(ctx, "jit_window_enter");
    let raw: &[u64] = if count > 0 && !vals_ptr.is_null() {
        // SAFETY: the Cranelift stack slot holds `count` initialized values.
        unsafe { slice::from_raw_parts(vals_ptr, count as usize) }
    } else {
        &[]
    };
    with_ctx_vm(ctx, 0, |vm, _frame_idx, _proto_id| {
        let mark = vm.temp_roots.len();
        for &bits in raw {
            vm.push_root(JsValue::from_bits(bits));
        }
        Ok(mark as u32)
    })
}

/// Removes the roots of [`jit_window_enter`].
///
/// Returns `1` when the call failed. The error is dropped, because the caller
/// deopts and the interpreter replays the window and raises it at the exact
/// instruction with the objects materialized.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_window_exit(ctx: *mut JitContext, mark: u32) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    record_rt_call_ctx(ctx, "jit_window_exit");
    with_ctx_vm(ctx, (), |vm, _frame_idx, _proto_id| {
        vm.temp_roots.truncate(mark as usize);
        Ok(())
    });
    // SAFETY: `ctx` is non-null and exclusively accessed for this call.
    unsafe {
        if (*ctx).has_error == 0 {
            return 0;
        }
        (*ctx).has_error = 0;
        (*ctx).pending_error = None;
    }
    1
}

/// Installs the handler record of `OpCode::PushTry` on the active frame.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_push_try(
    ctx: *mut JitContext,
    catch_target: u32,
    catch_reg: u32,
    finally_target: u32,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed
    // for the duration of this synchronous trampoline call.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            return;
        }
        let vm = &mut *vm_ptr;
        if vm.jit_stats_enabled {
            vm.record_jit_runtime_call("jit_push_try");
        }
        let frame_idx = active_frame(vm, (*ctx).frame_idx);
        vm.exec_push_try(frame_idx, catch_target, catch_reg as u16, finally_target);
    }
}

/// Records a `TypeError` when a derived constructor returns a non-undefined primitive.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_throw_derived_ctor_return(ctx: *mut JitContext) {
    if ctx.is_null() {
        return;
    }
    record_error(
        ctx,
        EcmaError::TypeError("Derived constructors may only return object or undefined".into()),
    );
}

/// Removes the innermost handler record (`OpCode::PopTry`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_pop_try(ctx: *mut JitContext) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed
    // for the duration of this synchronous trampoline call.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            return;
        }
        let vm = &mut *vm_ptr;
        if vm.jit_stats_enabled {
            vm.record_jit_runtime_call("jit_pop_try");
        }
        let frame_idx = active_frame(vm, (*ctx).frame_idx);
        vm.exec_pop_try(frame_idx);
    }
}

/// [`jit_call_spread`] kind: `f(...args)` and `o.m(...args)`.
pub const SPREAD_CALL: u32 = 0;
/// [`jit_call_spread`] kind: direct `eval(...args)`.
pub const SPREAD_DIRECT_EVAL: u32 = 1;
/// [`jit_call_spread`] kind: `new f(...args)`.
pub const SPREAD_NEW: u32 = 2;

/// Calls `callee` with the elements of the compiler-built array `args_bits`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_call_spread(
    ctx: *mut JitContext,
    kind: u32,
    callee_bits: u64,
    this_bits: u64,
    args_bits: u64,
    pc: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_call_spread");
    let callee = JsValue::from_bits(callee_bits);
    let this_val = JsValue::from_bits(this_bits);
    let args_val = JsValue::from_bits(args_bits);
    let res = with_ctx_vm_op(
        ctx,
        JsValue::undefined().to_bits(),
        pc,
        &[callee, this_val, args_val],
        |vm, _proto_id| {
            vm.stats.jit_exit_call_spread += 1;
            const INLINE: usize = 8;
            let mut inline = [JsValue::undefined(); INLINE];
            let mut spill = Vec::new();
            let args: &[JsValue] = match args_val.as_handle().and_then(|h| vm.heap.array(h)) {
                Some(vec) if vec.len() <= INLINE => {
                    let len = vec.len();
                    inline[..len].copy_from_slice(vec.as_slice());
                    &inline[..len]
                }
                Some(vec) => {
                    spill.extend_from_slice(vec.as_slice());
                    &spill
                }
                None => &[],
            };
            let mark = vm.save_roots();
            for &arg in args {
                vm.push_root(arg);
            }
            let prev_reentry = vm.set_jit_reentry_caller(if kind == SPREAD_NEW {
                "construct"
            } else {
                "call_value"
            });
            let out = match kind {
                SPREAD_NEW => vm.exec_new(callee, args),
                SPREAD_DIRECT_EVAL => {
                    vm.ensure_top_frame_context();
                    vm.direct_eval_call = true;
                    let out = vm.call_value(callee, this_val, args);
                    vm.direct_eval_call = false;
                    out
                }
                _ => match call_compiled(vm, callee, this_val, args) {
                    Some(r) => r,
                    None => vm.call_value(callee, this_val, args),
                },
            };
            vm.restore_jit_reentry_caller(prev_reentry);
            vm.restore_roots(mark);
            Ok(out?.to_bits())
        },
    );
    if kind == SPREAD_DIRECT_EVAL {
        with_ctx_vm(ctx, (), |vm, frame_idx, _proto_id| {
            if let Some(h) = vm
                .frames
                .get(active_frame(vm, frame_idx))
                .and_then(|f| f.context())
            {
                // SAFETY: `ctx` is non-null inside `with_ctx_vm`.
                unsafe {
                    (*ctx).context_bits = JsValue::from_handle(h).to_bits();
                }
            }
            Ok(())
        });
    }
    res
}

/// [`jit_iterator_next`] status: `out` holds the iterator result object.
pub const ITER_STEP_OBJECT: u32 = 0;
/// [`jit_iterator_next`] status: not done, and `out` holds the value.
pub const ITER_STEP_VALUE: u32 = 1;
/// [`jit_iterator_next`] status: iteration finished.
pub const ITER_STEP_DONE: u32 = 2;
/// `fast_iter` kind tag: ordinary dense `Array`.
pub const FAST_ITER_ARRAY: u32 = 1;
/// `fast_iter` kind tag: `Map` entries iterator.
pub const FAST_ITER_MAP: u32 = 2;
/// `fast_iter` kind tag: `Set` values iterator.
pub const FAST_ITER_SET: u32 = 3;

/// Materializes a genuine `HeapObject::Iterator` at the given cursor without touching
/// `(*ctx).has_error` or `(*ctx).pending_error` (safe to call from `error_block`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_materialize_iter(
    ctx: *mut JitContext,
    kind: u32,
    source_bits: u64,
    index: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_materialize_iter");
    let source_val = JsValue::from_bits(source_bits);
    with_ctx_vm(ctx, source_bits, |vm, _, _| {
        let Some(h) = source_val.as_handle() else {
            return Ok(source_bits);
        };
        let source = match kind {
            FAST_ITER_ARRAY if h.kind() == HeapKind::Array => crate::heap::IteratorSource::Array {
                array: h,
                index: index as usize,
            },
            FAST_ITER_MAP if h.kind() == HeapKind::Map => crate::heap::IteratorSource::Map {
                map: h,
                index: index as usize,
            },
            FAST_ITER_SET if h.kind() == HeapKind::Set => crate::heap::IteratorSource::Set {
                set: h,
                index: index as usize,
            },
            _ => return Ok(source_bits),
        };
        Ok(
            match vm
                .heap
                .alloc(crate::HeapObject::Iterator(crate::heap::JsIterator {
                    source,
                })) {
                Ok(it) => JsValue::from_handle(it).to_bits(),
                Err(_) => source_bits,
            },
        )
    })
}

/// Steps a non-allocated `Map` or `Set` iterator without creating a `JsIterator`
/// or a `{ value, done }` result object. Returns `ITER_STEP_VALUE`, `ITER_STEP_DONE`,
/// or `ITER_STEP_OBJECT` when the caller must materialize a real iterator.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_collection_iter_next(
    ctx: *mut JitContext,
    kind: u32,
    source_bits: u64,
    idx_ptr: *mut u32,
    out_ptr: *mut u64,
    pc: u32,
) -> u32 {
    if idx_ptr.is_null() || out_ptr.is_null() {
        return ITER_STEP_OBJECT;
    }
    record_rt_call_ctx(ctx, "jit_collection_iter_next");
    // SAFETY: Caller passes valid writable Cranelift stack slots.
    let index = unsafe { *idx_ptr as usize };
    let source_val = JsValue::from_bits(source_bits);
    let (status, next_idx, out_val) = with_ctx_vm_op(
        ctx,
        (ITER_STEP_OBJECT, index, JsValue::undefined()),
        pc,
        &[source_val],
        |vm, _proto_id| {
            let Some(h) = source_val.as_handle() else {
                return Ok((ITER_STEP_OBJECT, index, JsValue::undefined()));
            };
            if vm.array_props_len > 0 && vm.array_props.contains_key(&h)
                || !vm.instance_protos.is_empty() && vm.instance_protos.contains_key(&h)
            {
                return Ok((ITER_STEP_OBJECT, index, JsValue::undefined()));
            }
            match kind {
                FAST_ITER_MAP => {
                    let pair = vm
                        .heap
                        .map(h)
                        .and_then(|m| m.entries.next_from(index).map(|(n, &e)| (n, e)));
                    if let Some((next, (k, v))) = pair {
                        let arr = vm
                            .heap
                            .alloc_inline_array_bits(&[k.to_bits(), v.to_bits()])?;
                        Ok((ITER_STEP_VALUE, next, JsValue::from_handle(arr)))
                    } else {
                        Ok((ITER_STEP_DONE, index, JsValue::undefined()))
                    }
                }
                FAST_ITER_SET => {
                    let elem = vm
                        .heap
                        .js_set(h)
                        .and_then(|s| s.entries.next_from(index).map(|(n, &v)| (n, v)));
                    if let Some((next, v)) = elem {
                        Ok((ITER_STEP_VALUE, next, v))
                    } else {
                        Ok((ITER_STEP_DONE, index, JsValue::undefined()))
                    }
                }
                _ => Ok((ITER_STEP_OBJECT, index, JsValue::undefined())),
            }
        },
    );
    // SAFETY: Caller passes valid writable Cranelift stack slots.
    unsafe {
        *idx_ptr = next_idx as u32;
        *out_ptr = out_val.to_bits();
    }
    status
}

/// Runs one `OpCode::IteratorNext` step and writes its value to `out`.
///
/// With `unboxed != 0` a built-in iterator allocates no result object.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_iterator_next(
    ctx: *mut JitContext,
    iter_bits: u64,
    input_bits: u64,
    out: *mut u64,
    unboxed: u32,
    pc: u32,
) -> u32 {
    record_rt_call_ctx(ctx, "jit_iterator_next");
    let iter = JsValue::from_bits(iter_bits);
    let input = JsValue::from_bits(input_bits);
    let (status, value) = with_ctx_vm_op(
        ctx,
        (ITER_STEP_OBJECT, JsValue::undefined()),
        pc,
        &[iter, input],
        |vm, _proto_id| {
            vm.stats.jit_slow_iter_step += 1;
            match vm.iterator_step(iter, None, unboxed != 0)? {
                IterStep::Pair(_, true) => Ok((ITER_STEP_DONE, JsValue::undefined())),
                IterStep::Pair(value, false) => Ok((ITER_STEP_VALUE, value)),
                IterStep::Object(step) if Vm::is_js_object(step) => Ok((ITER_STEP_OBJECT, step)),
                IterStep::Object(_) => Err(EcmaError::TypeError(
                    "Iterator result is not an object".into(),
                )),
            }
        },
    );
    if !out.is_null() {
        // SAFETY: `out` points to a writable Cranelift stack slot.
        unsafe {
            out.write(value.to_bits());
        }
    }
    status
}

#[inline]
fn record_error(ctx: *mut JitContext, err: EcmaError) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `ctx` points to a valid, exclusively accessed `JitContext`.
    unsafe {
        (*ctx).pending_error = Some(err);
        (*ctx).has_error = 1;
    }
}

#[inline]
fn with_ctx_vm<R>(
    ctx: *mut JitContext,
    default: R,
    f: impl FnOnce(&mut Vm, usize, u32) -> Result<R, EcmaError>,
) -> R {
    if ctx.is_null() {
        return default;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live and exclusively owned for the duration of
    // this synchronous trampoline call. No references outlive this closure.
    let (vm_ptr, frame_idx, proto_id) = unsafe { ((*ctx).vm, (*ctx).frame_idx, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return default;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; the JIT holds only raw
    // `*mut JitContext` and never aliases `Vm`.
    let vm = unsafe { &mut *vm_ptr };
    match f(vm, frame_idx, proto_id) {
        Ok(v) => v,
        Err(err) => {
            record_error(ctx, err);
            default
        }
    }
}

#[inline]
fn with_ctx_vm_rooted<R>(
    ctx: *mut JitContext,
    default: R,
    f: impl FnOnce(&mut Vm, usize, u32) -> Result<R, EcmaError>,
) -> R {
    if ctx.is_null() {
        return default;
    }
    // SAFETY: `ctx` and its fields remain live and exclusively owned for the duration of
    // this synchronous trampoline call. `regs_ptr` aliases `vm.reg_stack[reg_base..reg_base+reg_count]`,
    // which is already traced by `Vm::collect_garbage`.
    let (vm_ptr, frame_idx, proto_id) = unsafe { ((*ctx).vm, (*ctx).frame_idx, (*ctx).proto_id) };
    if vm_ptr.is_null() {
        return default;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; the JIT holds only raw
    // `*mut JitContext` and never aliases `Vm`.
    let vm = unsafe { &mut *vm_ptr };
    let res = f(vm, frame_idx, proto_id);
    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
    let inline_slots_ptr = vm.heap.inline_slots_raw();
    let slot_gen_ptr = vm.heap.slot_gen_raw();
    let (gic_ptr, gic_len) = vm.global_ic_raw(proto_id);
    if let Some(target) = vm.jit_direct_targets.get_mut(proto_id as usize) {
        target.global_ics_ptr = gic_ptr;
        target.global_ics_len = gic_len;
    }
    let (glex_ptr, glex_len) = vm
        .global_lex_tables
        .get_mut(vm.current_realm.index() as usize)
        .map_or((std::ptr::null_mut(), 0u32), |t| {
            (t.cells.as_mut_ptr(), t.cells.len() as u32)
        });
    let (gdict_ptr, gdict_len) = vm.global_dict_entries_raw();
    let dt_ptr = vm.jit_direct_targets.as_ptr();
    let dt_len = vm.jit_direct_targets.len();
    let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
    let rs_cap = vm.reg_stack.len();
    // SAFETY: `ctx` remains valid and exclusively accessed for this trampoline call.
    // Refresh `regs_ptr` and direct-call/register-stack/global-IC/global-lex base pointers
    // in case a nested call reallocated any VM-owned backing buffer.
    unsafe {
        (*ctx).fast_meta_ptr = fm_ptr;
        (*ctx).fast_meta_len = fm_len;
        (*ctx).inline_slots_ptr = inline_slots_ptr;
        (*ctx).slot_gen_ptr = slot_gen_ptr;
        (*ctx).global_ics_ptr = gic_ptr;
        (*ctx).global_ics_len = gic_len;
        (*ctx).global_lex_ptr = glex_ptr;
        (*ctx).global_lex_len = glex_len;
        (*ctx).global_dict_entries_ptr = gdict_ptr;
        (*ctx).global_dict_entries_len = gdict_len;
        (*ctx).direct_targets_ptr = dt_ptr;
        (*ctx).direct_targets_len = dt_len;
        (*ctx).reg_stack_base_ptr = rs_base;
        (*ctx).reg_stack_cap = rs_cap;
        let reg_base = (*ctx).reg_base;
        if reg_base <= rs_cap {
            (*ctx).regs_ptr = rs_base.add(reg_base);
        }
    }
    match res {
        Ok(v) => v,
        Err(err) => {
            record_error(ctx, err);
            default
        }
    }
}

#[inline]
fn with_ctx_vm_gc_retry<R>(
    ctx: *mut JitContext,
    default: R,
    roots: &[JsValue],
    mut f: impl FnMut(&mut Vm, usize, u32) -> Result<R, EcmaError>,
) -> R {
    with_ctx_vm_rooted(ctx, default, |vm, frame_idx, proto_id| {
        vm.with_temp_roots(roots, |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            match f(vm, frame_idx, proto_id) {
                Err(EcmaError::OutOfMemory) => {
                    vm.collect_garbage_with_reason(crate::vm::GcReason::OverLimit);
                    f(vm, frame_idx, proto_id)
                }
                other => other,
            }
        })
    })
}

/// Computes IEEE-754 floating-point remainder `a % b`.
pub extern "C" fn jit_float_mod(a: f64, b: f64) -> f64 {
    a % b
}

/// Computes IEEE-754 `floor(x)`.
pub extern "C" fn jit_math_floor(x: f64) -> f64 {
    x.floor()
}

/// Computes IEEE-754 `sin(x)`.
pub extern "C" fn jit_math_sin(x: f64) -> f64 {
    x.sin()
}

/// Computes IEEE-754 `cos(x)`.
pub extern "C" fn jit_math_cos(x: f64) -> f64 {
    x.cos()
}

/// Reads a global binding by constant-pool index `name_idx`, populating `proto_global_ic`
/// for plain global bindings.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_get_global(
    ctx: *mut JitContext,
    name_idx: u32,
    allow_missing_for_typeof: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_get_global");
    with_ctx_vm_rooted(
        ctx,
        JsValue::empty().to_bits(),
        |vm, _frame_idx, proto_id| {
            let p_idx = proto_id as usize;
            let n_idx = name_idx as usize;
            let epoch = vm.heap.global_value_epoch;
            let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
            let name = name_arc.as_deref().unwrap_or("");
            let val = vm.get_global_value(name, allow_missing_for_typeof != 0)?;
            if let Some((lex_slot, lex_is_const)) = vm.lookup_global_lex_slot(name) {
                if vm.current_realm.index() == 0 {
                    if vm.proto_global_ic.len() <= p_idx {
                        vm.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                    }
                    let const_len = vm
                        .protos
                        .get(p_idx)
                        .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                    if let Some(row) = vm.proto_global_ic.get_mut(p_idx) {
                        if row.len() < const_len {
                            row.resize(const_len, GlobalIcSlot::EMPTY);
                        }
                        if let Some(slot) = row.get_mut(n_idx) {
                            slot.lex_slot = lex_slot;
                            slot.lex_is_const = u8::from(lex_is_const);
                            slot.var_cell_ptr = std::ptr::null_mut();
                            slot.var_slot_idx = u32::MAX;
                            slot.var_dict_idx = u32::MAX;
                            slot.var_struct_epoch = 0;
                            slot.var_writable = 0;
                            slot.missing_typeof = 0;
                        }
                    }
                }
            } else {
                let var_cell = if vm.current_realm.index() == 0 {
                    vm.global_var_cell_info(name)
                } else {
                    None
                };
                let is_plain = vm.is_cacheable_plain_global(name);
                let cache_missing_typeof = allow_missing_for_typeof != 0
                    && vm.current_realm.index() == 0
                    && var_cell.is_none()
                    && !is_plain
                    && vm.proxy_global_this().is_none()
                    && !vm.cur_realm.globals.contains_key(name)
                    && !vm.has_property_str(vm.cur_realm.global_this, name);
                if var_cell.is_some() || is_plain || cache_missing_typeof {
                    let struct_epoch = vm.heap.global_struct_epoch;
                    if vm.proto_global_ic.len() <= p_idx {
                        vm.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                    }
                    let const_len = vm
                        .protos
                        .get(p_idx)
                        .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                    if let Some(row) = vm.proto_global_ic.get_mut(p_idx) {
                        if row.len() < const_len {
                            row.resize(const_len, GlobalIcSlot::EMPTY);
                        }
                        if let Some(slot) = row.get_mut(n_idx) {
                            slot.lex_slot = u32::MAX;
                            slot.lex_is_const = 0;
                            if let Some(info) = var_cell {
                                match info {
                                    crate::vm::GlobalVarSlot::ArenaPtr(
                                        ptr,
                                        prop_slot,
                                        writable,
                                    ) => {
                                        slot.var_cell_ptr = ptr;
                                        slot.var_slot_idx = prop_slot;
                                        slot.var_dict_idx = u32::MAX;
                                        slot.var_writable = writable;
                                    }
                                    crate::vm::GlobalVarSlot::DictIdx(idx, writable) => {
                                        slot.var_cell_ptr = std::ptr::null_mut();
                                        slot.var_slot_idx = u32::MAX;
                                        slot.var_dict_idx = idx;
                                        slot.var_writable = writable;
                                    }
                                }
                                slot.missing_typeof = 0;
                                slot.var_struct_epoch = struct_epoch;
                                slot.e0.epoch = 0;
                                slot.e1.epoch = 0;
                            } else if is_plain {
                                if vm.current_realm.index() == 0 {
                                    slot.var_cell_ptr = std::ptr::null_mut();
                                    slot.var_slot_idx = u32::MAX;
                                    slot.var_dict_idx = u32::MAX;
                                    slot.var_struct_epoch = 0;
                                    slot.var_writable = 0;
                                    slot.missing_typeof = 0;
                                }
                                if slot.e0.epoch == epoch {
                                    slot.e0.value = val;
                                } else if slot.e1.epoch == epoch {
                                    slot.e1.value = val;
                                } else {
                                    slot.e1 = slot.e0;
                                    slot.e0 = GlobalIcEntry { epoch, value: val };
                                }
                            } else if cache_missing_typeof {
                                slot.var_cell_ptr = std::ptr::null_mut();
                                slot.var_slot_idx = u32::MAX;
                                slot.var_dict_idx = u32::MAX;
                                slot.var_writable = 0;
                                slot.missing_typeof = 1;
                                slot.var_struct_epoch = struct_epoch;
                                slot.e0.epoch = 0;
                                slot.e1.epoch = 0;
                            }
                        }
                    }
                } else if vm.current_realm.index() == 0
                    && let Some(slot) = vm
                        .proto_global_ic
                        .get_mut(p_idx)
                        .and_then(|r| r.get_mut(n_idx))
                {
                    slot.var_cell_ptr = std::ptr::null_mut();
                    slot.var_slot_idx = u32::MAX;
                    slot.var_dict_idx = u32::MAX;
                    slot.var_struct_epoch = 0;
                    slot.var_writable = 0;
                    slot.missing_typeof = 0;
                }
            }
            Ok(val.to_bits())
        },
    )
}

/// Writes a global binding by constant-pool index `name_idx`.
pub extern "C" fn jit_set_global(ctx: *mut JitContext, name_idx: u32, val_bits: u64) -> i32 {
    record_rt_call_ctx(ctx, "jit_set_global");
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_rooted(ctx, 1, |vm, frame_idx, proto_id| {
        let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
        let name = name_arc.as_deref().unwrap_or("");
        let is_strict = vm
            .protos
            .get(proto_id as usize)
            .is_some_and(|p| p.is_strict);
        vm.set_global_value(name, val, is_strict, frame_idx == 0)?;
        if vm.current_realm.index() == 0 {
            let p_idx = proto_id as usize;
            let n_idx = name_idx as usize;
            if let Some((lex_slot, lex_is_const)) = vm.lookup_global_lex_slot(name) {
                if vm.proto_global_ic.len() <= p_idx {
                    vm.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                }
                let const_len = vm
                    .protos
                    .get(p_idx)
                    .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                if let Some(row) = vm.proto_global_ic.get_mut(p_idx) {
                    if row.len() < const_len {
                        row.resize(const_len, GlobalIcSlot::EMPTY);
                    }
                    if let Some(slot) = row.get_mut(n_idx) {
                        slot.lex_slot = lex_slot;
                        slot.lex_is_const = u8::from(lex_is_const);
                        slot.var_cell_ptr = std::ptr::null_mut();
                        slot.var_slot_idx = u32::MAX;
                        slot.var_dict_idx = u32::MAX;
                        slot.var_struct_epoch = 0;
                        slot.var_writable = 0;
                        slot.missing_typeof = 0;
                    }
                }
            } else if let Some(info) = vm.global_var_cell_info(name) {
                let struct_epoch = vm.heap.global_struct_epoch;
                if vm.proto_global_ic.len() <= p_idx {
                    vm.proto_global_ic.resize_with(p_idx + 1, Vec::new);
                }
                let const_len = vm
                    .protos
                    .get(p_idx)
                    .map_or(n_idx + 1, |p| p.constants.len().max(n_idx + 1));
                if let Some(row) = vm.proto_global_ic.get_mut(p_idx) {
                    if row.len() < const_len {
                        row.resize(const_len, GlobalIcSlot::EMPTY);
                    }
                    if let Some(slot) = row.get_mut(n_idx) {
                        slot.lex_slot = u32::MAX;
                        slot.lex_is_const = 0;
                        slot.missing_typeof = 0;
                        match info {
                            crate::vm::GlobalVarSlot::ArenaPtr(ptr, prop_slot, writable) => {
                                slot.var_cell_ptr = ptr;
                                slot.var_slot_idx = prop_slot;
                                slot.var_dict_idx = u32::MAX;
                                slot.var_writable = writable;
                            }
                            crate::vm::GlobalVarSlot::DictIdx(idx, writable) => {
                                slot.var_cell_ptr = std::ptr::null_mut();
                                slot.var_slot_idx = u32::MAX;
                                slot.var_dict_idx = idx;
                                slot.var_writable = writable;
                            }
                        }
                        slot.var_struct_epoch = struct_epoch;
                        slot.e0.epoch = 0;
                        slot.e1.epoch = 0;
                    }
                }
            } else if let Some(slot) = vm
                .proto_global_ic
                .get_mut(p_idx)
                .and_then(|r| r.get_mut(n_idx))
            {
                slot.var_cell_ptr = std::ptr::null_mut();
                slot.var_slot_idx = u32::MAX;
                slot.var_dict_idx = u32::MAX;
                slot.var_struct_epoch = 0;
                slot.var_writable = 0;
                slot.missing_typeof = 0;
            }
        }
        Ok(0)
    })
}

/// Reads a named property using the inline cache at `(proto_id, ic_idx)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_get_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    ic_idx: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_get_prop");
    let obj = JsValue::from_bits(obj_bits);
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &*vm_ptr };
            if !vm.jit_stats_enabled
                && !vm.needs_gc_safepoint()
                && let Some(h) = obj.as_handle()
            {
                let proto_id = unsafe { (*ctx).proto_id };
                match h.kind() {
                    HeapKind::Object => {
                        if let Some(Some(crate::atom::PropertyKey::String(atom))) = vm
                            .protos
                            .get(proto_id as usize)
                            .and_then(|p| p.const_keys.get(name_idx as usize))
                            && atom.0 != u32::MAX
                            && !vm.heap.is_host_collection(h)
                            && let Some(o) = vm.heap.obj(h)
                            && !o.is_dict()
                        {
                            let shape = o.shape();
                            let atom_plus_one = atom.0 + 1;
                            let base = crate::vm::mega_prop_set_base(shape.0, atom_plus_one);
                            if let Some(set) = vm.mega_prop_cache.get(base..base + 2)
                                && let Some(entry) = set.iter().find(|e| {
                                    e.shape_id == shape.0 && e.atom_plus_one == atom_plus_one
                                })
                            {
                                let flags =
                                    entry.slot_and_flags >> crate::vm::MegaPropEntry::FLAGS_SHIFT;
                                if (flags & crate::vm::MegaPropEntry::FLAG_OWN_DATA) != 0 {
                                    let slot_idx =
                                        entry.slot_and_flags & crate::vm::MegaPropEntry::SLOT_MASK;
                                    if let Some(val) = vm.heap.get_object_slot(h, slot_idx) {
                                        return val.to_bits();
                                    }
                                }
                            }
                        }
                    }
                    HeapKind::Array => {
                        if vm
                            .protos
                            .get(proto_id as usize)
                            .and_then(|p| p.constants.get(name_idx as usize))
                            .is_some_and(|c| {
                                matches!(c, crate::bytecode::Constant::String(s) if s.as_ref() == "length")
                            })
                        {
                            // A sparse array keeps its length in its property bag.
                            let len = vm.array_logical_len(h);
                            return if let Ok(i) = i32::try_from(len) {
                                JsValue::from_int(i).to_bits()
                            } else {
                                JsValue::from_f64(len as f64).to_bits()
                            };
                        }
                    }
                    HeapKind::String => {
                        if vm
                            .protos
                            .get(proto_id as usize)
                            .and_then(|p| p.constants.get(name_idx as usize))
                            .is_some_and(|c| {
                                matches!(c, crate::bytecode::Constant::String(s) if s.as_ref() == "length")
                            })
                            && let Some(len) = vm.heap.str_utf16_len(h)
                        {
                            return if let Ok(i) = i32::try_from(len) {
                                JsValue::from_int(i).to_bits()
                            } else {
                                JsValue::from_f64(len as f64).to_bits()
                            };
                        }
                    }
                    HeapKind::NativeFn => {
                        if let Some(proto) = vm.protos.get(proto_id as usize)
                            && !proto.constants.get(name_idx as usize).is_some_and(|c| {
                                matches!(c, crate::bytecode::Constant::String(s) if s.as_ref() == "prototype")
                            })
                            && let Some(Some(key)) = proto.const_keys.get(name_idx as usize)
                            && let Some(id) = vm.heap.native_fn(h)
                            && let Some(bag) = vm.native_props.get(&id.0).copied()
                            && let Some(o) = vm.heap.obj(bag)
                            && !o.is_dict()
                            && let Some((slot, attrs)) = vm.shapes.find(o.shape(), *key)
                                    && !attrs.is_accessor()
                            && let Some(val) = vm.heap.get_object_slot(bag, slot)
                        {
                            return val.to_bits();
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            vm.with_temp_roots(&[obj], |vm| {
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                if !vm.jit_stats_enabled
                    && let Some(h) = obj.as_handle()
                    && h.kind() == HeapKind::Proxy
                {
                    let key = vm.const_key(proto_id, name_idx as u16);
                    if let crate::atom::PropertyKey::String(atom) = key
                        && atom.0 != u32::MAX
                    {
                        let key_val = vm.get_or_alloc_atom_str(key)?;
                        let val = if let Some(kh) = key_val.as_handle() {
                            crate::builtins::proxy_get_with_handle(vm, h, kh, obj)?
                        } else {
                            crate::builtins::proxy_get(vm, h, key_val, obj)?
                        };
                        if ic_idx != u32::MAX
                            && let Some(kh) = key_val.as_handle()
                            && vm
                                .protos
                                .get(proto_id as usize)
                                .is_some_and(|p| p.lookup_proxy_get_ic(ic_idx as u16).is_none())
                        {
                            let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
                            let name = name_arc.as_deref().unwrap_or("");
                            vm.maybe_record_proxy_get_ic(
                                h,
                                kh,
                                Some(key),
                                name,
                                proto_id,
                                ic_idx as u16,
                            );
                        }
                        return Ok(val.to_bits());
                    }
                }
                let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
                let name = name_arc.as_deref().unwrap_or("");
                let key = vm.const_key(proto_id, name_idx as u16);
                let prev_kind = vm.jit_prop_exit_kind;
                vm.jit_prop_exit_kind = 1;
                let res = vm.get_prop_ic_keyed(obj, name, Some(key), proto_id, ic_idx as u16);
                vm.jit_prop_exit_kind = prev_kind;
                if vm.jit_stats_enabled {
                    vm.record_jit_prop_miss(
                        proto_id,
                        ic_idx as u16,
                        crate::vm::PropAccessKind::Get,
                    );
                }
                let val = res?;
                if let Some(h) = obj.as_handle() {
                    let is_host_coll =
                        h.kind() == HeapKind::Object && vm.heap.is_host_collection(h);
                    if h.kind() == HeapKind::Object
                        && let crate::atom::PropertyKey::String(atom) = key
                        && vm.realm_of_global_this(h).is_none()
                        && !is_host_coll
                        && let Some(o) = vm.heap.obj(h)
                        && !o.is_dict()
                    {
                        let shape = o.shape();
                        if let Some(slot_idx) = vm.shapes.lookup_key(shape, key) {
                            let allow_writable = !o.frozen() && !o.is_prototype();
                            vm.record_mega_prop_own(shape, atom, slot_idx, allow_writable);
                        } else if vm
                            .protos
                            .get(proto_id as usize)
                            .and_then(|p| p.ic_slot(ic_idx as usize))
                            .is_some_and(|s| s.state() == crate::ic::IcState::Megamorphic)
                        {
                            let mut cur = o.proto();
                            for _ in 0..16 {
                                let Some(ph) = cur else {
                                    break;
                                };
                                if ph.kind() != HeapKind::Object || vm.heap.is_host_collection(ph) {
                                    break;
                                }
                                let Some(po) = vm.heap.obj(ph) else {
                                    break;
                                };
                                if po.is_dict() {
                                    break;
                                }
                                let pshape = po.shape();
                                if let Some(pslot) = vm.shapes.lookup_key(pshape, key) {
                                    if !vm.shapes.slot_attrs(pshape, pslot).is_accessor() {
                                        vm.record_mega_prop_proto(
                                            shape,
                                            atom,
                                            ph.index(),
                                            pslot,
                                            vm.cur_realm.for_in_proto_ver,
                                        );
                                    }
                                    break;
                                }
                                cur = po.proto();
                            }
                        }
                    } else if is_host_coll
                        && matches!(key, crate::atom::PropertyKey::String(_))
                        && !name.is_empty()
                        && name != "length"
                        && name != "prototype"
                        && crate::atom::parse_array_index(name).is_none()
                        && (proto_id as usize) < vm.protos.len()
                    {
                        let is_override = vm.heap.is_host_collection_override(h);
                        let has_named = vm
                            .heap
                            .host_collection_ref(h)
                            .is_some_and(|c| c.supports_named() && c.has_named_properties());
                        let obj_info = vm.heap.obj(h).and_then(|o| {
                            if o.is_dict() {
                                None
                            } else {
                                Some((o.shape(), o.proto()))
                            }
                        });
                        if is_override && !has_named {
                            if let Some(p) = vm.protos.get_mut(proto_id as usize) {
                                p.remove_hc_named_ic(ic_idx as u16);
                            }
                        } else if let Some((shape, proto)) = obj_info
                            && (is_override || vm.shapes.lookup_key(shape, key).is_none())
                        {
                            if is_override {
                                let proto_idx = proto.map_or(0, |p| p.index());
                                let ext_delta =
                                    vm.protos.get_mut(proto_id as usize).map_or(0, |p| {
                                        p.record_hc_named_ic(
                                            ic_idx as u16,
                                            crate::ic::HcNamedIc {
                                                shape: shape.0,
                                                proto_idx,
                                                override_builtins: true,
                                                proto_cell: None,
                                            },
                                        )
                                    });
                                if ext_delta > 0 {
                                    vm.add_proto_external_bytes(
                                        proto_id as usize,
                                        ext_delta as usize,
                                    );
                                }
                                if proto_idx != 0 {
                                    vm.mark_proto_ic_young(proto_id);
                                }
                            } else {
                                let shadowed = match proto {
                                    Some(p) => {
                                        vm.find_proto_chain_property(p, name, Some(key), 64)?.0 != 0
                                    }
                                    None => false,
                                };
                                if !shadowed {
                                    let proto_cell = vm.validity_cell_guard_for(proto);
                                    let proto_idx = proto.map_or(0, |p| p.index());
                                    let ext_delta =
                                        vm.protos.get_mut(proto_id as usize).map_or(0, |p| {
                                            p.record_hc_named_ic(
                                                ic_idx as u16,
                                                crate::ic::HcNamedIc {
                                                    shape: shape.0,
                                                    proto_idx,
                                                    override_builtins: false,
                                                    proto_cell,
                                                },
                                            )
                                        });
                                    if ext_delta > 0 {
                                        vm.add_proto_external_bytes(
                                            proto_id as usize,
                                            ext_delta as usize,
                                        );
                                    }
                                    if proto_idx != 0 {
                                        vm.mark_proto_ic_young(proto_id);
                                    }
                                } else if let Some(p) = vm.protos.get_mut(proto_id as usize) {
                                    p.remove_hc_named_ic(ic_idx as u16);
                                }
                            }
                        } else if let Some(p) = vm.protos.get_mut(proto_id as usize) {
                            p.remove_hc_named_ic(ic_idx as u16);
                        }
                    }
                    if matches!(h.kind(), HeapKind::Object | HeapKind::Array) {
                        vm.heap.refresh_fast_meta_if_slow(h);
                    }
                }
                Ok(val.to_bits())
            })
        },
    )
}

/// Reads a static-key `super.prop` using the inline cache at `(proto_id, ic_idx)`.
pub extern "C" fn jit_get_super_prop(
    ctx: *mut JitContext,
    home_bits: u64,
    key_idx: u32,
    recv_bits: u64,
    ic_idx: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_get_super_prop");
    let home = JsValue::from_bits(home_bits);
    let recv = JsValue::from_bits(recv_bits);
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            vm.with_temp_roots(&[home, recv], |vm| {
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                let val =
                    vm.get_super_prop_ic(home, key_idx as u16, recv, proto_id, ic_idx as u16)?;
                if let Some(h) = home.as_handle()
                    && h.kind() == HeapKind::Object
                {
                    vm.heap.refresh_fast_meta_if_slow(h);
                }
                Ok(val.to_bits())
            })
        },
    )
}

/// Checks ES262 §10.5.8 `Proxy` `get` trap target invariants after a direct compiled trap call.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_proxy_get_invariant_check(
    ctx: *mut JitContext,
    target_bits: u64,
    key_bits: u64,
    result_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_proxy_get_invariant_check");
    let target = JsValue::from_bits(target_bits);
    let key = JsValue::from_bits(key_bits);
    let result = JsValue::from_bits(result_bits);
    with_ctx_vm_rooted(ctx, JsValue::empty().to_bits(), |vm, _fi, _pid| {
        vm.with_temp_roots(&[target, key, result], |vm| {
            crate::builtins::check_get_invariants(vm, target, key, result)?;
            Ok(result.to_bits())
        })
    })
}

/// Writes a named property using the inline cache at `(proto_id, ic_idx)`.
pub extern "C" fn jit_set_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    val_bits: u64,
    ic_idx: u32,
) -> i32 {
    record_rt_call_ctx(ctx, "jit_set_prop");
    let obj = JsValue::from_bits(obj_bits);
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, proto_id| {
        vm.with_temp_roots(&[obj, val], |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
            let name = name_arc.as_deref().unwrap_or("");
            let key = vm.const_key(proto_id, name_idx as u16);
            let prev_kind = vm.jit_prop_exit_kind;
            vm.jit_prop_exit_kind = 2;
            let res = vm.set_prop_ic_keyed(obj, name, Some(key), val, proto_id, ic_idx as u16);
            vm.jit_prop_exit_kind = prev_kind;
            if vm.jit_stats_enabled {
                vm.record_jit_prop_miss(proto_id, ic_idx as u16, crate::vm::PropAccessKind::Set);
            }
            res?;
            vm.record_global_this_set_ic(proto_id, name_idx as u16, obj_bits, name);
            if let Some(h) = obj.as_handle()
                && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
            {
                vm.heap.refresh_fast_meta(h);
            }
            Ok(0)
        })
    })
}

/// Defines an own writable/enumerable/configurable data property using the inline cache
/// at `(proto_id, ic_idx)` (`CreateDataPropertyOrThrow` semantics).
pub extern "C" fn jit_define_own_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    name_idx: u32,
    val_bits: u64,
    ic_idx: u32,
) -> i32 {
    record_rt_call_ctx(ctx, "jit_define_own_prop");
    let obj = JsValue::from_bits(obj_bits);
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, proto_id| {
        vm.with_temp_roots(&[obj, val], |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            let name_arc = vm.read_const_str_arc(proto_id, name_idx as u16);
            let name = name_arc.as_deref().unwrap_or("");
            let key = vm.const_key(proto_id, name_idx as u16);
            vm.define_own_prop_ic_keyed(obj, name, Some(key), val, proto_id, ic_idx as u16)?;
            if vm.jit_stats_enabled {
                vm.record_jit_prop_miss(proto_id, ic_idx as u16, crate::vm::PropAccessKind::Define);
            }
            if let Some(h) = obj.as_handle()
                && matches!(h.kind(), HeapKind::Object | HeapKind::Array)
            {
                vm.heap.refresh_fast_meta(h);
            }
            Ok(0)
        })
    })
}

#[inline]
fn record_str_index_fb(vm: &mut Vm, proto_id: u32, pc: usize) {
    let added = if let Some(proto) = vm.protos.get_mut(proto_id as usize)
        && matches!(
            proto.code.get(pc),
            Some(crate::bytecode::OpCode::GetIndex { .. })
        ) {
        proto
            .record_index_feedback(pc, crate::bytecode::IDX_FB_OTHER)
            .1
    } else {
        0
    };
    if added > 0 {
        vm.add_proto_external_bytes(proto_id as usize, added);
    }
}

/// Non-GC, non-flushing leaf lookup for own data properties on a dictionary-mode `Object`
/// with a `String` key. Returns `JsValue::empty().to_bits()` (`TAG_EMPTY`) on any miss.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_get_index_dict_leaf(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    let Some(h) = JsValue::from_bits(obj_bits).as_handle() else {
        return empty;
    };
    let Some(kh) = JsValue::from_bits(key_bits).as_handle() else {
        return empty;
    };
    if h.kind() != HeapKind::Object || kh.kind() != HeapKind::String {
        return empty;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    let vm = unsafe { &mut *vm_ptr };
    if vm.jit_stats_enabled
        || obj_bits == vm.cur_realm.global_this.to_bits()
        || (vm.realms.len() > 1 && vm.realm_of_global_this(h).is_some())
        || vm.heap.is_host_collection(h)
    {
        return empty;
    }
    let atom = vm.heap.string_cached_atom(kh).or_else(|| {
        let s = vm.heap.string_as_flat_str(kh)?;
        if crate::atom::parse_array_index(s).is_some() {
            return None;
        }
        let a = vm.shapes.atoms.lookup(s)?;
        vm.heap.set_string_cached_atom(kh, a);
        Some(a)
    });
    let Some(atom) = atom else {
        return empty;
    };
    if atom.0 == u32::MAX {
        return empty;
    }
    let Some(o) = vm.heap.obj(h) else {
        return empty;
    };
    if o.has_host_data() {
        return empty;
    }
    let Some(dict) = o.dict() else {
        return empty;
    };
    let prop_key = crate::atom::PropertyKey::String(atom);
    if let Some((val, desc)) = dict.get(prop_key)
        && desc.is_none_or(|d| matches!(d.kind, crate::property::PropertyKind::Data))
    {
        return val.to_bits();
    }
    empty
}

/// Reads a computed property (`obj[key]`) including arrays and TypedArrays.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_get_index(ctx: *mut JitContext, obj_bits: u64, key_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_get_index");
    let obj = JsValue::from_bits(obj_bits);
    let key = JsValue::from_bits(key_bits);
    if !ctx.is_null()
        && let Some(h) = obj.as_handle()
    {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            if h.kind() == HeapKind::String
                && let Some(idx) = key.as_int()
                && idx >= 0
            {
                let proto_id = unsafe { (*ctx).proto_id };
                let pc = unsafe { (*ctx).resume_pc } as usize;
                record_str_index_fb(vm, proto_id, pc);
                if vm.heap.string_is_rope(h) && !vm.needs_gc_safepoint() && !vm.heap.over_limit() {
                    let _ = vm.heap.flatten_rope_in_place(h);
                }
                if let Some(cu) = vm.heap.string_code_unit_at(h, idx as usize)
                    && cu < 128
                    && let Some(Some(ch_h)) = vm.ascii_chars.get(cu as usize).copied()
                {
                    if vm.jit_stats_enabled {
                        vm.record_jit_keyed_access(
                            proto_id,
                            crate::vm::KeyedAccessOp::GetIndex,
                            key,
                        );
                    }
                    return JsValue::from_handle(ch_h).to_bits();
                }
            } else if h.kind() == HeapKind::Object
                && let Some(kh) = key.as_handle()
                && kh.kind() == HeapKind::String
                && !vm.jit_stats_enabled
                && !vm.needs_gc_safepoint()
                && obj_bits != vm.cur_realm.global_this.to_bits()
                && (vm.realms.len() <= 1 || vm.realm_of_global_this(h).is_none())
                && !vm.heap.is_host_collection(h)
            {
                let atom = vm.heap.string_cached_atom(kh).or_else(|| {
                    let s = vm.heap.string_as_flat_str(kh)?;
                    if crate::atom::parse_array_index(s).is_some() {
                        return None;
                    }
                    let a = vm.shapes.atoms.lookup(s)?;
                    vm.heap.set_string_cached_atom(kh, a);
                    Some(a)
                });
                if let Some(atom) = atom
                    && atom.0 != u32::MAX
                    && let Some(o) = vm.heap.obj(h)
                {
                    let prop_key = crate::atom::PropertyKey::String(atom);
                    if !o.is_dict() {
                        let shape = o.shape();
                        let allow_writable = !o.frozen() && !o.is_prototype();
                        let atom_plus_one = atom.0 + 1;
                        let base = crate::vm::mega_prop_set_base(shape.0, atom_plus_one);
                        if let Some(set) = vm.mega_prop_cache.get(base..base + 2)
                            && let Some(entry) = set
                                .iter()
                                .find(|e| e.shape_id == shape.0 && e.atom_plus_one == atom_plus_one)
                        {
                            let flags =
                                entry.slot_and_flags >> crate::vm::MegaPropEntry::FLAGS_SHIFT;
                            if (flags & crate::vm::MegaPropEntry::FLAG_OWN_DATA) != 0 {
                                let slot_idx =
                                    entry.slot_and_flags & crate::vm::MegaPropEntry::SLOT_MASK;
                                if let Some(val) = vm.heap.get_object_slot(h, slot_idx) {
                                    return val.to_bits();
                                }
                            }
                        }
                        if let Some(slot_idx) = vm.shapes.lookup_key(shape, prop_key)
                            && !vm.shapes.slot_attrs(shape, slot_idx).is_accessor()
                            && let Some(val) = vm.heap.get_object_slot(h, slot_idx)
                        {
                            vm.record_mega_prop_own(shape, atom, slot_idx, allow_writable);
                            return val.to_bits();
                        }
                    } else if !o.has_host_data()
                        && let Some(dict) = o.dict()
                        && let Some((val, desc)) = dict.get(prop_key)
                        && desc
                            .is_none_or(|d| matches!(d.kind, crate::property::PropertyKind::Data))
                    {
                        return val.to_bits();
                    }
                }
            }
        }
    }
    let resume_pc = if ctx.is_null() {
        0
    } else {
        (unsafe { (*ctx).resume_pc }) as usize
    };
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, proto_id| {
            if vm.jit_stats_enabled {
                vm.record_jit_keyed_access(proto_id, crate::vm::KeyedAccessOp::GetIndex, key);
            }
            vm.with_temp_roots(&[obj, key], |vm| {
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                if let Some(h) = obj.as_handle()
                    && h.kind() == HeapKind::String
                    && let Some(idx) = key.as_int()
                    && idx >= 0
                {
                    record_str_index_fb(vm, proto_id, resume_pc);
                    if let Some(byte) = vm.heap.flatten_string_info(h).and_then(|(s, is_ascii)| {
                        if is_ascii {
                            s.as_bytes().get(idx as usize).copied()
                        } else {
                            None
                        }
                    }) && byte < 128
                    {
                        return Ok(vm.get_or_alloc_ascii_char(byte)?.to_bits());
                    }
                }
                let val = vm.get_index(obj, key)?;
                if let Some(h) = obj.as_handle() {
                    if h.kind() == HeapKind::Object
                        && !vm.heap.is_host_collection(h)
                        && let Some(kh) = key.as_handle()
                        && kh.kind() == HeapKind::String
                        && vm.realm_of_global_this(h).is_none()
                        && let Some(obj_info) = vm.heap.obj(h).and_then(|o| {
                            (!o.is_dict())
                                .then(|| (o.shape(), o.proto(), !o.frozen() && !o.is_prototype()))
                        })
                    {
                        let (shape, proto, allow_writable) = obj_info;
                        let atom = vm.heap.string_cached_atom(kh).or_else(|| {
                            let a = {
                                let s = vm.heap.as_str_key(key)?;
                                vm.shapes.atoms.lookup(&s)?
                            };
                            vm.heap.set_string_cached_atom(kh, a);
                            Some(a)
                        });
                        if let Some(atom) = atom {
                            let prop_key = crate::atom::PropertyKey::String(atom);
                            if let Some(slot_idx) = vm.shapes.lookup_key(shape, prop_key) {
                                vm.record_mega_prop_own(shape, atom, slot_idx, allow_writable);
                            } else {
                                let mut chain_clean = true;
                                let mut cur = proto;
                                for _ in 0..64 {
                                    let Some(ph) = cur else {
                                        break;
                                    };
                                    if ph.kind() != HeapKind::Object
                                        || vm.heap.is_host_collection(ph)
                                    {
                                        chain_clean = false;
                                        break;
                                    }
                                    let Some(po) = vm.heap.obj(ph) else {
                                        chain_clean = false;
                                        break;
                                    };
                                    cur = po.proto();
                                }
                                if chain_clean && cur.is_none() {
                                    let absent_on_proto = match proto {
                                        Some(p) => {
                                            let name = vm.shapes.atoms.str(atom).to_owned();
                                            vm.find_proto_chain_property(
                                                p,
                                                &name,
                                                Some(prop_key),
                                                64,
                                            )?
                                            .0 == 0
                                        }
                                        None => true,
                                    };
                                    if absent_on_proto {
                                        let proto_cell = proto.map_or(0, |p| p.index());
                                        vm.record_mega_prop_chain_absent(shape, atom, proto_cell);
                                    }
                                }
                            }
                        }
                    }
                    if matches!(h.kind(), HeapKind::Object | HeapKind::Array) {
                        vm.heap.refresh_fast_meta_if_slow(h);
                    }
                }
                Ok(val.to_bits())
            })
        },
    )
}

/// Reads an indexed property directly from a `HostCollection` without stringifying `idx`
/// or checking `Proxy`. Falls back to `Vm::get_index` when absent or unsupported.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_host_collection_get_index(
    ctx: *mut JitContext,
    obj_bits: u64,
    idx: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_host_collection_get_index");
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let obj = JsValue::from_bits(obj_bits);
            if let Some(h) = obj.as_handle()
                && let Some(coll) = vm.heap.host_collection_rc(h)
                && coll.supports_indexed()
                && let Some(val) = coll.get_index(vm, h, idx)?
            {
                return Ok(val.to_bits());
            }
            let key = if idx <= i32::MAX as u32 {
                JsValue::from_int(idx as i32)
            } else {
                JsValue::from_f64(f64::from(idx))
            };
            Ok(vm.get_index(obj, key)?.to_bits())
        },
    )
}

/// Reads `.length` directly from a `HostCollection` when the object has no own expando
/// `"length"` property. Falls back to `Vm::get_property(obj, "length")`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_host_collection_length(ctx: *mut JitContext, obj_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_host_collection_length");
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let obj = JsValue::from_bits(obj_bits);
            if let Some(h) = obj.as_handle()
                && let Some(coll) = vm.heap.host_collection_rc(h)
                && coll.supports_indexed()
                && vm.heap.get_own_property(h, "length", &vm.shapes).is_none()
            {
                let len = coll.length(vm, h)?;
                let val = if len <= i32::MAX as u32 {
                    JsValue::from_int(len as i32)
                } else {
                    JsValue::from_f64(f64::from(len))
                };
                return Ok(val.to_bits());
            }
            Ok(vm.get_property(obj, "length")?.to_bits())
        },
    )
}

/// Formats an `i32` into a stack buffer and allocates an inline ASCII JS string
/// without allocating a Rust `String`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_i32_to_str(ctx: *mut JitContext, n: i32) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_i32_to_str");
    // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return JsValue::undefined().to_bits();
    }
    // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
    let vm = unsafe { &mut *vm_ptr };
    if (0..crate::vm::SMALL_INT_STR_CACHE_LEN as i32).contains(&n) {
        return vm.small_int_strs[n as usize];
    }
    let mut buf = [0u8; 12];
    let mut i = buf.len();
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    if v == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while v > 0 {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        if neg {
            i -= 1;
            buf[i] = b'-';
        }
    }
    match vm.heap.alloc_inline_ascii(&buf[i..]) {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(err) => {
            // SAFETY: `ctx` remains valid after the allocation call.
            unsafe {
                (*ctx).pending_error = Some(err);
            }
            JsValue::undefined().to_bits()
        }
    }
}

/// Returns `1` if `callee_bits` is the active realm's built-in `String` constructor.
/// Leaf helper: never allocates, GCs, or throws.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_is_string_ctor(ctx: *mut JitContext, callee_bits: u64) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
    let vm = unsafe { &*vm_ptr };
    let Some(h) = JsValue::from_bits(callee_bits).as_handle() else {
        return 0;
    };
    if h.kind() != HeapKind::NativeFn {
        return 0;
    }
    let Some(id) = vm.heap.native_fn(h) else {
        return 0;
    };
    i32::from(matches!(
        vm.natives.get(id.0 as usize),
        Some(NativeCallable::BuiltinCtor { prototype, .. })
            if Some(*prototype) == vm.cur_realm.string_proto
    ))
}

/// Returns `1` if `obj_bits` has an attached [`HostCollection`] whose
/// `supports_named()` and `has_named_properties()` are both `true`; otherwise `0`.
/// Leaf helper: never allocates, GCs, throws, or mutates VM state.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_hc_has_named(ctx: *mut JitContext, obj_bits: u64) -> u32 {
    // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous leaf call;
    // JIT callers already verified `HeapKind::Object` and `OBJ_FLAG_HOST_COLLECTION_OVERRIDE`.
    let vm = unsafe { &*(*ctx).vm };
    match vm.heap.host_collection_by_cell(obj_bits as u32) {
        Some(coll) => u32::from(coll.has_named_properties()),
        None => 0,
    }
}

/// Reads a named property directly from a `HostCollection` without checking `Proxy`,
/// recording a prototype IC, or walking the prototype chain.
///
/// Callers must guard that `obj_bits` is a `HeapKind::Object` with
/// `OBJ_FLAG_HOST_COLLECTION` set, no own expando for the key, and (when `!override_builtins`)
/// no shadowing prototype property.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_host_collection_get_named(
    ctx: *mut JitContext,
    obj_bits: u64,
    proto_id: u32,
    name_idx: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_host_collection_get_named");
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _cur_proto_id| {
            let obj = JsValue::from_bits(obj_bits);
            let Some(h) = obj.as_handle() else {
                return Ok(JsValue::undefined().to_bits());
            };
            let Some(coll) = vm.heap.host_collection_rc(h) else {
                return Ok(JsValue::undefined().to_bits());
            };
            let mut stack_buf = [0u8; 64];
            let name_arc: Option<std::sync::Arc<str>>;
            let key_str: &str = match vm
                .protos
                .get(proto_id as usize)
                .and_then(|p| p.constants.get(name_idx as usize))
            {
                Some(crate::bytecode::Constant::String(s)) => {
                    let len = s.len();
                    if len <= stack_buf.len() {
                        stack_buf[..len].copy_from_slice(s.as_bytes());
                        std::str::from_utf8(&stack_buf[..len]).unwrap_or("")
                    } else {
                        name_arc = Some(std::sync::Arc::clone(s));
                        name_arc.as_deref().unwrap_or("")
                    }
                }
                _ => "",
            };
            if let Some(val) = coll.get_named(vm, h, key_str)? {
                return Ok(val.to_bits());
            }
            if coll.override_builtins() {
                let key = vm
                    .protos
                    .get(proto_id as usize)
                    .and_then(|p| p.const_keys.get(name_idx as usize).copied().flatten());
                if let Some(k) = key
                    && let Some(o) = vm.heap.obj(h)
                    && !o.is_dict()
                    && let Some(slot) = vm.shapes.lookup_key(o.shape(), k)
                    && (!o.shape().has_accessor()
                        || !vm.shapes.slot_attrs(o.shape(), slot).is_accessor())
                    && let Some(val) = vm.heap.get_object_slot(h, slot)
                {
                    return Ok(val.to_bits());
                }
                return vm
                    .with_temp_roots(&[obj], |vm| {
                        vm.host_collection_get_prop_after_override_miss(obj, h, key_str, key)
                    })
                    .map(|v| v.to_bits());
            }
            Ok(JsValue::undefined().to_bits())
        },
    )
}

/// Writes a computed property (`obj[key] = val`) including arrays and TypedArrays.
pub extern "C" fn jit_set_index(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> i32 {
    record_rt_call_ctx(ctx, "jit_set_index");
    let obj = JsValue::from_bits(obj_bits);
    let key = JsValue::from_bits(key_bits);
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, proto_id| {
        if vm.jit_stats_enabled {
            vm.record_jit_keyed_access(proto_id, crate::vm::KeyedAccessOp::SetIndex, key);
        }
        vm.with_temp_roots(&[obj, key, val], |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            vm.set_index(obj, key, val)?;
            if let Some(h) = obj.as_handle()
                && matches!(
                    h.kind(),
                    HeapKind::Object | HeapKind::Array | HeapKind::TypedArray
                )
            {
                vm.heap.refresh_fast_meta(h);
            }
            Ok(0)
        })
    })
}

/// Defines an own writable/enumerable/configurable data property for a computed key
/// (`CreateDataPropertyOrThrow` semantics).
pub extern "C" fn jit_define_own_index(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> i32 {
    record_rt_call_ctx(ctx, "jit_define_own_index");
    let obj = JsValue::from_bits(obj_bits);
    let key = JsValue::from_bits(key_bits);
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_rooted(ctx, 1, |vm, _frame_idx, proto_id| {
        if vm.jit_stats_enabled {
            vm.record_jit_keyed_access(proto_id, crate::vm::KeyedAccessOp::DefineIndex, key);
        }
        vm.with_temp_roots(&[obj, key, val], |vm| {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            vm.define_own_index(obj, key, val)?;
            if let Some(h) = obj.as_handle()
                && matches!(
                    h.kind(),
                    HeapKind::Object | HeapKind::Array | HeapKind::TypedArray
                )
            {
                vm.heap.refresh_fast_meta(h);
            }
            Ok(0)
        })
    })
}

/// Invokes a registered `FastHostSpec` directly with no frame push or root-stack overhead.
///
/// Writes the callback status into `(*ctx).fast_status` (`0` = hit, non-zero = fallback to slow).
pub(crate) extern "C" fn jit_call_fast_host(
    ctx: *mut JitContext,
    fast_id: u32,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_call_fast_host");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            (*ctx).fast_status = 1;
            return JsValue::undefined().to_bits();
        }
        let vm = &mut *vm_ptr;
        let Some(spec) = vm.fast_hosts.get(fast_id as usize) else {
            (*ctx).fast_status = 1;
            return JsValue::undefined().to_bits();
        };
        if spec.expected_argc != u8::MAX && argc != u32::from(spec.expected_argc) {
            (*ctx).fast_status = 1;
            return JsValue::undefined().to_bits();
        }
        let func = spec.func;
        let user_data = spec.user_data;
        let (slots_ptr, slots_len) = vm.heap.embedder_slots_raw();
        let mut status: i32 = 0;
        let bits = func(
            user_data,
            this_bits,
            args_ptr,
            argc,
            slots_ptr,
            slots_len,
            &mut status,
        );
        (*ctx).fast_status = status;
        bits
    }
}

/// Invokes a registered `FastGetterSpec` directly with no frame push or root-stack overhead.
///
/// Writes the callback status into `(*ctx).fast_status` (`0` = hit, non-zero = fallback to slow).
pub(crate) extern "C" fn jit_call_fast_getter(
    ctx: *mut JitContext,
    fg_id: u32,
    this_bits: u64,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_call_fast_getter");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            (*ctx).fast_status = 1;
            return JsValue::undefined().to_bits();
        }
        let vm = &mut *vm_ptr;
        let Some(spec) = vm.fast_getters.get(fg_id as usize) else {
            (*ctx).fast_status = 1;
            return JsValue::undefined().to_bits();
        };
        let func = spec.func;
        let user_data = spec.user_data;
        let (slots_ptr, slots_len) = vm.heap.embedder_slots_raw();
        let mut status: i32 = 0;
        let bits = func(user_data, this_bits, slots_ptr, slots_len, &mut status);
        (*ctx).fast_status = status;
        bits
    }
}

/// Invokes a monomorphic `NativeCallable::HostMethod` directly, syncing fuel and refreshing
/// `JitContext` raw pointers only when heap metadata or the register stack moved.
#[cold]
#[inline(never)]
fn record_host_method_stats(vm: &mut Vm, proto_id: u32, native_id: u32) {
    let bname =
        vm.describe_native_callable(JsValue::undefined(), crate::heap::NativeFnId(native_id));
    vm.record_jit_builtin_exit(proto_id, bname);
}

pub(crate) extern "C" fn jit_call_host_method(
    ctx: *mut JitContext,
    native_id: u32,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_call_host_method");
    let count = argc as usize;
    let args: &[JsValue] = if count > 0 && !args_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `count` initialized `u64` NaN-boxed values,
        // and `JsValue` is `#[repr(transparent)]` over `u64`.
        unsafe { slice::from_raw_parts(args_ptr.cast::<JsValue>(), count) }
    } else {
        &[]
    };
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if vm_ptr.is_null() {
            return JsValue::undefined().to_bits();
        }
        let vm = &mut *vm_ptr;
        vm.stats.jit_exit_call_native += 1;
        if vm.jit_stats_enabled {
            record_host_method_stats(vm, (*ctx).proto_id, native_id);
        }
        vm.fuel = (*ctx).fuel;
        if let Err(err) = vm.consume_fuel() {
            (*ctx).fuel = vm.fuel;
            record_error(ctx, err);
            return JsValue::undefined().to_bits();
        }
        let proto_id = (*ctx).proto_id;
        let this_val = JsValue::from_bits(this_bits);
        let saved_roots = vm.save_roots();
        vm.push_root(this_val);
        for &arg in args {
            vm.push_root(arg);
        }

        let id = native_id as usize;
        let callee_realm = vm.native_realm(crate::heap::NativeFnId(native_id));
        let res = if let Err(err) = vm.check_native_stack() {
            Err(err)
        } else {
            match vm.natives.get(id) {
                Some(crate::vm::NativeCallable::HostMethod(f)) => {
                    let f = std::rc::Rc::clone(f);
                    let prev_realm = vm.enter_native_realm(callee_realm);
                    let r = f(vm, this_val, args);
                    if let Some(prev) = prev_realm {
                        if let Err(err) = &r {
                            vm.materialize_pending_error_in_current_realm(err);
                        }
                        vm.switch_realm(prev);
                    }
                    r
                }
                Some(_) => Err(crate::EcmaError::TypeError(
                    "Invalid host method target".into(),
                )),
                None => Err(crate::EcmaError::TypeError(
                    "Unknown native function".into(),
                )),
            }
        };
        vm.restore_roots(saved_roots);

        (*ctx).fuel = vm.fuel;
        let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let (gic_ptr, gic_len) = vm.global_ic_raw(proto_id);
        let dt_ptr = vm.jit_direct_targets.as_ptr();
        let dt_len = vm.jit_direct_targets.len();
        let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let rs_cap = vm.reg_stack.len();
        (*ctx).fast_meta_ptr = fm_ptr;
        (*ctx).fast_meta_len = fm_len;
        (*ctx).inline_slots_ptr = inline_slots_ptr;
        (*ctx).slot_gen_ptr = slot_gen_ptr;
        (*ctx).global_ics_ptr = gic_ptr;
        (*ctx).global_ics_len = gic_len;
        (*ctx).direct_targets_ptr = dt_ptr;
        (*ctx).direct_targets_len = dt_len;
        (*ctx).reg_stack_base_ptr = rs_base;
        (*ctx).reg_stack_cap = rs_cap;
        let reg_base = (*ctx).reg_base;
        if reg_base <= rs_cap {
            (*ctx).regs_ptr = rs_base.add(reg_base);
        }

        match res {
            Ok(val) => val.to_bits(),
            Err(err) => {
                record_error(ctx, err);
                JsValue::undefined().to_bits()
            }
        }
    }
}

/// Most arguments `jit_call` forwards to a compiled target without the generic path.
const MAX_FORWARD_ARGS: usize = 8;

/// A compiled closure reachable from a call without any intermediate native frame.
struct CompiledClosure {
    proto_id: u32,
    context: Option<Handle>,
    this_val: JsValue,
}

/// Resolves `callee` to a closure whose native code can run the call with `this_val`.
///
/// Returns `None`, with no side effect, whenever the generic path must run instead.
fn compiled_closure(vm: &Vm, callee: JsValue, this_val: JsValue) -> Option<CompiledClosure> {
    let handle = callee.as_handle()?;
    if handle.kind() != HeapKind::Function {
        return None;
    }
    let f = vm.heap.func(handle)?;
    if f.is_async()
        || f.is_generator()
        || f.bound_new_target().is_some_and(|v| !v.is_undefined())
        || f.super_ctor().is_some()
        || f.captured_with_stack().is_some_and(|ws| !ws.is_empty())
    {
        return None;
    }
    let proto_id = f.proto_id();
    let entry = vm.jit_table.get(proto_id as usize)?.as_ref()?;
    if entry.disabled || entry.compiled.is_none() {
        return None;
    }
    let proto = vm.protos.get(proto_id as usize)?;
    if proto.arguments_reg.is_some() || proto.is_class_ctor {
        return None;
    }
    let effective_this = f.bound_this().unwrap_or(this_val);
    if !proto.is_arrow
        && !proto.is_strict
        && !effective_this.is_nullish()
        && effective_this.as_handle().is_none_or(|h| {
            matches!(
                h.kind(),
                HeapKind::String | HeapKind::Symbol | HeapKind::BigInt
            )
        })
    {
        // A sloppy callee boxes a primitive receiver on the generic path.
        return None;
    }
    Some(CompiledClosure {
        proto_id,
        context: f.context(),
        this_val: effective_this,
    })
}

/// Target of a `bind` wrapper, `Function.prototype.call` or `Function.prototype.apply`.
struct Forwarded {
    target: JsValue,
    this_val: JsValue,
    argc: usize,
    /// Fuel the generic path charges for the same call.
    fuel: u32,
}

/// Unwraps one forwarding native, copying the forwarded arguments into `buf`.
///
/// Returns `None` for anything that could run user code or does not fit `buf`.
fn forwarded_call(
    vm: &Vm,
    callee: JsValue,
    this_val: JsValue,
    args: &[JsValue],
    buf: &mut [JsValue; MAX_FORWARD_ARGS],
) -> Option<Forwarded> {
    let handle = callee.as_handle()?;
    if handle.kind() != HeapKind::NativeFn {
        return None;
    }
    let id = vm.heap.native_fn(handle)?;
    match vm.natives.get(id.0 as usize)? {
        NativeCallable::Bound {
            target,
            this_arg,
            bound_args,
        } => {
            let argc = bound_args.len() + args.len();
            let out = buf.get_mut(..argc)?;
            let (head, tail) = out.split_at_mut(bound_args.len());
            head.copy_from_slice(bound_args);
            tail.copy_from_slice(args);
            Some(Forwarded {
                target: *target,
                this_val: *this_arg,
                argc,
                fuel: 1,
            })
        }
        NativeCallable::Builtin(f, _) => {
            let f = *f;
            let this_arg = args.first().copied().unwrap_or_else(JsValue::undefined);
            let argc = if std::ptr::fn_addr_eq(f, crate::builtins::fn_call as BuiltinFn) {
                let rest = args.get(1..).unwrap_or(&[]);
                buf.get_mut(..rest.len())?.copy_from_slice(rest);
                rest.len()
            } else if std::ptr::fn_addr_eq(f, crate::builtins::fn_apply as BuiltinFn) {
                match args.get(1).copied() {
                    None => 0,
                    Some(v) if v.is_nullish() => 0,
                    Some(v) => {
                        let arr = v.as_handle().filter(|h| h.kind() == HeapKind::Array)?;
                        if !vm.array_props.is_empty() && vm.array_props.contains_key(&arr) {
                            return None;
                        }
                        let elems = vm.heap.array(arr)?.as_slice();
                        // A hole reads through the prototype chain.
                        if elems.iter().any(|e| e.is_empty()) {
                            return None;
                        }
                        buf.get_mut(..elems.len())?.copy_from_slice(elems);
                        elems.len()
                    }
                }
            } else {
                return None;
            };
            Some(Forwarded {
                target: this_val,
                this_val: this_arg,
                argc,
                fuel: 2,
            })
        }
        _ => None,
    }
}

/// Runs a call natively when it reaches a compiled closure in at most one hop.
///
/// The caller has rooted `callee`, `this_val` and `args`.
#[inline(never)]
fn call_compiled_forwarded(
    vm: &mut Vm,
    callee: JsValue,
    this_val: JsValue,
    args: &[JsValue],
) -> Option<EcmaResult<JsValue>> {
    let mut buf = [JsValue::undefined(); MAX_FORWARD_ARGS];
    let fwd = forwarded_call(vm, callee, this_val, args, &mut buf)?;
    let closure = compiled_closure(vm, fwd.target, fwd.this_val)?;
    vm.push_root(fwd.target);
    vm.push_root(closure.this_val);
    let call_args = buf.get(..fwd.argc)?;
    for &v in call_args {
        vm.push_root(v);
    }
    exec_compiled_closure(vm, closure, fwd.target, call_args, fwd.fuel)
}

fn exec_compiled_closure(
    vm: &mut Vm,
    closure: CompiledClosure,
    target: JsValue,
    call_args: &[JsValue],
    fuel: u32,
) -> Option<EcmaResult<JsValue>> {
    for _ in 0..fuel {
        if let Err(err) = vm.consume_fuel() {
            return Some(Err(err));
        }
    }
    if let Err(err) = vm.check_stop_signal() {
        return Some(Err(err));
    }
    if let Err(err) = vm.check_native_stack() {
        return Some(Err(err));
    }
    let callee_realm = target
        .as_handle()
        .map_or(vm.current_realm, |h| vm.heap.fn_realm(h));
    let prev_realm = if callee_realm != vm.current_realm {
        Some(vm.switch_realm(callee_realm))
    } else {
        None
    };
    let effective_this = if closure.this_val.is_nullish()
        && !vm
            .protos
            .get(closure.proto_id as usize)
            .is_some_and(|p| p.is_arrow || p.is_strict)
        && !vm.cur_realm.global_this.is_undefined()
    {
        vm.cur_realm.global_this
    } else {
        closure.this_val
    };
    let res = vm.try_exec_native_jit(
        target,
        closure.proto_id,
        call_args,
        effective_this,
        JsValue::undefined(),
        false,
        closure.context,
    );
    if let Some(prev) = prev_realm {
        if let Some(Err(err)) = &res {
            vm.materialize_pending_error_in_current_realm(err);
        }
        vm.switch_realm(prev);
    }
    if res.is_none() {
        // Nothing ran: the generic path charges this call again.
        vm.fuel = vm.fuel.saturating_add(u64::from(fuel));
    }
    res
}

fn call_compiled(
    vm: &mut Vm,
    callee: JsValue,
    this_val: JsValue,
    args: &[JsValue],
) -> Option<EcmaResult<JsValue>> {
    if vm.frames.len() >= vm.max_call_depth {
        return None;
    }
    match compiled_closure(vm, callee, this_val) {
        Some(closure) => exec_compiled_closure(vm, closure, callee, args, 1),
        None => call_compiled_forwarded(vm, callee, this_val, args),
    }
}

/// On the cold non-callable error path only, locates the bytecode `pc` for
/// `call_ic_idx` and updates the active frame's `ip` so `format_not_a_function`
/// produces the exact same callee expression as the interpreter.
#[cold]
#[inline(never)]
fn sync_jit_call_ip(vm: &mut Vm, frame_idx: usize, proto_id: u32, call_ic_idx: u32) {
    if call_ic_idx >= u32::from(u16::MAX) {
        return;
    }
    let target_ic = call_ic_idx as u16;
    let found_pc = vm.protos.get(proto_id as usize).and_then(|proto| {
        proto.code.iter().position(|op| {
            matches!(
                *op,
                crate::bytecode::OpCode::Call { call_ic_idx, .. }
                    | crate::bytecode::OpCode::CallMethod { call_ic_idx, .. }
                    | crate::bytecode::OpCode::DirectCall { call_ic_idx, .. }
                    | crate::bytecode::OpCode::CallApplyArgs { call_ic_idx, .. }
                    | crate::bytecode::OpCode::CallSpreadArgs { call_ic_idx, .. }
                    if call_ic_idx == target_ic
            )
        })
    });
    if let Some(pc) = found_pc {
        let active = active_frame(vm, frame_idx);
        if let Some(frame) = vm.frames.get_mut(active) {
            frame.ip = pc + 1;
        }
    }
}

#[inline(never)]
fn jit_call_record_ic(
    ctx: *mut JitContext,
    vm: &mut Vm,
    proto_id: u32,
    call_ic_idx: u32,
    callee_bits: u64,
    callee: JsValue,
) -> Option<crate::ic::CallTarget> {
    if call_ic_idx >= u32::from(u16::MAX) {
        return None;
    }
    let prev = vm
        .protos
        .get(proto_id as usize)
        .and_then(|p| p.call_ics.get(call_ic_idx as usize))
        .map(|ic| ic.target);
    vm.record_call_ic(proto_id, call_ic_idx as u16, callee);
    if let Some(info) = vm
        .protos
        .get(proto_id as usize)
        .and_then(|p| p.bound_call_ic(call_ic_idx as u16))
        && info.callee_bits == callee_bits
    {
        // SAFETY: `ctx` is valid and exclusively accessed for this trampoline call.
        unsafe {
            (*ctx).last_bound_call = info;
        }
    }
    prev
}

#[inline(never)]
fn jit_call_classify_native(
    vm: &mut Vm,
    proto_id: u32,
    callee: JsValue,
    id: crate::heap::NativeFnId,
) {
    match vm.natives.get(id.0 as usize) {
        Some(NativeCallable::Bound { .. }) => {
            vm.stats.jit_slow_bound_call += 1;
            vm.stats.jit_exit_call_bound += 1;
        }
        Some(NativeCallable::Builtin(f, _))
            if std::ptr::fn_addr_eq(*f, crate::builtins::fn_apply as BuiltinFn)
                || std::ptr::fn_addr_eq(*f, crate::builtins::fn_call as BuiltinFn) =>
        {
            vm.stats.jit_slow_apply += 1;
            vm.stats.jit_exit_call_fn_call_apply += 1;
        }
        _ => {
            vm.stats.jit_exit_call_native += 1;
            if vm.jit_stats_enabled {
                let bname = vm.describe_native_callable(callee, id);
                vm.record_jit_builtin_exit(proto_id, bname);
            }
        }
    }
}

#[inline(never)]
fn jit_call_record_compiled_stats(
    vm: &mut Vm,
    prev_ic_target: Option<crate::ic::CallTarget>,
    is_js_fn_proto: Option<u32>,
    callee: JsValue,
    argc: usize,
) {
    if let Some(pid) = is_js_fn_proto {
        let is_poly_or_miss = matches!(
            prev_ic_target,
            Some(
                crate::ic::CallTarget::Polymorphic
                    | crate::ic::CallTarget::NativeBuiltin { .. }
                    | crate::ic::CallTarget::HostMethod { .. }
                    | crate::ic::CallTarget::FastHost { .. }
                    | crate::ic::CallTarget::BoundFn { .. }
            )
        ) || matches!(
            prev_ic_target,
            Some(crate::ic::CallTarget::JsProto { proto_id: prev }) if prev != pid
        ) || matches!(
            prev_ic_target,
            Some(crate::ic::CallTarget::PolyJs { targets, .. })
                if !targets.contains(&pid)
        );
        if is_poly_or_miss {
            vm.stats.jit_exit_call_poly_target += 1;
        } else if matches!(
            prev_ic_target,
            None | Some(crate::ic::CallTarget::Uninitialized)
        ) {
            vm.stats.jit_exit_call_cold_ic += 1;
        } else {
            let flags = vm.protos.get(pid as usize).map_or(0, |p| p.call_flags);
            if (flags & crate::bytecode::CALL_FLAG_CLASS_CTOR) != 0 {
                vm.stats.jit_exit_call_class_ctor += 1;
            } else if (flags & crate::bytecode::CALL_FLAG_HAS_TRY_OR_WITH) != 0 {
                vm.stats.jit_exit_call_has_try += 1;
            } else if (flags & crate::bytecode::CALL_FLAG_HAS_ARGUMENTS) != 0 {
                vm.stats.jit_exit_call_uses_arguments += 1;
            } else if (flags & crate::bytecode::CALL_FLAG_HAS_REST) != 0 {
                vm.stats.jit_exit_call_has_rest += 1;
            } else {
                vm.stats.jit_exit_call_no_direct_target += 1;
                if vm.jit_stats_enabled {
                    let reason = classify_no_direct_target(vm, pid, callee, argc);
                    vm.record_jit_no_direct_target_reason(reason);
                }
            }
        }
    } else if callee
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Proxy)
    {
        vm.stats.jit_exit_call_proxy += 1;
    } else {
        vm.stats.jit_exit_call_non_callable += 1;
    }
}

#[inline(never)]
fn jit_call_record_uncompiled_stats(
    vm: &mut Vm,
    proto_id: u32,
    is_js_fn_proto: Option<u32>,
    callee: JsValue,
) {
    if let Some(pid) = is_js_fn_proto {
        vm.stats.jit_exit_call_not_compiled += 1;
        if vm.jit_stats_enabled {
            vm.record_jit_uncompiled_call(proto_id, pid);
        }
    } else if callee
        .as_handle()
        .is_some_and(|h| h.kind() == HeapKind::Proxy)
    {
        vm.stats.jit_exit_call_proxy += 1;
    } else {
        vm.stats.jit_exit_call_non_callable += 1;
    }
}

/// Invokes a JS or native callable, syncing cooperative fuel with `ctx.fuel`.
pub(crate) extern "C" fn jit_call(
    ctx: *mut JitContext,
    callee_bits: u64,
    this_bits: u64,
    args_ptr: *const u64,
    argc: u32,
    call_ic_idx: u32,
) -> u64 {
    if ctx.is_null() {
        return JsValue::undefined().to_bits();
    }
    record_rt_call_ctx(ctx, "jit_call");
    let count = argc as usize;
    let args: &[JsValue] = if count > 0 && !args_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `count` initialized `u64` NaN-boxed values,
        // and `JsValue` is `#[repr(transparent)]` over `u64`.
        unsafe { slice::from_raw_parts(args_ptr.cast::<JsValue>(), count) }
    } else {
        &[]
    };
    // Sync fuel from JIT context into VM before calling out, then back after return.
    // SAFETY: `ctx` is valid and exclusively accessed for this trampoline call.
    let saved_fuel = unsafe { (*ctx).fuel };
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, proto_id| {
            vm.fuel = saved_fuel;
            let callee = JsValue::from_bits(callee_bits);
            let prev_ic_target =
                jit_call_record_ic(ctx, vm, proto_id, call_ic_idx, callee_bits, callee);
            let this_val = JsValue::from_bits(this_bits);
            let saved_roots = vm.save_roots();
            vm.push_root(callee);
            vm.push_root(this_val);
            for &arg in args {
                vm.push_root(arg);
            }
            if let Err(err) = vm.check_native_stack() {
                vm.restore_roots(saved_roots);
                return Err(err);
            }
            if vm.needs_gc_safepoint()
                && let Err(err) = vm.gc_safepoint()
            {
                vm.restore_roots(saved_roots);
                return Err(err);
            }
            let mut is_native_classified = false;
            let mut is_js_fn_proto: Option<u32> = None;
            if let Some(h) = callee.as_handle() {
                if h.kind() == HeapKind::NativeFn
                    && let Some(id) = vm.heap.native_fn(h)
                {
                    is_native_classified = true;
                    jit_call_classify_native(vm, proto_id, callee, id);
                } else if h.kind() == HeapKind::Function {
                    is_js_fn_proto = vm.heap.func(h).map(|f| f.proto_id());
                }
            }
            let prev_reentry = vm.set_jit_reentry_caller("call_value");
            let callee_epoch_before = is_js_fn_proto
                .and_then(|cpid| vm.protos.get(cpid as usize))
                .map_or(0, |p| p.ic_epoch);
            let res = match call_compiled(vm, callee, this_val, args) {
                Some(r) => {
                    if !is_native_classified {
                        jit_call_record_compiled_stats(
                            vm,
                            prev_ic_target,
                            is_js_fn_proto,
                            callee,
                            args.len(),
                        );
                    }
                    r
                }
                None => {
                    if !is_native_classified {
                        jit_call_record_uncompiled_stats(vm, proto_id, is_js_fn_proto, callee);
                    }
                    if let Some(fn_h) = callee
                        .as_handle()
                        .filter(|h| h.kind() == HeapKind::Function)
                    {
                        vm.call_uncompiled_js_from_jit(fn_h, this_val, args)
                    } else {
                        let is_callable_kind = matches!(
                            callee.as_handle().map(|h| h.kind()),
                            Some(HeapKind::NativeFn | HeapKind::Function | HeapKind::Proxy)
                        );
                        if !is_callable_kind {
                            sync_jit_call_ip(vm, frame_idx, proto_id, call_ic_idx);
                        }
                        let prev_native = if is_native_classified {
                            vm.set_jit_reentry_caller("builtin_callback")
                        } else {
                            vm.set_jit_reentry_caller("call_value")
                        };
                        let out = vm.call_value(callee, this_val, args);
                        vm.restore_jit_reentry_caller(prev_native);
                        out
                    }
                }
            };
            if let Some(cpid) = is_js_fn_proto
                && vm
                    .protos
                    .get(cpid as usize)
                    .is_some_and(|p| p.ic_epoch != callee_epoch_before)
                && let Some(caller_p) = vm.protos.get_mut(proto_id as usize)
            {
                caller_p.ic_epoch = caller_p.ic_epoch.wrapping_add(1);
            }
            vm.restore_jit_reentry_caller(prev_reentry);
            vm.restore_roots(saved_roots);
            // SAFETY: `ctx` remains valid after call returns; update remaining fuel.
            unsafe {
                (*ctx).fuel = vm.fuel;
            }
            Ok(res?.to_bits())
        },
    )
}

/// Reads a captured variable slot from the active frame's context chain.
pub extern "C" fn jit_load_ctx(ctx: *mut JitContext, depth: u32, slot: u32) -> u64 {
    record_rt_call_ctx(ctx, "jit_load_ctx");
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| {
            let val = vm.load_ctx_slot(frame_idx, depth as u16, slot as u16)?;
            let val = if val.is_empty() {
                JsValue::undefined()
            } else {
                val
            };
            Ok(val.to_bits())
        },
    )
}

/// Writes a captured variable slot in the active frame's context chain.
pub extern "C" fn jit_store_ctx(ctx: *mut JitContext, depth: u32, slot: u32, val_bits: u64) -> i32 {
    record_rt_call_ctx(ctx, "jit_store_ctx");
    with_ctx_vm(ctx, 1, |vm, frame_idx, _proto_id| {
        vm.store_ctx_slot(
            frame_idx,
            depth as u16,
            slot as u16,
            JsValue::from_bits(val_bits),
        )?;
        Ok(0)
    })
}

/// Returns the frame a helper acts on. `usize::MAX` marks a direct callee, whose
/// `FRAME_JIT` record is the top frame.
#[inline]
fn active_frame(vm: &Vm, frame_idx: usize) -> usize {
    if frame_idx == usize::MAX {
        vm.frames.len().saturating_sub(1)
    } else {
        frame_idx
    }
}

/// [`jit_context_op`] opcode for `OpCode::PushContext`.
pub const CONTEXT_OP_PUSH: u32 = 0;
/// [`jit_context_op`] opcode for `OpCode::PopContext`.
pub const CONTEXT_OP_POP: u32 = 1;
/// [`jit_context_op`] opcode for `OpCode::CopyContext`.
pub const CONTEXT_OP_COPY: u32 = 2;

/// Pushes, pops or copies the active frame's context and keeps `context_bits` in sync.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_context_op(ctx: *mut JitContext, op: u32, slots: u32) -> i32 {
    record_rt_call_ctx(ctx, "jit_context_op");
    // Popping a context never allocates, throws, or triggers GC.
    if op == CONTEXT_OP_POP {
        return with_ctx_vm(ctx, 1, |vm, frame_idx, _proto_id| {
            let frame_idx = active_frame(vm, frame_idx);
            vm.exec_pop_context(frame_idx);
            let bits = vm
                .frames
                .get(frame_idx)
                .and_then(|f| f.context())
                .map_or(0, |h| JsValue::from_handle(h).to_bits());
            // SAFETY: `ctx` is non-null here and exclusively accessed for this call.
            unsafe {
                (*ctx).context_bits = bits;
            }
            Ok(0)
        });
    }
    with_ctx_vm_gc_retry(ctx, 1, &[], |vm, frame_idx, _proto_id| {
        let frame_idx = active_frame(vm, frame_idx);
        match op {
            CONTEXT_OP_PUSH => vm.exec_push_context(frame_idx, slots as u16)?,
            _ => vm.exec_copy_context(frame_idx)?,
        }
        let bits = vm
            .frames
            .get(frame_idx)
            .and_then(|f| f.context())
            .map_or(0, |h| JsValue::from_handle(h).to_bits());
        // SAFETY: `ctx` is non-null here and exclusively accessed for this call.
        unsafe {
            (*ctx).context_bits = bits;
        }
        Ok(0)
    })
}

/// Allocates the closure for `OpCode::MakeClosure` in the active frame's scope.
pub extern "C" fn jit_make_closure(ctx: *mut JitContext, child_id: u32) -> u64 {
    record_rt_call_ctx(ctx, "jit_make_closure");
    with_ctx_vm_gc_retry(
        ctx,
        JsValue::undefined().to_bits(),
        &[],
        |vm, frame_idx, _proto_id| {
            vm.stats.jit_exit_closure_create += 1;
            let frame_idx = active_frame(vm, frame_idx);
            Ok(vm.make_closure(frame_idx, child_id)?.to_bits())
        },
    )
}

/// Reads `new.target` of the active frame.
pub extern "C" fn jit_load_new_target(ctx: *mut JitContext) -> u64 {
    record_rt_call_ctx(ctx, "jit_load_new_target");
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| {
            let frame_idx = active_frame(vm, frame_idx);
            Ok(vm.frames.new_target(frame_idx).to_bits())
        },
    )
}

/// Reads the active call frame's `this` binding.
pub extern "C" fn jit_load_this(ctx: *mut JitContext) -> u64 {
    record_rt_call_ctx(ctx, "jit_load_this");
    with_ctx_vm(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, frame_idx, _proto_id| {
            let val = vm
                .frames
                .get(frame_idx)
                .map(|f| f.this_val)
                .unwrap_or_else(JsValue::undefined);
            Ok(val.to_bits())
        },
    )
}

/// Returns a cached string constant from `proto.constants[idx]`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_load_const_str(ctx: *mut JitContext, idx: u32) -> u64 {
    record_rt_call_ctx(ctx, "jit_load_const_str");
    if !ctx.is_null() {
        // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous call.
        let (vm_ptr, proto_id) = unsafe { ((*ctx).vm, (*ctx).proto_id) };
        if !vm_ptr.is_null() {
            // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
            let vm = unsafe { &*vm_ptr };
            // A cache hit allocates nothing, so no context pointer needs a refresh.
            if let Some(Some(h)) = vm
                .proto_str_cache
                .get(proto_id as usize)
                .and_then(|row| row.get(idx as usize))
            {
                return JsValue::from_handle(*h).to_bits();
            }
        }
    }
    with_ctx_vm_gc_retry(
        ctx,
        JsValue::undefined().to_bits(),
        &[],
        |vm, _frame_idx, proto_id| {
            let h = vm.get_or_alloc_const_string(proto_id, idx)?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

/// Evaluates ECMAScript `typeof` on `val_bits`.
pub extern "C" fn jit_typeof_val(ctx: *mut JitContext, val_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_typeof_val");
    let val = JsValue::from_bits(val_bits);
    with_ctx_vm_gc_retry(
        ctx,
        JsValue::undefined().to_bits(),
        &[val],
        |vm, _frame_idx, _proto_id| {
            let ty = vm.typeof_value(val)?;
            Ok(ty.to_bits())
        },
    )
}

/// Allocates an empty ordinary object inheriting from `Object.prototype`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_new_object(ctx: *mut JitContext) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_object");
    if !ctx.is_null() {
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            if !vm.heap.should_collect() {
                let (old_fm_ptr, old_fm_len) =
                    unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                if let Ok(h) = vm.heap.alloc_object(vm.cur_realm.object_proto) {
                    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                    if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                        let inline_slots_ptr = vm.heap.inline_slots_raw();
                        let slot_gen_ptr = vm.heap.slot_gen_raw();
                        unsafe {
                            (*ctx).fast_meta_ptr = fm_ptr;
                            (*ctx).fast_meta_len = fm_len;
                            (*ctx).inline_slots_ptr = inline_slots_ptr;
                            (*ctx).slot_gen_ptr = slot_gen_ptr;
                        }
                    }
                    return JsValue::from_handle(h).to_bits();
                }
            }
        }
    }
    with_ctx_vm_gc_retry(
        ctx,
        JsValue::undefined().to_bits(),
        &[],
        |vm, _frame_idx, _proto_id| {
            let h = vm.heap.alloc_object(vm.cur_realm.object_proto)?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

/// Allocates an ordinary object with `shape_id` and up to `INLINE_PROP_SLOTS` inline slots
/// copied from `vals_ptr[..count]`. Returns `TAG_EMPTY` (`0xfffe_0000_0000_0000`) when
/// `Object.prototype` is no longer clean so the JIT can fall back to the interpreter.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_new_object_with_shape_inline(
    ctx: *mut JitContext,
    shape_id: u32,
    vals_ptr: *const u64,
    count: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_object_with_shape_inline");
    const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;
    let n = (count as usize).min(crate::heap::INLINE_PROP_SLOTS);
    let mut vals = [JsValue::undefined(); crate::heap::INLINE_PROP_SLOTS];
    if n > 0 && !vals_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `n` initialized `u64` NaN-boxed values.
        let raw = unsafe { slice::from_raw_parts(vals_ptr, n) };
        for (dst, &bits) in vals[..n].iter_mut().zip(raw.iter()) {
            *dst = JsValue::from_bits(bits);
        }
    }
    with_ctx_vm_gc_retry(ctx, TAG_EMPTY, &vals[..n], |vm, _frame_idx, _proto_id| {
        if !vm.is_virtual_alloc_proto_clean() {
            return Ok(TAG_EMPTY);
        }
        let h = vm.heap.alloc_object_with_inline(
            vm.cur_realm.object_proto,
            crate::shape::ShapeId(shape_id),
            &vals[..n],
        )?;
        Ok(JsValue::from_handle(h).to_bits())
    })
}

/// Allocates an ordinary object with `shape_id` and up to 8 slot values (inline + overflow)
/// copied from `vals_ptr[..count]`. Returns `TAG_EMPTY` (`0xfffe_0000_0000_0000`) on error.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_new_object_with_shape_vals(
    ctx: *mut JitContext,
    shape_id: u32,
    vals_ptr: *const u64,
    count: u32,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_object_with_shape_vals");
    const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;
    const MAX_SLOTS: usize = 8;
    let n = (count as usize).min(MAX_SLOTS);
    let mut vals = [JsValue::undefined(); MAX_SLOTS];
    if n > 0 && !vals_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `n` initialized `u64` NaN-boxed values.
        let raw = unsafe { slice::from_raw_parts(vals_ptr, n) };
        for (dst, &bits) in vals[..n].iter_mut().zip(raw.iter()) {
            *dst = JsValue::from_bits(bits);
        }
    }
    with_ctx_vm_gc_retry(ctx, TAG_EMPTY, &vals[..n], |vm, _frame_idx, _proto_id| {
        let h = vm.heap.alloc_object_with_slots(
            vm.cur_realm.object_proto,
            crate::shape::ShapeId(shape_id),
            &vals[..n],
        )?;
        Ok(JsValue::from_handle(h).to_bits())
    })
}

/// Allocates an array from `count` contiguous NaN-boxed elements at `elems_ptr`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_new_array(ctx: *mut JitContext, elems_ptr: *const u64, count: u32) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_array");
    let len = count as usize;
    let raw_slice: &[u64] = if len > 0 && !elems_ptr.is_null() {
        // SAFETY: Cranelift stack slot holds `count` initialized `u64` NaN-boxed values.
        unsafe { slice::from_raw_parts(elems_ptr, len) }
    } else {
        &[]
    };
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            let saved = vm.save_roots();
            for &bits in raw_slice {
                vm.push_root(JsValue::from_bits(bits));
            }
            if vm.needs_gc_safepoint()
                && let Err(err) = vm.gc_safepoint()
            {
                vm.restore_roots(saved);
                return Err(err);
            }
            let elems: Vec<JsValue> = raw_slice.iter().copied().map(JsValue::from_bits).collect();
            let res = match vm.heap.alloc_array(elems) {
                Err(EcmaError::OutOfMemory) => {
                    vm.collect_garbage();
                    let retry_elems: Vec<JsValue> =
                        raw_slice.iter().copied().map(JsValue::from_bits).collect();
                    vm.heap.alloc_array(retry_elems)
                }
                other => other,
            };
            vm.restore_roots(saved);
            let h = res?;
            Ok(JsValue::from_handle(h).to_bits())
        },
    )
}

#[inline]
fn eval_bigint_binop(
    op: u32,
    ba: &crate::bigint::JsBigInt,
    bb: &crate::bigint::JsBigInt,
) -> Result<crate::bigint::JsBigInt, EcmaError> {
    match op {
        0 => Ok(ba.add(bb)),
        1 => Ok(ba.sub(bb)),
        2 => Ok(ba.mul(bb)),
        3 => ba
            .div(bb)
            .ok_or_else(|| EcmaError::RangeError("Division by zero".into())),
        4 => ba
            .rem(bb)
            .ok_or_else(|| EcmaError::RangeError("Division by zero".into())),
        5 => Ok(ba.bit_and(bb)),
        6 => Ok(ba.bit_or(bb)),
        7 => Ok(ba.bit_xor(bb)),
        8 => ba.shl(bb).map_err(|msg| EcmaError::RangeError(msg.into())),
        9 => ba.shr(bb).map_err(|msg| EcmaError::RangeError(msg.into())),
        15 => Ok(ba.neg()),
        16 => Ok(ba.bit_not()),
        17 => Ok(ba.add(&crate::bigint::JsBigInt::Small(1))),
        18 => Ok(ba.sub(&crate::bigint::JsBigInt::Small(1))),
        _ => Err(EcmaError::TypeError("Invalid BigInt binary op".into())),
    }
}

/// Evaluates a `BigInt` operator for JIT code.
///
/// Op codes: `0 = Add, 1 = Sub, 2 = Mul, 3 = Div, 4 = Mod, 5 = BitAnd, 6 = BitOr, 7 = BitXor,
/// 8 = Shl, 9 = Shr, 10 = Lt, 11 = LtEq, 12 = Gt, 13 = GtEq, 14 = StrictEq, 15 = Neg,
/// 16 = BitNot, 17 = Inc, 18 = Dec`. Unary ops ignore `b_bits` (pass the operand twice). Comparisons
/// return raw `0`/`1` and never allocate. Returns `TAG_EMPTY` when either operand is not a
/// `BigInt` handle so the caller can deopt.
///
/// Arithmetic ops can collect garbage, so the caller flushes live registers first.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_bigint_binop(ctx: *mut JitContext, op: u32, a_bits: u64, b_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_bigint_binop");
    const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;
    let va = JsValue::from_bits(a_bits);
    let vb = JsValue::from_bits(b_bits);
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            if (10..=14).contains(&op) {
                let (Some(ba), Some(bb)) = (vm.heap.as_js_bigint(va), vm.heap.as_js_bigint(vb))
                else {
                    return TAG_EMPTY;
                };
                return u64::from(match op {
                    10 => ba < bb,
                    11 => ba <= bb,
                    12 => ba > bb,
                    13 => ba >= bb,
                    _ => ba == bb,
                });
            }
            if !vm.heap.should_collect() {
                if let (Some(ba), Some(bb)) = (vm.heap.as_js_bigint(va), vm.heap.as_js_bigint(vb)) {
                    if let Ok(res) = eval_bigint_binop(op, &ba, &bb) {
                        let (old_fm_ptr, old_fm_len) =
                            unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                        if let Ok(v) = vm.heap.alloc_js_bigint(res) {
                            let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                            if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                                let inline_slots_ptr = vm.heap.inline_slots_raw();
                                let slot_gen_ptr = vm.heap.slot_gen_raw();
                                unsafe {
                                    (*ctx).fast_meta_ptr = fm_ptr;
                                    (*ctx).fast_meta_len = fm_len;
                                    (*ctx).inline_slots_ptr = inline_slots_ptr;
                                    (*ctx).slot_gen_ptr = slot_gen_ptr;
                                }
                            }
                            return v.to_bits();
                        }
                    }
                } else {
                    return TAG_EMPTY;
                }
            }
        }
    }
    with_ctx_vm_gc_retry(ctx, TAG_EMPTY, &[va, vb], |vm, _frame_idx, _proto_id| {
        if let (Some(ba), Some(bb)) = (vm.heap.as_js_bigint(va), vm.heap.as_js_bigint(vb)) {
            let res = eval_bigint_binop(op, &ba, &bb)?;
            Ok(vm.heap.alloc_js_bigint(res)?.to_bits())
        } else {
            Ok(TAG_EMPTY)
        }
    })
}

#[inline]
fn jit_add_operand_kind(v: JsValue) -> &'static str {
    if v.as_int().is_some() {
        "i32"
    } else if v.as_f64().is_some() {
        "f64"
    } else if v.as_bool().is_some() {
        "bool"
    } else if v.is_undefined() {
        "undef"
    } else if v.is_null() {
        "null"
    } else if let Some(h) = v.as_handle() {
        match h.kind() {
            HeapKind::String => "str",
            HeapKind::BigInt => "bigint",
            HeapKind::Object | HeapKind::Array | HeapKind::Function => "obj",
            _ => "other",
        }
    } else {
        "other"
    }
}

/// Non-GC, non-flushing leaf helper for `string + string`.
///
/// Never triggers GC, never throws, and never mutates `fast_meta` or `reg_stack`.
/// Returns `0` when the caller must fall back to [`jit_add_slow`].
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_add_str_str_leaf(ctx: *mut JitContext, a_bits: u64, b_bits: u64) -> u64 {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    let vm = unsafe { &mut *vm_ptr };
    if vm.needs_gc_safepoint() || vm.heap.over_limit() {
        return 0;
    }
    let (Some(ha), Some(hb)) = (
        JsValue::from_bits(a_bits).as_handle(),
        JsValue::from_bits(b_bits).as_handle(),
    ) else {
        return 0;
    };
    if ha.kind() != crate::value::HeapKind::String || hb.kind() != crate::value::HeapKind::String {
        return 0;
    }
    const SHORT_JOIN_LIMIT: usize = 16;
    let res = if let (Some(sa), Some(sb)) = (
        vm.heap.string_as_flat_str(ha),
        vm.heap.string_as_flat_str(hb),
    ) && sa.len().saturating_add(sb.len()) <= SHORT_JOIN_LIMIT
        && vm.heap.string_is_ascii(ha)
        && vm.heap.string_is_ascii(hb)
    {
        let ba = sa.as_bytes();
        let bb = sb.as_bytes();
        let total = ba.len() + bb.len();
        let mut buf = [0u8; SHORT_JOIN_LIMIT];
        buf[..ba.len()].copy_from_slice(ba);
        buf[ba.len()..total].copy_from_slice(bb);
        vm.heap.alloc_inline_ascii(&buf[..total])
    } else {
        vm.heap.alloc_cons_string(ha, hb)
    };
    match res {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(_) => 0,
    }
}

/// Non-GC, non-flushing leaf helper for `string + i32`.
///
/// Never triggers GC, never throws, and never mutates `fast_meta` or `reg_stack`.
/// Returns `0` when the caller must fall back to [`jit_add_slow`].
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_add_str_i32_leaf(ctx: *mut JitContext, a_bits: u64, b_bits: u64) -> u64 {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    let vm = unsafe { &mut *vm_ptr };
    if vm.needs_gc_safepoint() || vm.heap.over_limit() {
        return 0;
    }
    let (Some(ha), Some(bi)) = (
        JsValue::from_bits(a_bits).as_handle(),
        JsValue::from_bits(b_bits).as_int(),
    ) else {
        return 0;
    };
    if ha.kind() != crate::value::HeapKind::String {
        return 0;
    }
    let mut num_buf = [0u8; 12];
    let num_len = crate::vm::fmt_i32_to_stack(bi, &mut num_buf);
    let res = if let Some(sa) = vm.heap.string_as_flat_str(ha)
        && sa.len().saturating_add(num_len) <= crate::heap::INLINE_STR_MAX_BYTES
    {
        let ba = sa.as_bytes();
        let total = ba.len() + num_len;
        let mut buf = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
        buf[..ba.len()].copy_from_slice(ba);
        buf[ba.len()..total].copy_from_slice(&num_buf[..num_len]);
        if vm.heap.string_is_ascii(ha) {
            vm.heap.alloc_inline_ascii(&buf[..total])
        } else if let Ok(s) = std::str::from_utf8(&buf[..total]) {
            vm.heap.alloc_str(s)
        } else {
            vm.heap.alloc_str_plus_i32(ha, bi)
        }
    } else {
        vm.heap.alloc_str_plus_i32(ha, bi)
    };
    match res {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(_) => 0,
    }
}

/// Evaluates ECMAScript `+` for non-numeric operands (string concatenation, BigInt, coercion).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_add_slow(ctx: *mut JitContext, a_bits: u64, b_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_add_slow");
    let va = JsValue::from_bits(a_bits);
    let vb = JsValue::from_bits(b_bits);
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            if vm.jit_stats_enabled {
                vm.record_jit_add_slow_pair(jit_add_operand_kind(va), jit_add_operand_kind(vb));
            }
            if !vm.heap.should_collect() {
                if let (Some(ba), Some(bb)) = (vm.heap.as_js_bigint(va), vm.heap.as_js_bigint(vb)) {
                    let (old_fm_ptr, old_fm_len) =
                        unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                    if let Ok(v) = vm.heap.alloc_js_bigint(ba.add(&bb)) {
                        let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                        if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                            let inline_slots_ptr = vm.heap.inline_slots_raw();
                            let slot_gen_ptr = vm.heap.slot_gen_raw();
                            unsafe {
                                (*ctx).fast_meta_ptr = fm_ptr;
                                (*ctx).fast_meta_len = fm_len;
                                (*ctx).inline_slots_ptr = inline_slots_ptr;
                                (*ctx).slot_gen_ptr = slot_gen_ptr;
                            }
                        }
                        return v.to_bits();
                    }
                }
                let flat_str = |h: crate::value::Handle| -> Option<(&[u8], bool)> {
                    let s = vm.heap.string_as_flat_str(h)?;
                    Some((s.as_bytes(), vm.heap.string_is_ascii(h)))
                };
                let inline_buf = if let (Some(ha), Some(hb)) = (va.as_handle(), vb.as_handle())
                    && ha.kind() == crate::value::HeapKind::String
                    && hb.kind() == crate::value::HeapKind::String
                {
                    if let (Some((sa, a_ascii)), Some((sb, b_ascii))) = (flat_str(ha), flat_str(hb))
                    {
                        let total = sa.len() + sb.len();
                        if total <= crate::heap::INLINE_STR_MAX_BYTES {
                            let mut out = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                            out[..sa.len()].copy_from_slice(sa);
                            out[sa.len()..total].copy_from_slice(sb);
                            Some((out, total, a_ascii && b_ascii))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else if let (Some(ha), Some(bi)) = (va.as_handle(), vb.as_int())
                    && ha.kind() == crate::value::HeapKind::String
                {
                    let mut num_buf = [0u8; 12];
                    let num_len = crate::vm::fmt_i32_to_stack(bi, &mut num_buf);
                    flat_str(ha).and_then(|(sa, a_ascii)| {
                        let total = sa.len() + num_len;
                        if total <= crate::heap::INLINE_STR_MAX_BYTES {
                            let mut out = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                            out[..sa.len()].copy_from_slice(sa);
                            out[sa.len()..total].copy_from_slice(&num_buf[..num_len]);
                            Some((out, total, a_ascii))
                        } else {
                            None
                        }
                    })
                } else if let (Some(ai), Some(hb)) = (va.as_int(), vb.as_handle())
                    && hb.kind() == crate::value::HeapKind::String
                {
                    let mut num_buf = [0u8; 12];
                    let num_len = crate::vm::fmt_i32_to_stack(ai, &mut num_buf);
                    flat_str(hb).and_then(|(sb, b_ascii)| {
                        let total = num_len + sb.len();
                        if total <= crate::heap::INLINE_STR_MAX_BYTES {
                            let mut out = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                            out[..num_len].copy_from_slice(&num_buf[..num_len]);
                            out[num_len..total].copy_from_slice(sb);
                            Some((out, total, b_ascii))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };
                if let Some((out, total, is_ascii)) = inline_buf {
                    let (old_fm_ptr, old_fm_len) =
                        unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                    let alloc_res = if is_ascii {
                        vm.heap.alloc_inline_ascii(&out[..total])
                    } else if let Ok(s) = std::str::from_utf8(&out[..total]) {
                        vm.heap.alloc_str(s)
                    } else {
                        Err(EcmaError::OutOfMemory)
                    };
                    if let Ok(h) = alloc_res {
                        let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                        if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                            let inline_slots_ptr = vm.heap.inline_slots_raw();
                            let slot_gen_ptr = vm.heap.slot_gen_raw();
                            unsafe {
                                (*ctx).fast_meta_ptr = fm_ptr;
                                (*ctx).fast_meta_len = fm_len;
                                (*ctx).inline_slots_ptr = inline_slots_ptr;
                                (*ctx).slot_gen_ptr = slot_gen_ptr;
                            }
                        }
                        return JsValue::from_handle(h).to_bits();
                    }
                }
            }
        }
    }
    with_ctx_vm_rooted(
        ctx,
        JsValue::undefined().to_bits(),
        |vm, _frame_idx, _proto_id| {
            vm.with_temp_roots(&[va, vb], |vm| {
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                let res = if let (Some(ia), Some(ib)) = (va.as_int(), vb.as_int()) {
                    if let Some(sum) = ia.checked_add(ib) {
                        JsValue::from_int(sum)
                    } else {
                        JsValue::from_f64(f64::from(ia) + f64::from(ib))
                    }
                } else if let (Some(ba), Some(bb)) =
                    (vm.heap.as_js_bigint(va), vm.heap.as_js_bigint(vb))
                {
                    let sum = ba.add(&bb);
                    match vm.heap.alloc_js_bigint(sum.clone()) {
                        Err(EcmaError::OutOfMemory) => {
                            vm.collect_garbage();
                            vm.heap.alloc_js_bigint(sum)?
                        }
                        other => other?,
                    }
                } else if let (Some(ha), Some(hb)) = (va.as_handle(), vb.as_handle())
                    && ha.kind() == crate::value::HeapKind::String
                    && hb.kind() == crate::value::HeapKind::String
                {
                    let h = match vm.heap.alloc_cons_string(ha, hb) {
                        Err(EcmaError::OutOfMemory) => {
                            vm.collect_garbage();
                            vm.heap.alloc_cons_string(ha, hb)?
                        }
                        other => other?,
                    };
                    JsValue::from_handle(h)
                } else if let (Some(ha), Some(bi)) = (va.as_handle(), vb.as_int())
                    && ha.kind() == crate::value::HeapKind::String
                {
                    let h = match vm.heap.alloc_str_plus_i32(ha, bi) {
                        Err(EcmaError::OutOfMemory) => {
                            vm.collect_garbage();
                            vm.heap.alloc_str_plus_i32(ha, bi)?
                        }
                        other => other?,
                    };
                    JsValue::from_handle(h)
                } else if let (Some(ai), Some(hb)) = (va.as_int(), vb.as_handle())
                    && hb.kind() == crate::value::HeapKind::String
                {
                    if let Some((sb, _)) = vm.heap.flatten_string_info(hb) {
                        let mut num_buf = [0u8; 12];
                        let num_len = crate::vm::fmt_i32_to_stack(ai, &mut num_buf);
                        let total = num_len.saturating_add(sb.len());
                        if total <= crate::heap::INLINE_STR_MAX_BYTES {
                            let mut out = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                            out[..num_len].copy_from_slice(&num_buf[..num_len]);
                            out[num_len..total].copy_from_slice(sb.as_bytes());
                            let res = if let Ok(s) = std::str::from_utf8(&out[..total]) {
                                match vm.heap.alloc_str(s) {
                                    Err(EcmaError::OutOfMemory) => {
                                        vm.collect_garbage();
                                        vm.heap.alloc_str(s)?
                                    }
                                    other => other?,
                                }
                            } else {
                                let num_str =
                                    std::str::from_utf8(&num_buf[..num_len]).unwrap_or("");
                                let mut buf = String::with_capacity(total);
                                buf.push_str(num_str);
                                buf.push_str(sb);
                                vm.heap.alloc_str(&buf)?
                            };
                            JsValue::from_handle(res)
                        } else {
                            let mut buf = String::with_capacity(total);
                            if let Ok(num_str) = std::str::from_utf8(&num_buf[..num_len]) {
                                buf.push_str(num_str);
                            }
                            buf.push_str(sb);
                            match vm.heap.alloc_string(buf) {
                                Err(EcmaError::OutOfMemory) => {
                                    vm.collect_garbage();
                                    let sb = vm.heap.flatten_string_info(hb).map_or("", |(s, _)| s);
                                    let mut retry =
                                        String::with_capacity(num_len.saturating_add(sb.len()));
                                    if let Ok(num_str) = std::str::from_utf8(&num_buf[..num_len]) {
                                        retry.push_str(num_str);
                                    }
                                    retry.push_str(sb);
                                    vm.heap.alloc_string(retry)?
                                }
                                other => other?,
                            }
                        }
                    } else {
                        let mut num_buf = [0u8; 12];
                        let num_len = crate::vm::fmt_i32_to_stack(ai, &mut num_buf);
                        let mut units =
                            Vec::with_capacity(num_len + vm.heap.str_utf16_len(hb).unwrap_or(0));
                        units.extend(num_buf[..num_len].iter().map(|&b| u16::from(b)));
                        vm.heap.append_utf16_to(hb, &mut units);
                        let h = match vm.heap.alloc_utf16_string_vec(units.clone()) {
                            Err(EcmaError::OutOfMemory) => {
                                vm.collect_garbage();
                                vm.heap.alloc_utf16_string_vec(units)?
                            }
                            other => other?,
                        };
                        JsValue::from_handle(h)
                    }
                } else {
                    vm.add_values(va, vb)?
                };
                Ok(res.to_bits())
            })
        },
    )
}

/// Compares two `HeapKind::String` values for equality without allocating or throwing.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_str_eq(ctx: *mut JitContext, a_bits: u64, b_bits: u64) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    record_rt_call_ctx(ctx, "jit_str_eq");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` remain live and exclusively accessed
    // for the duration of this synchronous trampoline call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; no references escape.
    let vm = unsafe { &mut *vm_ptr };
    let va = JsValue::from_bits(a_bits);
    let vb = JsValue::from_bits(b_bits);
    match (va.as_handle(), vb.as_handle()) {
        (Some(ha), Some(hb))
            if ha.kind() == crate::value::HeapKind::String
                && hb.kind() == crate::value::HeapKind::String =>
        {
            if !vm.needs_gc_safepoint() && !vm.heap.over_limit() {
                if vm.heap.string_is_rope(ha) {
                    let _ = vm.heap.flatten_rope_in_place(ha);
                }
                if vm.heap.string_is_rope(hb) {
                    let _ = vm.heap.flatten_rope_in_place(hb);
                }
            }
            if ha == hb {
                return 1;
            }
            let h_a = vm.heap.string_hash_mut(ha);
            let h_b = vm.heap.string_hash_mut(hb);
            if h_a != h_b {
                return 0;
            }
            i32::from(vm.heap.string_eq(ha, hb))
        }
        _ => 0,
    }
}

/// Evaluates ECMAScript `ToBoolean` for `val_bits` without allocating or throwing.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_is_truthy(ctx: *mut JitContext, val_bits: u64) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    record_rt_call_ctx(ctx, "jit_is_truthy");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` remain live and exclusively accessed
    // for the duration of this synchronous trampoline call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this call frame; no references escape.
    let vm = unsafe { &*vm_ptr };
    i32::from(vm.is_truthy(JsValue::from_bits(val_bits)))
}

/// Resumes or propagates status when a direct native-to-native child returns non-OK
/// while reusing the caller's `JitContext` in place.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_resume_child_in_place(
    ctx: *mut JitContext,
    status: i32,
    child_proto_id: u32,
    child_reg_base: usize,
    child_reg_count: u32,
    child_this_bits: u64,
) -> u64 {
    const TAG_EMPTY_BITS: u64 = 0xfffe_0000_0000_0000;
    if ctx.is_null() {
        return TAG_EMPTY_BITS;
    }
    record_rt_call_ctx(ctx, "jit_resume_child_in_place");
    // SAFETY: `ctx` is valid, live, and exclusively accessed during this synchronous call.
    // Caller fields have already been restored on `ctx`, while `resume_pc`, `fuel`, `ic_hits`,
    // and `pending_error` still reflect the child's exit state.
    let (vm_ptr, child_resume_pc, child_fuel, child_ic_hits) =
        unsafe { ((*ctx).vm, (*ctx).resume_pc, (*ctx).fuel, (*ctx).ic_hits) };
    if vm_ptr.is_null() {
        return TAG_EMPTY_BITS;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this synchronous trampoline call.
    let vm = unsafe { &mut *vm_ptr };
    vm.fuel = child_fuel;
    vm.stats.ic_hits += child_ic_hits;
    // SAFETY: Reset `ic_hits` and `deopt_site_id` so the child's exit state does not leak
    // into the caller's subsequent exit.
    let prev_child_exited = unsafe {
        (*ctx).ic_hits = 0;
        (*ctx).deopt_site_id = u32::MAX;
        let prev = (*ctx).child_frame_exited;
        (*ctx).child_frame_exited = 1;
        prev
    };

    let ret_bits = match status {
        crate::jit::JIT_STATUS_ERROR => {
            let top_match = vm.frames.len().checked_sub(1).filter(|&i| {
                vm.frames.get(i).is_some_and(|f| {
                    f.is_jit() && f.proto_id == child_proto_id && f.reg_base == child_reg_base
                })
            });
            if let Some(top) = top_match {
                let (omit_try_ops, child_used_opt, child_is_baseline) = vm
                    .jit_table
                    .get(child_proto_id as usize)
                    .and_then(Option::as_ref)
                    .map_or((false, false, false), |e| {
                        let (omit, opt) = e
                            .compiled
                            .as_ref()
                            .map_or((false, false), |c| (c.omit_try_ops(), c.used_opt()));
                        (omit, opt, e.tier == crate::vm::JitCodeTier::Baseline)
                    });
                // SAFETY: `ctx` is valid and exclusively accessed.
                let (child_resume_pc, pc_is_next) = unsafe {
                    let rpc = (*ctx).resume_pc;
                    let is_next = (*ctx).resume_pc_is_next;
                    (*ctx).resume_pc_is_next = 0;
                    (rpc, is_next)
                };
                let at_pop_try = vm
                    .protos
                    .get(child_proto_id as usize)
                    .and_then(|p| p.code.get(child_resume_pc as usize))
                    .is_some_and(|op| matches!(op, crate::bytecode::OpCode::PopTry));
                let child_actually_baseline = child_is_baseline || pc_is_next != 0;
                let throw_pc = if child_actually_baseline || (child_used_opt && !at_pop_try) {
                    child_resume_pc
                } else {
                    child_resume_pc.saturating_sub(1)
                };
                if let Some(f) = vm.frames.get_mut(top) {
                    f.ip = throw_pc.saturating_add(1) as usize;
                }
                if omit_try_ops
                    || (vm.frames.extras(top).is_none_or(|e| e.try_stack.is_empty())
                        && vm
                            .protos
                            .get(child_proto_id as usize)
                            .is_some_and(|p| p.can_omit_jit_try()))
                {
                    vm.sync_omitted_try_stack(top, child_proto_id, throw_pc);
                }
            }
            // SAFETY: `ctx` is valid and exclusively accessed; capture before `top_match` is released.
            if let Some(err) = unsafe { (*ctx).pending_error.as_ref() } {
                vm.record_error_frames_if_needed(err);
            }
            if let Some(top) = top_match
                && vm
                    .frames
                    .extras(top)
                    .is_some_and(|e| !e.try_stack.is_empty())
            {
                // SAFETY: `ctx` is valid and exclusively accessed.
                let err = unsafe {
                    (*ctx).has_error = 0;
                    (*ctx)
                        .pending_error
                        .take()
                        .unwrap_or_else(|| EcmaError::TypeError("JIT runtime error".into()))
                };
                let res = vm.resume_direct_child_error(
                    top,
                    child_reg_count as usize,
                    JsValue::from_bits(child_this_bits),
                    err,
                );
                let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                let inline_slots_ptr = vm.heap.inline_slots_raw();
                let slot_gen_ptr = vm.heap.slot_gen_raw();
                // SAFETY: `ctx` is valid and exclusively accessed.
                let parent_proto_id = unsafe { (*ctx).proto_id };
                let (gic_ptr, gic_len) = vm.global_ic_raw(parent_proto_id);
                let dt_ptr = vm.jit_direct_targets.as_ptr();
                let dt_len = vm.jit_direct_targets.len();
                let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
                let rs_cap = vm.reg_stack.len();
                // SAFETY: Refresh cached pointers in case the resumed interpreter reallocated.
                unsafe {
                    (*ctx).fuel = vm.fuel;
                    (*ctx).fast_meta_ptr = fm_ptr;
                    (*ctx).fast_meta_len = fm_len;
                    (*ctx).inline_slots_ptr = inline_slots_ptr;
                    (*ctx).slot_gen_ptr = slot_gen_ptr;
                    (*ctx).global_ics_ptr = gic_ptr;
                    (*ctx).global_ics_len = gic_len;
                    (*ctx).direct_targets_ptr = dt_ptr;
                    (*ctx).direct_targets_len = dt_len;
                    (*ctx).reg_stack_base_ptr = rs_base;
                    (*ctx).reg_stack_cap = rs_cap;
                    let p_base = (*ctx).reg_base;
                    if p_base <= rs_cap {
                        (*ctx).regs_ptr = rs_base.add(p_base);
                    }
                    (*ctx).child_frame_exited = prev_child_exited;
                }
                return match res {
                    Ok(v) => v.to_bits(),
                    Err(e) => {
                        record_error(ctx, e);
                        TAG_EMPTY_BITS
                    }
                };
            }
            if let Some(top) = top_match {
                vm.frames.release_extras_at(top);
            }
            // SAFETY: `ctx` is valid and exclusively accessed.
            unsafe {
                if (*ctx).pending_error.is_none() {
                    (*ctx).pending_error = Some(EcmaError::TypeError("JIT runtime error".into()));
                }
                (*ctx).has_error = 1;
            }
            TAG_EMPTY_BITS
        }
        crate::jit::JIT_STATUS_FUEL_EXHAUSTED => {
            if let Some(top) = vm.frames.len().checked_sub(1).filter(|&i| {
                vm.frames.get(i).is_some_and(|f| {
                    f.is_jit() && f.proto_id == child_proto_id && f.reg_base == child_reg_base
                })
            }) {
                vm.frames.release_extras_at(top);
            }
            let err = if vm.is_stop_requested() {
                EcmaError::Timeout
            } else {
                EcmaError::FuelExhausted
            };
            record_error(ctx, err);
            TAG_EMPTY_BITS
        }
        _ => {
            let res = vm.resume_direct_child_bailout(
                child_proto_id,
                child_reg_base,
                child_reg_count as usize,
                child_resume_pc,
                JsValue::from_bits(child_this_bits),
            );
            let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
            let inline_slots_ptr = vm.heap.inline_slots_raw();
            let slot_gen_ptr = vm.heap.slot_gen_raw();
            // SAFETY: `ctx` is valid and exclusively accessed.
            let parent_proto_id = unsafe { (*ctx).proto_id };
            let (gic_ptr, gic_len) = vm.global_ic_raw(parent_proto_id);
            let dt_ptr = vm.jit_direct_targets.as_ptr();
            let dt_len = vm.jit_direct_targets.len();
            let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
            let rs_cap = vm.reg_stack.len();
            // SAFETY: Refresh cached pointers in case the resumed interpreter reallocated.
            unsafe {
                (*ctx).fuel = vm.fuel;
                (*ctx).fast_meta_ptr = fm_ptr;
                (*ctx).fast_meta_len = fm_len;
                (*ctx).inline_slots_ptr = inline_slots_ptr;
                (*ctx).slot_gen_ptr = slot_gen_ptr;
                (*ctx).global_ics_ptr = gic_ptr;
                (*ctx).global_ics_len = gic_len;
                (*ctx).direct_targets_ptr = dt_ptr;
                (*ctx).direct_targets_len = dt_len;
                (*ctx).reg_stack_base_ptr = rs_base;
                (*ctx).reg_stack_cap = rs_cap;
                let p_base = (*ctx).reg_base;
                if p_base <= rs_cap {
                    (*ctx).regs_ptr = rs_base.add(p_base);
                }
            }
            match res {
                Ok(v) => v.to_bits(),
                Err(err) => {
                    record_error(ctx, err);
                    TAG_EMPTY_BITS
                }
            }
        }
    };
    // SAFETY: `ctx` remains valid after the helper body returns.
    unsafe {
        (*ctx).child_frame_exited = prev_child_exited;
    }
    ret_bits
}
/// Handles a cold exit (bailout, fuel exhaustion, or error) from a register-passing
/// fast direct call.
///
/// Materializes the callee's register snapshot from `regs_buf_ptr[..reg_count]` onto
/// `Vm::reg_stack` when resuming a bailout in the interpreter, restores `ctx` fields,
/// and returns the normal NaN-boxed result bits or `JsValue::empty().to_bits()` (`TAG_EMPTY`)
/// on uncaught error (with `ctx.has_error = 1` and `ctx.pending_error` populated).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_fast_call_exit(
    ctx: *mut JitContext,
    child_proto_id: u32,
    resume_pc: u32,
    deopt_site_id: u32,
    status: i32,
    child_this_bits: u64,
    regs_buf_ptr: *const u64,
    reg_count: u32,
) -> u64 {
    const TAG_EMPTY_BITS: u64 = 0xfffe_0000_0000_0000;
    if ctx.is_null() {
        return TAG_EMPTY_BITS;
    }
    record_rt_call_ctx(ctx, "jit_fast_call_exit");
    // SAFETY: `ctx` is valid and exclusively accessed for this synchronous trampoline call.
    let (
        vm_ptr,
        saved_proto_id,
        saved_reg_base,
        saved_regs_ptr,
        saved_reg_count,
        saved_this_bits,
        saved_resume_pc,
        saved_deopt_site_id,
        child_fuel,
        child_ic_hits,
    ) = unsafe {
        (
            (*ctx).vm,
            (*ctx).proto_id,
            (*ctx).reg_base,
            (*ctx).regs_ptr,
            (*ctx).reg_count,
            (*ctx).this_bits,
            (*ctx).resume_pc,
            (*ctx).deopt_site_id,
            (*ctx).fuel,
            (*ctx).ic_hits,
        )
    };
    if vm_ptr.is_null() {
        return TAG_EMPTY_BITS;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this synchronous trampoline call.
    let vm = unsafe { &mut *vm_ptr };
    vm.fuel = child_fuel;
    vm.stats.ic_hits += child_ic_hits;
    // SAFETY: Reset `ic_hits` so child hits are not double-counted on caller exit.
    unsafe {
        (*ctx).ic_hits = 0;
    }

    match status {
        crate::jit::JIT_STATUS_FUEL_EXHAUSTED => {
            let err = if vm.is_stop_requested() {
                EcmaError::Timeout
            } else {
                EcmaError::FuelExhausted
            };
            record_error(ctx, err);
            TAG_EMPTY_BITS
        }
        crate::jit::JIT_STATUS_ERROR => {
            // SAFETY: Ensure an error is recorded on `ctx` before returning `TAG_EMPTY`.
            unsafe {
                if (*ctx).pending_error.is_none() {
                    (*ctx).pending_error = Some(EcmaError::TypeError("JIT runtime error".into()));
                }
                (*ctx).has_error = 1;
            }
            TAG_EMPTY_BITS
        }
        _ => {
            let rc = reg_count as usize;
            let child_base = vm.reg_top;
            let needed = child_base.saturating_add(rc);
            if !vm.grow_reg_stack(needed) {
                record_error(
                    ctx,
                    EcmaError::RangeError("Maximum call stack size exceeded".to_owned()),
                );
                return TAG_EMPTY_BITS;
            }
            if !regs_buf_ptr.is_null() && rc > 0 {
                // SAFETY: Caller guarantees `regs_buf_ptr` points to `rc` valid `u64` slots.
                let src = unsafe { std::slice::from_raw_parts(regs_buf_ptr, rc) };
                for (dst, &bits) in vm.reg_stack[child_base..child_base + rc]
                    .iter_mut()
                    .zip(src.iter())
                {
                    *dst = JsValue::from_bits(bits);
                }
            }
            vm.reg_top = child_base + rc;
            let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
            let rs_cap = vm.reg_stack.len();
            // SAFETY: Refresh buffer pointers and set child bailout metadata.
            let prev_child_exited = unsafe {
                (*ctx).resume_pc = resume_pc;
                (*ctx).deopt_site_id = deopt_site_id;
                (*ctx).reg_stack_base_ptr = rs_base;
                (*ctx).reg_stack_cap = rs_cap;
                let prev = (*ctx).child_frame_exited;
                (*ctx).child_frame_exited = 2;
                prev
            };
            let res = vm.resume_direct_child_bailout(
                child_proto_id,
                child_base,
                rc,
                resume_pc,
                JsValue::from_bits(child_this_bits),
            );
            // SAFETY: Restore `child_frame_exited`.
            unsafe {
                (*ctx).child_frame_exited = prev_child_exited;
            }
            vm.reg_top = child_base;
            let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
            let inline_slots_ptr = vm.heap.inline_slots_raw();
            let slot_gen_ptr = vm.heap.slot_gen_raw();
            let (gic_ptr, gic_len) = vm.global_ic_raw(saved_proto_id);
            let dt_ptr = vm.jit_direct_targets.as_ptr();
            let dt_len = vm.jit_direct_targets.len();
            let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
            let rs_cap = vm.reg_stack.len();
            // SAFETY: Restore caller's `ctx` fields and refresh cached VM pointers.
            unsafe {
                (*ctx).proto_id = saved_proto_id;
                (*ctx).reg_base = saved_reg_base;
                (*ctx).reg_count = saved_reg_count;
                (*ctx).this_bits = saved_this_bits;
                (*ctx).resume_pc = saved_resume_pc;
                (*ctx).deopt_site_id = saved_deopt_site_id;
                (*ctx).fuel = vm.fuel;
                (*ctx).fast_meta_ptr = fm_ptr;
                (*ctx).fast_meta_len = fm_len;
                (*ctx).inline_slots_ptr = inline_slots_ptr;
                (*ctx).slot_gen_ptr = slot_gen_ptr;
                (*ctx).global_ics_ptr = gic_ptr;
                (*ctx).global_ics_len = gic_len;
                (*ctx).direct_targets_ptr = dt_ptr;
                (*ctx).direct_targets_len = dt_len;
                (*ctx).reg_stack_base_ptr = rs_base;
                (*ctx).reg_stack_cap = rs_cap;
                (*ctx).regs_ptr = if saved_reg_base <= rs_cap {
                    rs_base.add(saved_reg_base)
                } else {
                    saved_regs_ptr
                };
            }
            match res {
                Ok(v) => v.to_bits(),
                Err(e) => {
                    record_error(ctx, e);
                    TAG_EMPTY_BITS
                }
            }
        }
    }
}

/// Releases any pooled `FrameExtras` attached to `frame_idx` on direct-call return.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_release_frame_extras(ctx: *mut JitContext, frame_idx: usize) {
    if ctx.is_null() {
        return;
    }
    record_rt_call_ctx(ctx, "jit_release_frame_extras");
    // SAFETY: `ctx` is valid and exclusively accessed for this synchronous trampoline call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this synchronous call.
    let vm = unsafe { &mut *vm_ptr };
    vm.frames.release_extras_at(frame_idx);
}

/// Grows `vm.frames` and/or `vm.reg_stack` in place so direct JIT calls stay in compiled code.
///
/// Returns `1` when both buffers can accommodate the pending call, or `0` when `max_call_depth`
/// or `MAX_REG_STACK` would be exceeded (caller falls back to slow path to throw `RangeError`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_grow_call_buffers(ctx: *mut JitContext, needed_reg_top: usize) -> i32 {
    if ctx.is_null() || needed_reg_top > crate::vm::MAX_REG_STACK {
        return 0;
    }
    record_rt_call_ctx(ctx, "jit_grow_call_buffers");
    // SAFETY: `ctx` is valid and exclusively accessed for this synchronous trampoline call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    // SAFETY: `vm_ptr` is exclusively borrowed for this synchronous call.
    let vm = unsafe { &mut *vm_ptr };
    // SAFETY: `ctx` is live and exclusively accessed for this call.
    let fc_depth = unsafe { (*ctx).fast_call_depth as usize };
    let needed_frames = vm
        .frames
        .len()
        .saturating_add(fc_depth)
        .saturating_add(if fc_depth > 0 { 2 } else { 1 });
    if needed_frames > vm.frames.raw_cap()
        && !vm.frames.grow_for_jit(needed_frames, vm.max_call_depth)
    {
        return 0;
    }
    if needed_reg_top > vm.reg_stack.len() {
        let cap = vm.reg_stack.capacity();
        if needed_reg_top > cap {
            return 0;
        }
        let new_len = vm
            .reg_stack
            .len()
            .max(1)
            .saturating_mul(2)
            .max(needed_reg_top)
            .min(crate::vm::MAX_REG_STACK)
            .min(cap);
        if !vm.grow_reg_stack(new_len) {
            return 0;
        }
    }
    // `reg_stack` never reallocates, so `reg_stack_base_ptr` and `regs_ptr` stay valid;
    // only the initialized slot count changes.
    // SAFETY: `ctx` is live and exclusively accessed for this call.
    unsafe {
        (*ctx).reg_stack_cap = vm.reg_stack.len();
    }
    1
}

/// Reports that a direct native-to-native call target reached its `run_limit` threshold.
///
/// Never allocates, triggers GC, throws, or mutates `ctx` / register state.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_report_direct_call_hot(ctx: *mut JitContext, proto_id: u32) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` and `ctx.vm` are live for the duration of the JIT call.
    unsafe {
        let vm_ptr = (*ctx).vm;
        if !vm_ptr.is_null() {
            (*vm_ptr).record_hot_direct_call(proto_id);
        }
    }
}

/// Fast path for `Array.prototype.push(value)` on a plain mutable array.
///
/// Returns the new array length as a NaN-boxed Smi, or `TAG_EMPTY` on any guard miss
/// so the caller falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_array_push_one(ctx: *mut JitContext, arr_bits: u64, val_bits: u64) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_array_push_one");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let arr = JsValue::from_bits(arr_bits);
    let Some(h) = arr.as_handle() else {
        return fallback;
    };
    if h.kind() != crate::value::HeapKind::Array
        || !vm.is_virtual_alloc_proto_clean()
        || (!vm.array_props.is_empty() && vm.array_props.contains_key(&h))
    {
        return fallback;
    }
    let val = JsValue::from_bits(val_bits);
    if let Some(new_len) = vm.heap.array_push_fast(h, val) {
        return JsValue::from_int(new_len).to_bits();
    }
    with_ctx_vm_rooted(ctx, fallback, |vm, _fi, _pid| {
        if vm.needs_gc_safepoint() {
            vm.with_temp_roots(&[arr, val], |vm| vm.gc_safepoint())?;
        }
        vm.heap.check_budget(8)?;
        let Some(new_len) = vm.heap.array_push_grow(h, val) else {
            return Ok(fallback);
        };
        if new_len <= i32::MAX as usize {
            Ok(JsValue::from_int(new_len as i32).to_bits())
        } else {
            Ok(JsValue::from_f64(new_len as f64).to_bits())
        }
    })
}

/// Fast path for `Array.prototype.pop()` on a plain mutable array.
///
/// Returns the popped value bits (or `undefined` when empty), or `TAG_EMPTY` on any
/// guard miss (including sparse holes) so the caller falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_array_pop(ctx: *mut JitContext, arr_bits: u64) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_array_pop");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let arr = JsValue::from_bits(arr_bits);
    let Some(h) = arr.as_handle() else {
        return fallback;
    };
    if h.kind() != crate::value::HeapKind::Array
        || (!vm.array_props.is_empty() && vm.array_props.contains_key(&h))
    {
        return fallback;
    }
    let Some(popped) = vm.heap.array_pop_fast(h) else {
        return fallback;
    };
    popped.to_bits()
}

/// Fast path for 2-argument `Object.assign(target, src)` when `target` is an empty
/// ordinary object and `src` has only inline plain data properties.
///
/// Never allocates, triggers GC, or throws; returns `TAG_EMPTY` on any guard miss
/// so the caller falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_object_assign_one(
    ctx: *mut JitContext,
    target_bits: u64,
    src_bits: u64,
) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_object_assign_one");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    // SAFETY: `vm_ptr` is uniquely borrowed for the duration of this trampoline call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(target_h) = JsValue::from_bits(target_bits).as_handle() else {
        return fallback;
    };
    let Some(src_h) = JsValue::from_bits(src_bits).as_handle() else {
        return fallback;
    };
    if target_h == src_h || target_h.kind() != HeapKind::Object || src_h.kind() != HeapKind::Object
    {
        return fallback;
    }
    let Some(obj_proto) = vm.cur_realm.object_proto else {
        return fallback;
    };
    if !vm.is_virtual_alloc_proto_clean()
        || !vm.heap.obj(obj_proto).is_some_and(|p| p.proto().is_none())
    {
        return fallback;
    }
    let target_ok = vm.heap.obj(target_h).is_some_and(|o| {
        o.shape() == crate::shape::ShapeId::ROOT
            && o.slot_len() == 0
            && !o.is_dict()
            && o.shape().is_plain()
            && !o.frozen()
            && o.extensible()
            && !o.is_prototype()
            && o.proto() == Some(obj_proto)
    });
    if !target_ok {
        return fallback;
    }
    let src_shape = match vm.heap.obj(src_h) {
        Some(s)
            if !s.is_dict()
                && s.shape().is_plain_public()
                && !s.has_overflow()
                && s.slot_len() <= crate::heap::INLINE_PROP_SLOTS as u32 =>
        {
            s.shape()
        }
        _ => return fallback,
    };
    if vm.shapes.has_proto_key(src_shape) {
        return fallback;
    }
    vm.heap.clone_object_slots_into(src_h, target_h, src_shape);
    target_bits
}

/// Fast path for 3-argument `Object.assign(target, src1, src2)` when `target` is an empty
/// ordinary object and both sources have only inline plain data properties whose combined
/// count fits in inline slots.
///
/// Never allocates heap objects, triggers GC, or throws; returns `TAG_EMPTY` on any guard
/// miss (before mutating `target`) so the caller falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_object_assign_two(
    ctx: *mut JitContext,
    target_bits: u64,
    src1_bits: u64,
    src2_bits: u64,
) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_object_assign_two");
    // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    // SAFETY: `vm_ptr` is uniquely borrowed for the duration of this trampoline call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(target_h) = JsValue::from_bits(target_bits).as_handle() else {
        return fallback;
    };
    let Some(src1_h) = JsValue::from_bits(src1_bits).as_handle() else {
        return fallback;
    };
    let Some(src2_h) = JsValue::from_bits(src2_bits).as_handle() else {
        return fallback;
    };
    if target_h == src1_h
        || target_h == src2_h
        || src1_h == src2_h
        || target_h.kind() != HeapKind::Object
        || src1_h.kind() != HeapKind::Object
        || src2_h.kind() != HeapKind::Object
    {
        return fallback;
    }
    let Some(obj_proto) = vm.cur_realm.object_proto else {
        return fallback;
    };
    if !vm.is_virtual_alloc_proto_clean()
        || !vm.heap.obj(obj_proto).is_some_and(|p| p.proto().is_none())
    {
        return fallback;
    }
    if Some(target_h) == vm.cur_realm.global_this.as_handle()
        || vm.heap.is_host_collection(src1_h)
        || vm.heap.is_host_collection(src2_h)
    {
        return fallback;
    }
    let target_ok = vm.heap.obj(target_h).is_some_and(|o| {
        o.shape() == crate::shape::ShapeId::ROOT
            && o.slot_len() == 0
            && !o.is_dict()
            && o.shape().is_plain()
            && !o.frozen()
            && o.extensible()
            && !o.is_prototype()
            && o.proto() == Some(obj_proto)
    });
    if !target_ok {
        return fallback;
    }
    let (src1_shape, src1_len) = match vm.heap.obj(src1_h) {
        Some(s)
            if !s.is_dict()
                && !s.has_host_data()
                && s.shape().is_plain_public()
                && !s.has_overflow()
                && s.slot_len() <= crate::heap::INLINE_PROP_SLOTS as u32 =>
        {
            (s.shape(), s.slot_len())
        }
        _ => return fallback,
    };
    let (src2_shape, src2_len) = match vm.heap.obj(src2_h) {
        Some(s)
            if !s.is_dict()
                && !s.has_host_data()
                && s.shape().is_plain_public()
                && !s.has_overflow()
                && s.slot_len() <= crate::heap::INLINE_PROP_SLOTS as u32 =>
        {
            (s.shape(), s.slot_len())
        }
        _ => return fallback,
    };
    if src1_len == 0 && src2_len == 0 {
        return target_bits;
    }
    if src1_len == 0 {
        if vm.shapes.has_proto_key(src2_shape) {
            return fallback;
        }
        vm.heap
            .clone_object_slots_into(src2_h, target_h, src2_shape);
        return target_bits;
    }
    if src2_len == 0 {
        if vm.shapes.has_proto_key(src1_shape) {
            return fallback;
        }
        vm.heap
            .clone_object_slots_into(src1_h, target_h, src1_shape);
        return target_bits;
    }
    let proto_ver = vm.cur_realm.for_in_proto_ver;
    let Some(Some(plan)) = vm.assign_plan_cache.get(&(src1_shape, src2_shape)) else {
        return fallback;
    };
    if (plan.adds_new_keys && proto_ver != plan.proto_epoch)
        || plan.final_slot_count > crate::heap::INLINE_PROP_SLOTS as u32
        || plan.copies.iter().any(|&(d, s)| {
            usize::from(d) >= crate::heap::INLINE_PROP_SLOTS
                || usize::from(s) >= crate::heap::INLINE_PROP_SLOTS
        })
    {
        return fallback;
    }
    vm.heap.copy_assign_plan_inline(
        target_h,
        src1_h,
        src1_len,
        src2_h,
        plan.final_shape,
        plan.final_slot_count,
        &plan.copies,
    );
    target_bits
}

/// Fast path for `String.prototype.charAt(idx)` on an ASCII string.
///
/// Returns a cached single-character string handle bits without allocating, or `TAG_EMPTY`
/// when non-ASCII, out of bounds, or the ASCII cache slot is not yet populated.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_string_char_at(ctx: *mut JitContext, str_bits: u64, idx: i32) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_string_char_at");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let s_val = JsValue::from_bits(str_bits);
    let Some(h) = s_val.as_handle() else {
        return fallback;
    };
    if h.kind() != crate::value::HeapKind::String {
        return fallback;
    }
    let Some((s, is_ascii)) = vm.heap.flatten_string_info(h) else {
        return fallback;
    };
    if !is_ascii {
        return fallback;
    }
    if idx < 0 || (idx as usize) >= s.len() {
        return fallback;
    }
    let byte = s.as_bytes()[idx as usize];
    let Some(char_h) = vm.ascii_chars.get(byte as usize).copied().flatten() else {
        return fallback;
    };
    JsValue::from_handle(char_h).to_bits()
}

/// Fast path for `String.prototype.charCodeAt(idx)`.
///
/// Returns the UTF-16 code unit as a Smi (or `NaN` when out of bounds), or `TAG_EMPTY`
/// when `recv` is not a string or `idx` is not an integer. Never allocates a GC object or triggers GC.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_string_char_code_at(
    ctx: *mut JitContext,
    recv_bits: u64,
    idx_bits: u64,
) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_string_char_code_at");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let recv = JsValue::from_bits(recv_bits);
    let Some(h) = recv.as_handle() else {
        return fallback;
    };
    if h.kind() != crate::value::HeapKind::String {
        return fallback;
    }
    let Some(idx) = JsValue::from_bits(idx_bits).as_int() else {
        return fallback;
    };
    if idx < 0 {
        return JsValue::from_f64(f64::NAN).to_bits();
    }
    let _ = vm.heap.flatten_rope_in_place(h);
    match vm.heap.string_code_unit_at(h, idx as usize) {
        Some(cu) => JsValue::from_int(i32::from(cu)).to_bits(),
        None => JsValue::from_f64(f64::NAN).to_bits(),
    }
}

/// Fast path for `String.prototype.slice(start, end)` on an ASCII string.
///
/// May trigger GC before allocating; refreshes `ctx.fast_meta_ptr`/`fast_meta_len` and
/// `regs_ptr` when it collects. Returns `TAG_EMPTY` on non-ASCII or OOM so the caller
/// falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_string_slice(
    ctx: *mut JitContext,
    str_bits: u64,
    start: i32,
    end: i32,
) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_string_slice");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let s_val = JsValue::from_bits(str_bits);
    let Some(h) = s_val.as_handle() else {
        return fallback;
    };
    if h.kind() != crate::value::HeapKind::String {
        return fallback;
    }
    let Some(u16_len) = vm.heap.string_utf16_len(h) else {
        return fallback;
    };
    let len = u16_len as i64;
    let s_idx = if start < 0 {
        (len + i64::from(start)).max(0) as usize
    } else {
        i64::from(start).min(len) as usize
    };
    let e_idx = if end < 0 {
        (len + i64::from(end)).max(0) as usize
    } else {
        i64::from(end).min(len) as usize
    };
    let (old_fm_ptr, old_fm_len) = unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
    let did_gc = vm.heap.should_collect();
    let res = if did_gc {
        let out: crate::error::EcmaResult<u64> = vm.with_temp_roots(&[s_val], |vm| {
            vm.gc_safepoint()?;
            let new_h = vm.heap.alloc_sliced_utf16_string(h, s_idx, e_idx)?;
            Ok(JsValue::from_handle(new_h).to_bits())
        });
        match out {
            Ok(v) => Some(v),
            Err(err) => {
                record_error(ctx, err);
                None
            }
        }
    } else {
        match vm.heap.alloc_sliced_utf16_string(h, s_idx, e_idx) {
            Ok(new_h) => Some(JsValue::from_handle(new_h).to_bits()),
            Err(err) => {
                record_error(ctx, err);
                None
            }
        }
    };
    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
    if did_gc || fm_ptr != old_fm_ptr || fm_len != old_fm_len {
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let rs_cap = vm.reg_stack.len();
        unsafe {
            (*ctx).fast_meta_ptr = fm_ptr;
            (*ctx).fast_meta_len = fm_len;
            (*ctx).inline_slots_ptr = inline_slots_ptr;
            (*ctx).slot_gen_ptr = slot_gen_ptr;
            (*ctx).reg_stack_base_ptr = rs_base;
            (*ctx).reg_stack_cap = rs_cap;
            let base = (*ctx).reg_base;
            if base <= rs_cap {
                (*ctx).regs_ptr = rs_base.add(base);
            }
        }
    }
    res.unwrap_or(fallback)
}

/// Direct `RegExp.prototype.test(str)` trampoline; returns `TAG_EMPTY` on guard miss or error.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_regexp_test(ctx: *mut JitContext, re_bits: u64, arg_bits: u64) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_regexp_test");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let re_val = JsValue::from_bits(re_bits);
    let arg_val = JsValue::from_bits(arg_bits);
    let (Some(re_h), Some(arg_h)) = (re_val.as_handle(), arg_val.as_handle()) else {
        return fallback;
    };
    if re_h.kind() != HeapKind::RegExp || arg_h.kind() != HeapKind::String {
        return fallback;
    }
    // A modified regex can run user code, which the fallback would run a second time.
    if crate::builtins::regexp_fast::unmodified(vm, re_val).is_none() {
        return fallback;
    }
    let cache_hit = if let (Some(re), Some(s)) =
        (vm.heap.regexp(re_h), vm.heap.string_as_flat_str(arg_h))
        && !re.global
        && !re.sticky
        && let Some(Ok(regex)) = re.shared.compiled.get()
        && let Some((matched, spans)) =
            crate::vm::lookup_regexp_results_cache_slice(&vm.regexp_results_cache, regex, s, 0)
    {
        if !matched {
            return JsValue::from_bool(false).to_bits();
        }
        let regex_ptr = std::ptr::from_ref(regex.as_ref()) as usize;
        let (has_spans, spans_len, raw_spans) = match spans {
            Some(sl) if sl.len() <= 8 => {
                let mut arr: [Option<(usize, usize)>; 8] = [None; 8];
                for (i, sp) in sl.iter().enumerate() {
                    arr[i] = *sp;
                }
                (true, sl.len() as u8, arr)
            }
            _ => (false, 0, [None; 8]),
        };
        let need_arc = !vm.cur_realm.last_regexp_match.as_ref().is_some_and(|m| {
            m.pending_regex.as_ref().is_some_and(|(r, sb)| {
                std::ptr::from_ref(r.as_ref()) as usize == regex_ptr && *sb == 0
            })
        });
        let re_arc = if need_arc {
            Some(std::sync::Arc::clone(regex))
        } else {
            None
        };
        Some((regex_ptr, has_spans, spans_len, raw_spans, re_arc))
    } else {
        None
    };
    if let Some((regex_ptr, has_spans, spans_len, raw_spans, re_arc)) = cache_hit {
        vm.store_last_regexp_hit_raw(regex_ptr, arg_h, 0, true, has_spans, spans_len, raw_spans);
        if let Some(arc) = re_arc {
            vm.record_regexp_match_lazy(arg_h, arc, 0);
        } else if let Some(m) = vm.cur_realm.last_regexp_match.as_mut() {
            m.input = arg_h;
            m.start = 0;
            m.end = 0;
            m.groups = [None; 10];
            m.last_paren = None;
        }
        return JsValue::from_bool(true).to_bits();
    }
    match crate::builtins::regexp_test(vm, re_val, &[arg_val]) {
        Ok(v) => v.to_bits(),
        Err(err) => {
            record_error(ctx, err);
            fallback
        }
    }
}

/// Direct `RegExp.prototype.exec(str)` trampoline; returns `TAG_EMPTY` on guard miss or error.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_regexp_exec(ctx: *mut JitContext, re_bits: u64, arg_bits: u64) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_regexp_exec");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let re_val = JsValue::from_bits(re_bits);
    let arg_val = JsValue::from_bits(arg_bits);
    let (Some(re_h), Some(arg_h)) = (re_val.as_handle(), arg_val.as_handle()) else {
        return fallback;
    };
    if re_h.kind() != HeapKind::RegExp || arg_h.kind() != HeapKind::String {
        return fallback;
    }
    let (old_fm_ptr, old_fm_len) = unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
    let did_gc = vm.heap.should_collect();
    if !did_gc {
        let fast_hit = if let Some(re) = vm.heap.regexp(re_h)
            && !re.global
            && !re.sticky
            && !re.flags.contains('d')
            && re.info.groups.is_none()
            && let Some(Ok(regex)) = re.shared.compiled.get()
        {
            let regex_ptr = std::ptr::from_ref(regex.as_ref()) as usize;
            if let Some(hit) = vm.lookup_last_regexp_hit_entry(regex_ptr, arg_h, 0) {
                if !hit.matched {
                    return JsValue::null().to_bits();
                }
                if hit.has_spans
                    && hit.spans_len > 0
                    && let Some(s) = vm.heap.string_as_flat_str(arg_h).filter(|st| st.is_ascii())
                    && let Some((m0_start, _m0_end)) = hit.spans[0]
                {
                    let input_byte_len = s.len();
                    let spans_len = hit.spans_len as usize;
                    let spans = hit.spans;
                    let mut bufs = [[0u8; crate::heap::INLINE_STR_MAX_BYTES]; 8];
                    let mut all_valid = true;
                    for i in 0..spans_len {
                        if let Some((start, end)) = spans[i] {
                            if end > input_byte_len || start > end {
                                all_valid = false;
                                break;
                            }
                            if !(start == 0 && end == input_byte_len) {
                                let len = end - start;
                                if len <= crate::heap::INLINE_STR_MAX_BYTES {
                                    bufs[i][..len].copy_from_slice(&s.as_bytes()[start..end]);
                                }
                            }
                        }
                    }
                    if all_valid {
                        let needs_lazy_match =
                            !vm.cur_realm.last_regexp_match.as_ref().is_some_and(|m| {
                                m.pending_regex.as_ref().is_some_and(|(r, sb)| {
                                    *sb == 0 && std::ptr::from_ref(r.as_ref()) as usize == regex_ptr
                                })
                            });
                        let regex_arc = if needs_lazy_match {
                            Some(std::sync::Arc::clone(regex))
                        } else {
                            None
                        };
                        Some((m0_start, input_byte_len, spans_len, spans, bufs, regex_arc))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some((m0_start, input_byte_len, spans_len, spans, bufs, regex_arc)) = fast_hit {
            let mut items = vm.heap.take_reusable_array_vec(spans_len);
            let mut ok = true;
            for i in 0..spans_len {
                let val = match spans[i] {
                    None => JsValue::undefined(),
                    Some((start, end)) => {
                        if start == 0 && end == input_byte_len {
                            arg_val
                        } else {
                            let len = end - start;
                            if len == 1 {
                                match vm.get_or_alloc_ascii_char(bufs[i][0]) {
                                    Ok(v) => v,
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else if len <= crate::heap::INLINE_STR_MAX_BYTES {
                                match vm.heap.alloc_inline_ascii(&bufs[i][..len]) {
                                    Ok(h) => JsValue::from_handle(h),
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            } else {
                                match vm.heap.alloc_sliced_string(arg_h, start, end) {
                                    Ok(h) => JsValue::from_handle(h),
                                    Err(_) => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                };
                items.push(val);
            }
            if ok && let Ok(arr_h) = vm.heap.alloc_array(items) {
                vm.set_regexp_match(
                    arr_h,
                    u32::try_from(m0_start).unwrap_or(u32::MAX),
                    arg_val,
                    JsValue::undefined(),
                );
                if let Some(re_arc) = regex_arc {
                    vm.record_regexp_match_lazy(arg_h, re_arc, 0);
                } else if let Some(m) = vm.cur_realm.last_regexp_match.as_mut() {
                    m.input = arg_h;
                }
                let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                    let inline_slots_ptr = vm.heap.inline_slots_raw();
                    let slot_gen_ptr = vm.heap.slot_gen_raw();
                    let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
                    let rs_cap = vm.reg_stack.len();
                    unsafe {
                        (*ctx).fast_meta_ptr = fm_ptr;
                        (*ctx).fast_meta_len = fm_len;
                        (*ctx).inline_slots_ptr = inline_slots_ptr;
                        (*ctx).slot_gen_ptr = slot_gen_ptr;
                        (*ctx).reg_stack_base_ptr = rs_base;
                        (*ctx).reg_stack_cap = rs_cap;
                        let base = (*ctx).reg_base;
                        if base <= rs_cap {
                            (*ctx).regs_ptr = rs_base.add(base);
                        }
                    }
                }
                return JsValue::from_handle(arr_h).to_bits();
            }
        }
    }
    let res = if did_gc {
        vm.with_temp_roots(&[re_val, arg_val], |vm| {
            vm.gc_safepoint()?;
            crate::builtins::regexp_exec(vm, re_val, &[arg_val])
        })
    } else {
        crate::builtins::regexp_exec(vm, re_val, &[arg_val])
    };
    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
    if did_gc || fm_ptr != old_fm_ptr || fm_len != old_fm_len {
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let rs_cap = vm.reg_stack.len();
        unsafe {
            (*ctx).fast_meta_ptr = fm_ptr;
            (*ctx).fast_meta_len = fm_len;
            (*ctx).inline_slots_ptr = inline_slots_ptr;
            (*ctx).slot_gen_ptr = slot_gen_ptr;
            (*ctx).reg_stack_base_ptr = rs_base;
            (*ctx).reg_stack_cap = rs_cap;
            let base = (*ctx).reg_base;
            if base <= rs_cap {
                (*ctx).regs_ptr = rs_base.add(base);
            }
        }
    }
    match res {
        Ok(v) => v.to_bits(),
        Err(err) => {
            record_error(ctx, err);
            fallback
        }
    }
}

/// Direct `String.prototype.replace(search, repl)` trampoline; returns `TAG_EMPTY` on guard miss,
/// custom `Symbol.replace`, or error so the caller falls back to `jit_call`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_string_replace(
    ctx: *mut JitContext,
    str_bits: u64,
    search_bits: u64,
    repl_bits: u64,
) -> u64 {
    let fallback = crate::value::JsValue::empty().to_bits();
    if ctx.is_null() {
        return fallback;
    }
    record_rt_call_ctx(ctx, "jit_string_replace");
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return fallback;
    }
    let vm = unsafe { &mut *vm_ptr };
    let str_val = JsValue::from_bits(str_bits);
    let search_val = JsValue::from_bits(search_bits);
    let repl_val = JsValue::from_bits(repl_bits);
    let (Some(str_h), Some(search_h), Some(repl_h)) = (
        str_val.as_handle(),
        search_val.as_handle(),
        repl_val.as_handle(),
    ) else {
        return fallback;
    };
    if str_h.kind() != HeapKind::String
        || repl_h.kind() != HeapKind::String
        || !matches!(search_h.kind(), HeapKind::RegExp | HeapKind::String)
    {
        return fallback;
    }
    if search_h.kind() == HeapKind::String {
        if !vm.heap.should_collect() {
            let inline_out = match crate::builtins::string::replace_literal_inline(
                &vm.heap, str_h, search_h, repl_h,
            ) {
                Some(crate::builtins::string::LiteralReplace::Unchanged) => return str_bits,
                Some(crate::builtins::string::LiteralReplace::Inline(buf, len, is_ascii)) => {
                    Some((buf, len, is_ascii))
                }
                None => None,
            };
            if let Some((buf, new_len, is_ascii)) = inline_out {
                let (old_fm_ptr, old_fm_len) =
                    unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                let alloc_res = if is_ascii {
                    vm.heap.alloc_inline_ascii(&buf[..new_len])
                } else if let Ok(out_str) = std::str::from_utf8(&buf[..new_len]) {
                    vm.heap.alloc_str(out_str)
                } else {
                    Err(EcmaError::OutOfMemory)
                };
                if let Ok(out_h) = alloc_res {
                    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                    if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                        let inline_slots_ptr = vm.heap.inline_slots_raw();
                        let slot_gen_ptr = vm.heap.slot_gen_raw();
                        unsafe {
                            (*ctx).fast_meta_ptr = fm_ptr;
                            (*ctx).fast_meta_len = fm_len;
                            (*ctx).inline_slots_ptr = inline_slots_ptr;
                            (*ctx).slot_gen_ptr = slot_gen_ptr;
                        }
                    }
                    return JsValue::from_handle(out_h).to_bits();
                }
            }
        }
    } else {
        // A modified regex can run user code, which the fallback would run a second time.
        if crate::builtins::regexp_fast::unmodified(vm, search_val).is_none() {
            return fallback;
        }
        if !vm.heap.should_collect()
            && let Some(re) = vm.heap.regexp(search_h)
            && !re.global
            && !re.sticky
            && let Some(Ok(regex)) = re.shared.compiled.get()
        {
            let regex_ptr = std::ptr::from_ref(regex.as_ref()) as usize;
            if let Some(hit) = vm.lookup_last_regexp_hit_entry(regex_ptr, str_h, 0) {
                if !hit.matched {
                    return str_bits;
                }
                if hit.has_spans
                    && hit.spans_len > 0
                    && let (Some(s), Some(rep)) = (
                        vm.heap.string_as_flat_str(str_h),
                        vm.heap.string_as_flat_str(repl_h),
                    )
                    && s.is_ascii()
                    && rep.is_ascii()
                    && let Some((m0_start, m0_end)) = hit.spans[0]
                {
                    let s_bytes = s.as_bytes();
                    let r_bytes = rep.as_bytes();
                    if m0_start <= m0_end && m0_end <= s_bytes.len() {
                        let mut buf = [0u8; crate::heap::INLINE_STR_MAX_BYTES];
                        let mut out_len = 0usize;
                        let mut ok = m0_start <= buf.len();
                        if ok {
                            buf[..m0_start].copy_from_slice(&s_bytes[..m0_start]);
                            out_len = m0_start;
                        }
                        let mut ri = 0usize;
                        while ok && ri < r_bytes.len() {
                            let b = r_bytes[ri];
                            if b == b'$' {
                                if ri + 1 >= r_bytes.len() {
                                    ok = false;
                                    break;
                                }
                                let d = r_bytes[ri + 1];
                                if (b'1'..=b'9').contains(&d)
                                    && (ri + 2 >= r_bytes.len()
                                        || !r_bytes[ri + 2].is_ascii_digit())
                                {
                                    let idx = (d - b'0') as usize;
                                    if idx >= hit.spans_len as usize {
                                        // `$n` past the last group stays literal text.
                                        ok = false;
                                    } else if let Some((sp_s, sp_e)) = hit.spans[idx] {
                                        if sp_s <= sp_e && sp_e <= s_bytes.len() {
                                            let len = sp_e - sp_s;
                                            if out_len + len <= buf.len() {
                                                buf[out_len..out_len + len]
                                                    .copy_from_slice(&s_bytes[sp_s..sp_e]);
                                                out_len += len;
                                            } else {
                                                ok = false;
                                            }
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    ri += 2;
                                } else {
                                    ok = false;
                                }
                            } else if out_len < buf.len() {
                                buf[out_len] = b;
                                out_len += 1;
                                ri += 1;
                            } else {
                                ok = false;
                            }
                        }
                        let tail_len = s_bytes.len() - m0_end;
                        if ok && out_len + tail_len <= buf.len() {
                            buf[out_len..out_len + tail_len].copy_from_slice(&s_bytes[m0_end..]);
                            out_len += tail_len;
                            {
                                let (old_fm_ptr, old_fm_len) =
                                    unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
                                if let Ok(out_h) = vm.heap.alloc_inline_ascii(&buf[..out_len]) {
                                    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
                                    if fm_ptr != old_fm_ptr || fm_len != old_fm_len {
                                        let inline_slots_ptr = vm.heap.inline_slots_raw();
                                        let slot_gen_ptr = vm.heap.slot_gen_raw();
                                        unsafe {
                                            (*ctx).fast_meta_ptr = fm_ptr;
                                            (*ctx).fast_meta_len = fm_len;
                                            (*ctx).inline_slots_ptr = inline_slots_ptr;
                                            (*ctx).slot_gen_ptr = slot_gen_ptr;
                                        }
                                    }
                                    return JsValue::from_handle(out_h).to_bits();
                                }
                            }
                        }
                    }
                }
            }
        }
        if crate::builtins::lookup_symbol_replace(vm, search_val).is_some() {
            return fallback;
        }
    }
    let (old_fm_ptr, old_fm_len) = unsafe { ((*ctx).fast_meta_ptr, (*ctx).fast_meta_len) };
    let did_gc = vm.heap.should_collect();
    let res = if did_gc {
        vm.with_temp_roots(&[str_val, search_val, repl_val], |vm| {
            vm.gc_safepoint()?;
            crate::builtins::str_replace_plain(vm, str_val, search_val, repl_val)
        })
    } else {
        crate::builtins::str_replace_plain(vm, str_val, search_val, repl_val)
    };
    let (fm_ptr, fm_len) = vm.heap.fast_meta_raw();
    if did_gc || fm_ptr != old_fm_ptr || fm_len != old_fm_len {
        let inline_slots_ptr = vm.heap.inline_slots_raw();
        let slot_gen_ptr = vm.heap.slot_gen_raw();
        let rs_base = vm.reg_stack.as_mut_ptr().cast::<u64>();
        let rs_cap = vm.reg_stack.len();
        unsafe {
            (*ctx).fast_meta_ptr = fm_ptr;
            (*ctx).fast_meta_len = fm_len;
            (*ctx).inline_slots_ptr = inline_slots_ptr;
            (*ctx).slot_gen_ptr = slot_gen_ptr;
            (*ctx).reg_stack_base_ptr = rs_base;
            (*ctx).reg_stack_cap = rs_cap;
            let base = (*ctx).reg_base;
            if base <= rs_cap {
                (*ctx).regs_ptr = rs_base.add(base);
            }
        }
    }
    match res {
        Ok(v) => v.to_bits(),
        Err(err) => {
            record_error(ctx, err);
            fallback
        }
    }
}

/// Exact ECMAScript `ToInt32` conversion with wraparound modulo `2^32`.
pub extern "C" fn jit_to_int32(x: f64) -> i32 {
    crate::vm::f64_to_i32(x)
}

/// Single-op trampoline status: instruction succeeded and control falls through to `pc + 1`.
pub const SINGLE_OP_OK: i32 = 0;

/// Single-op trampoline status: control jumped or a `try_stack` handler caught an exception;
/// caller must bail out to `ctx.resume_pc`.
pub const SINGLE_OP_BAILOUT: i32 = 1;

/// Single-op trampoline status: uncaught error recorded in `ctx.pending_error`.
pub const SINGLE_OP_ERROR: i32 = 2;

/// Single-op trampoline status: instruction returned a value, written to `ctx.out_bits`.
pub const SINGLE_OP_RETURN: i32 = 3;

fn classify_no_direct_target(vm: &Vm, pid: u32, callee: JsValue, argc: usize) -> &'static str {
    let entry = vm.jit_table.get(pid as usize).and_then(Option::as_ref);
    let target_null = vm
        .jit_direct_targets
        .get(pid as usize)
        .is_none_or(|t| t.fn_ptr.is_null());
    if let Some(e) = entry {
        if e.eviction_count > 0 && e.compiled.is_none() {
            return "evicted";
        }
        if e.compiled.is_none() && !e.disabled {
            return "not_installed";
        }
    } else {
        return "not_installed";
    }
    if let Some(proto) = vm.protos.get(pid as usize) {
        if proto.code.len() > 512 || proto.reg_count > 64 {
            return "too_large";
        }
        if argc != usize::from(proto.param_count)
            && (proto.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) == 0
        {
            return "arg_count";
        }
        if proto.is_async || proto.is_generator || proto.is_strict {
            return "other";
        }
    }
    if target_null
        && let Some(e) = entry
        && !e.disabled
        && e.compiled.is_some()
        && e.tier == crate::vm::JitCodeTier::Baseline
    {
        return "baseline_only";
    }
    if callee
        .as_handle()
        .and_then(|h| vm.heap.func(h))
        .and_then(|f| f.context())
        .is_some()
    {
        return "closure_env";
    }
    "other"
}

#[inline]
fn single_op_reg(vm: &Vm, frame_idx: usize, reg: u16) -> JsValue {
    vm.frames
        .get(frame_idx)
        .and_then(|f| {
            vm.reg_stack
                .get(f.reg_base.saturating_add(usize::from(reg)))
        })
        .copied()
        .unwrap_or_else(JsValue::undefined)
}

#[inline]
fn js_value_type_name(val: JsValue) -> &'static str {
    if val.as_int().is_some() {
        "int"
    } else if val.is_number() {
        "f64"
    } else if val.as_bool().is_some() {
        "bool"
    } else if val.is_undefined() {
        "undef"
    } else if val.is_null() {
        "null"
    } else if let Some(h) = val.as_handle() {
        match h.kind() {
            HeapKind::String => "str",
            HeapKind::Object => "obj",
            HeapKind::Array => "arr",
            HeapKind::Function | HeapKind::NativeFn => "fn",
            HeapKind::Symbol => "sym",
            HeapKind::BigInt => "bigint",
            _ => "other",
        }
    } else {
        "other"
    }
}

fn classify_single_op(
    vm: &Vm,
    frame_idx: usize,
    op: crate::bytecode::OpCode,
) -> (&'static str, Option<String>) {
    use crate::bytecode::OpCode;
    match op {
        OpCode::EqEq { a, b, .. } => {
            let ta = js_value_type_name(single_op_reg(vm, frame_idx, a));
            let tb = js_value_type_name(single_op_reg(vm, frame_idx, b));
            ("EqEq", Some(format!("EqEq({ta},{tb})")))
        }
        OpCode::BangEq { a, b, .. } => {
            let ta = js_value_type_name(single_op_reg(vm, frame_idx, a));
            let tb = js_value_type_name(single_op_reg(vm, frame_idx, b));
            ("BangEq", Some(format!("BangEq({ta},{tb})")))
        }
        OpCode::AddInt { a, b, .. } => {
            let ta = js_value_type_name(single_op_reg(vm, frame_idx, a));
            let tb = js_value_type_name(single_op_reg(vm, frame_idx, b));
            ("AddInt", Some(format!("AddInt({ta},{tb})")))
        }
        OpCode::Add { a, b, .. } => {
            let ta = js_value_type_name(single_op_reg(vm, frame_idx, a));
            let tb = js_value_type_name(single_op_reg(vm, frame_idx, b));
            ("Add", Some(format!("Add({ta},{tb})")))
        }
        OpCode::In { a, b, .. } => {
            let ta = js_value_type_name(single_op_reg(vm, frame_idx, a));
            let tb = js_value_type_name(single_op_reg(vm, frame_idx, b));
            ("In", Some(format!("In({ta},{tb})")))
        }
        OpCode::Pos { src, .. } => {
            let t = js_value_type_name(single_op_reg(vm, frame_idx, src));
            ("Pos", Some(format!("Pos({t})")))
        }
        OpCode::Not { src, .. } => {
            let t = js_value_type_name(single_op_reg(vm, frame_idx, src));
            ("Not", Some(format!("Not({t})")))
        }
        OpCode::Neg { src, .. } => {
            let t = js_value_type_name(single_op_reg(vm, frame_idx, src));
            ("Neg", Some(format!("Neg({t})")))
        }
        OpCode::JumpIfUndef { val, .. } => {
            let t = js_value_type_name(single_op_reg(vm, frame_idx, val));
            ("JumpIfUndef", Some(format!("JumpIfUndef({t})")))
        }
        OpCode::JumpIfNullish { val, .. } => {
            let t = js_value_type_name(single_op_reg(vm, frame_idx, val));
            ("JumpIfNullish", Some(format!("JumpIfNullish({t})")))
        }
        OpCode::MakeClosure { .. } => ("MakeClosure", None),
        OpCode::PushContext { .. } => ("PushContext", None),
        OpCode::PopContext => ("PopContext", None),
        OpCode::ForInHasKey { .. } => ("ForInHasKey", None),
        OpCode::PushTry { .. } => ("PushTry", None),
        OpCode::PopTry => ("PopTry", None),
        OpCode::EndFinally { .. } => ("EndFinally", None),
        OpCode::New { .. } => ("New", None),
        OpCode::GetPrivate { .. } => ("GetPrivate", None),
        OpCode::GetSuperPropIc { .. } => ("GetSuperPropIc", None),
        _ => ("other", None),
    }
}
/// Executes a single bytecode instruction at `pc` via `Vm::exec_one`.
///
/// `ctx.regs_ptr` aliases `vm.reg_stack[reg_base..reg_base+reg_count]`, so no register copying is needed.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_exec_single_op(ctx: *mut JitContext, pc: u32) -> i32 {
    if ctx.is_null() {
        return SINGLE_OP_ERROR;
    }
    record_rt_call_ctx(ctx, "jit_exec_single_op");
    // SAFETY: Caller guarantees `ctx` is valid and exclusively accessed for this trampoline call.
    let saved_fuel = unsafe { (*ctx).fuel };
    with_ctx_vm_rooted(ctx, SINGLE_OP_ERROR, |vm, frame_idx, proto_id| {
        if vm.needs_gc_safepoint() {
            vm.gc_safepoint()?;
        }
        let Some(op) = vm
            .protos
            .get(proto_id as usize)
            .and_then(|p| p.code.get(pc as usize))
            .copied()
        else {
            return Ok(SINGLE_OP_OK);
        };
        let next_pc = pc as usize + 1;
        // A direct callee has no `frame_idx`: its `FRAME_JIT` record is the top frame.
        let frame_idx = active_frame(vm, frame_idx);
        if let Some(frame) = vm.frames.get_mut(frame_idx) {
            debug_assert_eq!(
                frame.reg_count,
                vm.protos
                    .get(frame.proto_id as usize)
                    .map_or(frame.reg_count, |p| p.reg_count as usize),
                "FRAME_JIT reg_count mismatch for proto_id={}",
                frame.proto_id
            );
            frame.ip = next_pc;
        }
        if vm.jit_stats_enabled {
            vm.record_jit_unsupported_op(proto_id, op);
            let (op_name, typed) = classify_single_op(vm, frame_idx, op);
            vm.record_jit_single_op(op_name, typed);
        }
        if matches!(
            op,
            crate::bytecode::OpCode::SuperCall { .. }
                | crate::bytecode::OpCode::SuperCallSpread { .. }
                | crate::bytecode::OpCode::SuperCallForward { .. }
        ) {
            vm.stats.jit_slow_super_call += 1;
            vm.stats.jit_exit_construct_slow += 1;
        }
        let needs_try_sync = matches!(
            op,
            crate::bytecode::OpCode::Throw { .. } | crate::bytecode::OpCode::ThrowTypeError { .. }
        ) || (matches!(op, crate::bytecode::OpCode::EndFinally { .. })
            && vm
                .frames
                .extras(frame_idx)
                .is_some_and(|e| !e.pending_throws.is_empty()));
        if needs_try_sync
            && vm
                .protos
                .get(proto_id as usize)
                .is_some_and(|p| p.can_omit_jit_try())
        {
            vm.sync_omitted_try_stack(frame_idx, proto_id, pc);
        }
        vm.fuel = saved_fuel;
        let prev_reentry = vm.set_jit_reentry_caller("exec_single_op");
        let exec_res = vm.exec_one(frame_idx, proto_id, op);
        vm.restore_jit_reentry_caller(prev_reentry);
        let (updated_ctx_bits, updated_this_bits) = vm.frames.get(frame_idx).map_or_else(
            // SAFETY: `ctx` remains valid after `exec_one` returns.
            || (0, unsafe { (*ctx).this_bits }),
            |f| {
                (
                    f.context().map_or(0, |h| JsValue::from_handle(h).to_bits()),
                    f.this_val.to_bits(),
                )
            },
        );
        // SAFETY: `ctx` remains valid after `exec_one` returns; sync remaining fuel, context, and `this` back.
        unsafe {
            (*ctx).fuel = vm.fuel;
            (*ctx).context_bits = updated_ctx_bits;
            (*ctx).this_bits = updated_this_bits;
        }
        match exec_res {
            Ok(None) => {
                let new_ip = vm.frames.get(frame_idx).map_or(next_pc, |f| f.ip);
                if new_ip != next_pc {
                    // SAFETY: `ctx` remains valid; report new interpreter resume PC.
                    unsafe {
                        (*ctx).resume_pc = new_ip as u32;
                    }
                    Ok(SINGLE_OP_BAILOUT)
                } else {
                    Ok(SINGLE_OP_OK)
                }
            }
            Ok(Some(crate::vm::FrameExit::Return(val))) => {
                // SAFETY: `ctx` remains valid; write return value directly so side-effecting
                // return ops (e.g. `EndFinally`) are never re-executed in the interpreter.
                unsafe {
                    (*ctx).out_bits = val.to_bits();
                }
                Ok(SINGLE_OP_RETURN)
            }
            Ok(Some(_)) => {
                // SAFETY: `ctx` remains valid; re-execute at `pc` in the interpreter frame loop
                // so `Yield`/`Await` exits propagate cleanly.
                unsafe {
                    (*ctx).resume_pc = pc;
                }
                Ok(SINGLE_OP_BAILOUT)
            }
            Err(err) => {
                let omit_try_ops = vm
                    .jit_table
                    .get(proto_id as usize)
                    .and_then(Option::as_ref)
                    .and_then(|e| e.compiled.as_ref())
                    .is_some_and(|c| c.omit_try_ops());
                if omit_try_ops
                    || (vm
                        .frames
                        .extras(frame_idx)
                        .is_none_or(|e| e.try_stack.is_empty())
                        && vm
                            .protos
                            .get(proto_id as usize)
                            .is_some_and(|p| p.can_omit_jit_try()))
                {
                    vm.sync_omitted_try_stack(frame_idx, proto_id, pc);
                }
                match vm.handle_exception(frame_idx, &err) {
                    Ok(true) => {
                        let catch_ip = vm.frames.get(frame_idx).map_or(next_pc, |f| f.ip);
                        // SAFETY: `ctx` remains valid; report exception handler resume PC.
                        unsafe {
                            (*ctx).resume_pc = catch_ip as u32;
                        }
                        Ok(SINGLE_OP_BAILOUT)
                    }
                    Ok(false) => {
                        // SAFETY: `ctx` remains valid; record throwing PC so `handle_jit_error`
                        // does not overwrite the captured frame PC with 0.
                        unsafe {
                            (*ctx).resume_pc = pc;
                        }
                        Err(err)
                    }
                    Err(handler_err) => {
                        // SAFETY: `ctx` remains valid; record throwing PC so `handle_jit_error`
                        // does not overwrite the captured frame PC with 0.
                        unsafe {
                            (*ctx).resume_pc = pc;
                        }
                        Err(handler_err)
                    }
                }
            }
        }
    })
}

/// Executes a `CompiledNativeFn` referenced by raw pointer without cloning its `Arc`.
///
/// Extracts any inlined deopt outer resume PC (and inlined frame proto IDs for errors)
/// before returning so callers can clear `Vm::jit_retired_code` immediately in
/// `end_jit_entry` once `jit_ctx_depth` reaches zero.
///
/// # Contract
/// Callers must guarantee `compiled_ptr` remains alive for the full duration of this
/// call (including re-entrant execution inside `execute_raw`). This holds while
/// `Vm::jit_ctx_depth > 0` because every site that replaces or drops a
/// `CompiledNativeFn` pushes the old `Arc` into `Vm::jit_retired_code`.
pub(crate) type ExecCompiledRawResult = (crate::jit::JitOutcome, u32, u32, Option<Vec<(u32, u32)>>);

#[inline(always)]
pub(crate) fn exec_compiled_raw(
    compiled_ptr: *const crate::jit::CompiledNativeFn,
    ctx: *mut JitContext,
) -> ExecCompiledRawResult {
    // SAFETY: Caller guarantees `compiled_ptr` stays alive via `Vm::jit_retired_code`
    // while `Vm::jit_ctx_depth > 0` across `execute_raw` and the deopt lookup below.
    let prev_compiled = if ctx.is_null() {
        std::ptr::null()
    } else {
        unsafe { std::mem::replace(&mut (*ctx).active_compiled, compiled_ptr) }
    };
    let outcome = unsafe { (*compiled_ptr).execute_raw(ctx) };
    if !ctx.is_null() {
        // SAFETY: `ctx` remains valid after `execute_raw` returns.
        unsafe {
            (*ctx).active_compiled = prev_compiled;
        }
    }
    let (effective_pc, check_pc, inlined_protos) = match outcome {
        crate::jit::JitOutcome::Error { resume_pc }
        | crate::jit::JitOutcome::Bailout { resume_pc } => {
            let deopt_site_id = if ctx.is_null() {
                u32::MAX
            } else {
                // SAFETY: `ctx` points to `Vm::jit_ctx` and no `&mut JitContext` exists
                // after `execute_raw` returns; reset to `u32::MAX` so a child
                // deopt site ID never leaks into the caller's subsequent exit.
                unsafe { std::mem::replace(&mut (*ctx).deopt_site_id, u32::MAX) }
            };
            // SAFETY: Same lifetime guarantee as `execute_raw` above.
            let deopt_sites = unsafe { (*compiled_ptr).deopt_sites() };
            if deopt_site_id != u32::MAX
                && let Some(site) = deopt_sites.get(deopt_site_id as usize)
            {
                let outer_pc = site.frames.first().map_or(resume_pc, |f| f.resume_pc);
                let chk_pc = site.check_pc.unwrap_or(outer_pc);
                let inlined = if matches!(outcome, crate::jit::JitOutcome::Error { .. })
                    && site.frames.len() > 1
                {
                    Some(
                        site.frames[1..]
                            .iter()
                            .map(|df| (df.proto_id, df.resume_pc))
                            .collect(),
                    )
                } else {
                    None
                };
                (outer_pc, chk_pc, inlined)
            } else {
                (resume_pc, resume_pc, None)
            }
        }
        crate::jit::JitOutcome::Value(_) | crate::jit::JitOutcome::FuelExhausted { .. } => {
            (0, 0, None)
        }
    };
    (outcome, effective_pc, check_pc, inlined_protos)
}
fn format_i32_stack(n: i32, buf: &mut [u8; 12]) -> &[u8] {
    let mut i = buf.len();
    let neg = n < 0;
    let mut v = n.unsigned_abs();
    if v == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while v > 0 {
            i -= 1;
            buf[i] = b'0' + (v % 10) as u8;
            v /= 10;
        }
        if neg {
            i -= 1;
            buf[i] = b'-';
        }
    }
    &buf[i..]
}

fn object_has_no_indexed_props(vm: &Vm, obj_h: Handle) -> bool {
    let Some(crate::heap::CellRef::Object(o)) = vm.heap.cell(obj_h) else {
        return false;
    };
    if let Some(dict) = o.dict() {
        dict.iter().all(|(k, v, _)| {
            v.is_empty() || crate::atom::parse_array_index(vm.shapes.key_name(k).as_ref()).is_none()
        })
    } else {
        vm.shapes
            .keys(o.shape())
            .iter()
            .all(|k| crate::atom::parse_array_index(vm.shapes.key_name(*k).as_ref()).is_none())
    }
}

fn array_species_ok_inner(vm: &Vm, arr_bits: u64) -> bool {
    let Some(h) = JsValue::from_bits(arr_bits).as_handle() else {
        return false;
    };
    if h.kind() != HeapKind::Array
        || (!vm.array_props.is_empty() && vm.array_props.contains_key(&h))
    {
        return false;
    }
    let Some(proto_h) = vm.array_proto() else {
        return false;
    };
    if crate::builtins::get_proto_handle(vm, h) != Some(proto_h) {
        return false;
    }
    let obj_proto_h = vm.cur_realm.object_proto;
    let Some(crate::heap::CellRef::Object(po)) = vm.heap.cell(proto_h) else {
        return false;
    };
    let ap_shape = po.shape();
    let op_shape = match obj_proto_h.and_then(|oh| vm.heap.cell(oh)) {
        Some(crate::heap::CellRef::Object(oo)) => oo.shape(),
        Some(_) => return false,
        None => crate::shape::ShapeId::ROOT,
    };
    let cell_ver = vm.array_species_cell.version();
    let mut cache = vm.array_species_cache.get();
    if cache.valid
        && cache.realm_id == vm.current_realm
        && cache.cell_version == cell_ver
        && cache.array_proto == Some(proto_h)
        && cache.object_proto == obj_proto_h
        && cache.array_proto_shape == ap_shape
        && cache.object_proto_shape == op_shape
    {
        let cur_bag_shape = cache
            .ctor_bag
            .and_then(|bh| vm.heap.cell(bh))
            .and_then(|c| match c {
                crate::heap::CellRef::Object(bo) => Some(bo.shape()),
                _ => None,
            })
            .unwrap_or(crate::shape::ShapeId::ROOT);
        if cur_bag_shape == cache.ctor_bag_shape {
            return cache.ok;
        }
    }
    if !object_has_no_indexed_props(vm, proto_h) {
        cache.valid = true;
        cache.realm_id = vm.current_realm;
        cache.cell_version = cell_ver;
        cache.array_proto = Some(proto_h);
        cache.object_proto = obj_proto_h;
        cache.array_proto_shape = ap_shape;
        cache.object_proto_shape = op_shape;
        cache.ok = false;
        vm.array_species_cache.set(cache);
        return false;
    }
    if let Some(oh) = obj_proto_h
        && !object_has_no_indexed_props(vm, oh)
    {
        cache.valid = true;
        cache.realm_id = vm.current_realm;
        cache.cell_version = cell_ver;
        cache.array_proto = Some(proto_h);
        cache.object_proto = obj_proto_h;
        cache.array_proto_shape = ap_shape;
        cache.object_proto_shape = op_shape;
        cache.ok = false;
        vm.array_species_cache.set(cache);
        return false;
    }
    let Some(&default_ctor) = vm.cur_realm.globals.get("Array") else {
        return false;
    };
    let Some(default_ctor_h) = default_ctor.as_handle() else {
        return false;
    };
    let ctor_key = vm.shapes.atoms.lookup_key("constructor");
    let ctor_val = match vm.own_property_of_handle(proto_h, "constructor", ctor_key) {
        crate::vm::OwnPropLookup::Data { value, .. } => value,
        _ => {
            cache.valid = true;
            cache.realm_id = vm.current_realm;
            cache.cell_version = cell_ver;
            cache.array_proto = Some(proto_h);
            cache.object_proto = obj_proto_h;
            cache.array_proto_shape = ap_shape;
            cache.object_proto_shape = op_shape;
            cache.ok = false;
            vm.array_species_cache.set(cache);
            return false;
        }
    };
    let ctor_h = ctor_val.as_handle();
    if cache.orig_ctor.is_none()
        && ctor_h == Some(default_ctor_h)
        && default_ctor_h.kind() == HeapKind::NativeFn
    {
        cache.orig_ctor = Some(default_ctor_h);
    }
    let expected_ctor = cache.orig_ctor.unwrap_or(default_ctor_h);
    let mut ok = ctor_h == Some(expected_ctor);
    let mut ctor_bag = None;
    let mut ctor_bag_shape = crate::shape::ShapeId::ROOT;
    if ok
        && let Some(nid) = vm.heap.native_fn(expected_ctor)
        && let Some(&bag) = vm.native_props.get(&nid.0)
    {
        ctor_bag = Some(bag);
        if let Some(crate::heap::CellRef::Object(bo)) = vm.heap.cell(bag) {
            ctor_bag_shape = bo.shape();
        }
        if let Some(species_pk) = vm.wk.symbol_species {
            let species_name = vm.shapes.key_name(species_pk);
            ok = match vm.own_property_of_handle(bag, species_name.as_ref(), Some(species_pk)) {
                crate::vm::OwnPropLookup::Absent => true,
                crate::vm::OwnPropLookup::Accessor {
                    getter: Some(g), ..
                } => {
                    if let Some(gh) = g.as_handle()
                        && gh.kind() == HeapKind::NativeFn
                    {
                        if cache.orig_species_getter.is_none() {
                            cache.orig_species_getter = Some(gh);
                        }
                        cache.orig_species_getter == Some(gh)
                    } else {
                        false
                    }
                }
                _ => false,
            };
        }
    }
    cache.valid = true;
    cache.realm_id = vm.current_realm;
    cache.cell_version = cell_ver;
    cache.array_proto = Some(proto_h);
    cache.object_proto = obj_proto_h;
    cache.array_proto_shape = ap_shape;
    cache.object_proto_shape = op_shape;
    cache.ctor_bag = ctor_bag;
    cache.ctor_bag_shape = ctor_bag_shape;
    cache.ok = ok;
    vm.array_species_cache.set(cache);
    ok
}

/// Fast path + full spec fallback for `Map.prototype.get(key)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_map_get(ctx: *mut JitContext, map_bits: u64, key_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_map_get");
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            let map_val = JsValue::from_bits(map_bits);
            let key = JsValue::from_bits(key_bits);
            if let Some(h) = map_val.as_handle()
                && h.kind() == HeapKind::Map
            {
                if let Some(i) = key.as_int() {
                    if let Some(m) = vm.heap.map(h) {
                        return m
                            .get_by_number(f64::from(i))
                            .unwrap_or_else(JsValue::undefined)
                            .to_bits();
                    }
                } else if let Some(n) = key.as_number() {
                    if let Some(m) = vm.heap.map(h) {
                        return m
                            .get_by_number(n)
                            .unwrap_or_else(JsValue::undefined)
                            .to_bits();
                    }
                } else if let Some(kh) = key.as_handle() {
                    match kh.kind() {
                        HeapKind::String => {
                            if !vm.heap.string_is_rope(kh) {
                                let hash = vm.heap.string_hash_mut(kh);
                                if let Some(s) = vm.heap.string_as_flat_str(kh)
                                    && let Some(m) = vm.heap.map(h)
                                {
                                    return m
                                        .get_by_str_with_hash(hash, s)
                                        .unwrap_or_else(JsValue::undefined)
                                        .to_bits();
                                }
                            }
                        }
                        HeapKind::BigInt => {}
                        _ => {
                            if let Some(m) = vm.heap.map(h) {
                                return m
                                    .get_by_bits(key_bits)
                                    .unwrap_or_else(JsValue::undefined)
                                    .to_bits();
                            }
                        }
                    }
                } else if let Some(m) = vm.heap.map(h) {
                    return m
                        .get_by_bits(key_bits)
                        .unwrap_or_else(JsValue::undefined)
                        .to_bits();
                }
            }
        }
    }
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let map_val = JsValue::from_bits(map_bits);
        let key = JsValue::from_bits(key_bits);
        if let Some(h) = map_val.as_handle()
            && h.kind() == HeapKind::Map
        {
            if let Some(kh) = key.as_handle().filter(|kh| kh.kind() == HeapKind::String) {
                let _ = vm.heap.flatten_string(kh);
            }
            let lookup = crate::heap::CollectionKeyRef::from_value(&vm.heap, key);
            if let Some(m) = vm.heap.map(h) {
                return Ok(m
                    .get_by_key(&lookup)
                    .unwrap_or_else(JsValue::undefined)
                    .to_bits());
            }
        }
        Ok(crate::builtins::map_get(vm, map_val, &[key])?.to_bits())
    })
}

/// Fast path + full spec fallback for `Map.prototype.has(key)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_map_has(ctx: *mut JitContext, map_bits: u64, key_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_map_has");
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            let map_val = JsValue::from_bits(map_bits);
            let key = JsValue::from_bits(key_bits);
            if let Some(h) = map_val.as_handle()
                && h.kind() == HeapKind::Map
            {
                if let Some(i) = key.as_int() {
                    if let Some(m) = vm.heap.map(h) {
                        return JsValue::from_bool(m.has_number(f64::from(i))).to_bits();
                    }
                } else if let Some(n) = key.as_number() {
                    if let Some(m) = vm.heap.map(h) {
                        return JsValue::from_bool(m.has_number(n)).to_bits();
                    }
                } else if let Some(kh) = key.as_handle() {
                    match kh.kind() {
                        HeapKind::String => {
                            if !vm.heap.string_is_rope(kh) {
                                let hash = vm.heap.string_hash_mut(kh);
                                if let Some(s) = vm.heap.string_as_flat_str(kh)
                                    && let Some(m) = vm.heap.map(h)
                                {
                                    return JsValue::from_bool(m.has_str_with_hash(hash, s))
                                        .to_bits();
                                }
                            }
                        }
                        HeapKind::BigInt => {}
                        _ => {
                            if let Some(m) = vm.heap.map(h) {
                                return JsValue::from_bool(m.has_bits(key_bits)).to_bits();
                            }
                        }
                    }
                } else if let Some(m) = vm.heap.map(h) {
                    return JsValue::from_bool(m.has_bits(key_bits)).to_bits();
                }
            }
        }
    }
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let map_val = JsValue::from_bits(map_bits);
        let key = JsValue::from_bits(key_bits);
        let Some(h) = map_val.as_handle().filter(|h| h.kind() == HeapKind::Map) else {
            return Err(crate::error::EcmaError::TypeError(
                "Expected Map receiver".into(),
            ));
        };
        if let Some(kh) = key.as_handle().filter(|kh| kh.kind() == HeapKind::String) {
            let _ = vm.heap.flatten_string(kh);
        }
        let lookup = crate::heap::CollectionKeyRef::from_value(&vm.heap, key);
        let has = vm
            .heap
            .map(h)
            .ok_or_else(|| crate::error::EcmaError::TypeError("Expected Map receiver".into()))?
            .has_key(&lookup);
        Ok(JsValue::from_bool(has).to_bits())
    })
}

/// Fast path + full spec fallback for `Set.prototype.has(key)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_set_has(ctx: *mut JitContext, set_bits: u64, key_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_set_has");
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            let set_val = JsValue::from_bits(set_bits);
            let key = JsValue::from_bits(key_bits);
            if let Some(h) = set_val.as_handle()
                && h.kind() == HeapKind::Set
            {
                if let Some(i) = key.as_int() {
                    if let Some(s) = vm.heap.js_set(h) {
                        return JsValue::from_bool(s.has_number(f64::from(i))).to_bits();
                    }
                } else if let Some(n) = key.as_number() {
                    if let Some(s) = vm.heap.js_set(h) {
                        return JsValue::from_bool(s.has_number(n)).to_bits();
                    }
                } else if let Some(kh) = key.as_handle() {
                    match kh.kind() {
                        HeapKind::String => {
                            if !vm.heap.string_is_rope(kh) {
                                let hash = vm.heap.string_hash_mut(kh);
                                if let Some(st) = vm.heap.string_as_flat_str(kh)
                                    && let Some(s) = vm.heap.js_set(h)
                                {
                                    return JsValue::from_bool(s.has_str_with_hash(hash, st))
                                        .to_bits();
                                }
                            }
                        }
                        HeapKind::BigInt => {}
                        _ => {
                            if let Some(s) = vm.heap.js_set(h) {
                                return JsValue::from_bool(s.has_bits(key_bits)).to_bits();
                            }
                        }
                    }
                } else if let Some(s) = vm.heap.js_set(h) {
                    return JsValue::from_bool(s.has_bits(key_bits)).to_bits();
                }
            }
        }
    }
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let set_val = JsValue::from_bits(set_bits);
        let key = JsValue::from_bits(key_bits);
        let Some(h) = set_val.as_handle().filter(|h| h.kind() == HeapKind::Set) else {
            return Err(crate::error::EcmaError::TypeError(
                "Expected Set receiver".into(),
            ));
        };
        if let Some(kh) = key.as_handle().filter(|kh| kh.kind() == HeapKind::String) {
            let _ = vm.heap.flatten_string(kh);
        }
        let lookup = crate::heap::CollectionKeyRef::from_value(&vm.heap, key);
        let has = vm
            .heap
            .js_set(h)
            .ok_or_else(|| crate::error::EcmaError::TypeError("Expected Set receiver".into()))?
            .has_key(&lookup);
        Ok(JsValue::from_bool(has).to_bits())
    })
}

/// Fast path + full spec fallback for `Map.prototype.set(key, val)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_map_set(
    ctx: *mut JitContext,
    map_bits: u64,
    key_bits: u64,
    val_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_map_set");
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            let map_val = JsValue::from_bits(map_bits);
            let raw_key = JsValue::from_bits(key_bits);
            let key = if raw_key.as_number() == Some(0.0) {
                JsValue::from_int(0)
            } else {
                raw_key
            };
            let val = JsValue::from_bits(val_bits);
            if let Some(h) = map_val.as_handle()
                && h.kind() == HeapKind::Map
            {
                let can_insert = !vm.needs_gc_safepoint() && !vm.heap.over_limit();
                if let Some(i) = key.as_int() {
                    let n = f64::from(i);
                    let existing = vm.heap.map(h).and_then(|m| m.get_slot_number(n));
                    if let Some(idx) = existing {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.set_value_at(idx, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(16).is_ok() {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.insert_new_number(n, key, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                } else if let Some(n) = key.as_number() {
                    let existing = vm.heap.map(h).and_then(|m| m.get_slot_number(n));
                    if let Some(idx) = existing {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.set_value_at(idx, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(16).is_ok() {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.insert_new_number(n, key, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                } else if let Some(kh) = key.as_handle() {
                    match kh.kind() {
                        HeapKind::String => {
                            if !vm.heap.string_is_rope(kh) {
                                let hash = vm.heap.string_hash_mut(kh);
                                if let Some(s) = vm.heap.string_as_flat_str(kh) {
                                    let existing = vm
                                        .heap
                                        .map(h)
                                        .and_then(|m| m.get_slot_str_with_hash(hash, s));
                                    if let Some(idx) = existing {
                                        if let Some(m) = vm.heap.map_mut(h) {
                                            m.set_value_at(idx, val);
                                        }
                                        if val.as_handle().is_some() {
                                            vm.heap.write_barrier(h.index() as usize);
                                        }
                                        return map_bits;
                                    }
                                    if can_insert {
                                        let owned = s.to_owned();
                                        if vm.heap.grow_accounting(16).is_ok() {
                                            if let Some(m) = vm.heap.map_mut(h) {
                                                m.insert_new_str_with_hash(hash, owned, key, val);
                                            }
                                            vm.heap.write_barrier(h.index() as usize);
                                            return map_bits;
                                        }
                                    }
                                }
                            }
                        }
                        HeapKind::BigInt => {}
                        _ => {
                            let existing = vm.heap.map(h).and_then(|m| m.get_slot_bits(key_bits));
                            if let Some(idx) = existing {
                                if let Some(m) = vm.heap.map_mut(h) {
                                    m.set_value_at(idx, val);
                                }
                                if val.as_handle().is_some() {
                                    vm.heap.write_barrier(h.index() as usize);
                                }
                                return map_bits;
                            }
                            if can_insert && vm.heap.grow_accounting(16).is_ok() {
                                if let Some(m) = vm.heap.map_mut(h) {
                                    m.insert_new_bits(key_bits, key, val);
                                }
                                vm.heap.write_barrier(h.index() as usize);
                                return map_bits;
                            }
                        }
                    }
                } else {
                    let existing = vm.heap.map(h).and_then(|m| m.get_slot_bits(key_bits));
                    if let Some(idx) = existing {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.set_value_at(idx, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(16).is_ok() {
                        if let Some(m) = vm.heap.map_mut(h) {
                            m.insert_new_bits(key_bits, key, val);
                        }
                        if val.as_handle().is_some() {
                            vm.heap.write_barrier(h.index() as usize);
                        }
                        return map_bits;
                    }
                }
            }
        }
    }
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let map_val = JsValue::from_bits(map_bits);
        let raw_key = JsValue::from_bits(key_bits);
        let key = if raw_key.as_number() == Some(0.0) {
            JsValue::from_int(0)
        } else {
            raw_key
        };
        let val = JsValue::from_bits(val_bits);
        if let Some(h) = map_val.as_handle()
            && h.kind() == HeapKind::Map
        {
            if let Some(kh) = key.as_handle().filter(|kh| kh.kind() == HeapKind::String) {
                let _ = vm.heap.flatten_string(kh);
            }
            let (existing_idx, new_key) = {
                let lookup = crate::heap::CollectionKeyRef::from_value(&vm.heap, key);
                match vm.heap.map(h) {
                    Some(m) => match m.get_slot(&lookup) {
                        Some(idx) => (Some(idx), None),
                        None => (None, Some(lookup.to_owned_key())),
                    },
                    None => (None, None),
                }
            };
            if existing_idx.is_some() || new_key.is_some() {
                if existing_idx.is_none() {
                    if vm.needs_gc_safepoint() {
                        vm.with_temp_roots(&[map_val, key, val], |vm| vm.gc_safepoint())?;
                    }
                    vm.heap.grow_accounting(16)?;
                }
                if let Some(m) = vm.heap.map_mut(h) {
                    if let Some(i) = existing_idx {
                        m.set_value_at(i, val);
                    } else if let Some(owned) = new_key {
                        m.insert_new_with_key(owned, key, val);
                    }
                }
                if key.as_handle().is_some() || val.as_handle().is_some() {
                    vm.heap.write_barrier(h.index() as usize);
                }
                return Ok(map_bits);
            }
        }
        Ok(crate::builtins::map_set(vm, map_val, &[key, val])?.to_bits())
    })
}

/// Fast path + full spec fallback for `Set.prototype.add(val)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_set_add(ctx: *mut JitContext, set_bits: u64, val_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_set_add");
    if !ctx.is_null() {
        // SAFETY: Caller guarantees `ctx` and `(*ctx).vm` are valid and exclusively accessed.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            let vm = unsafe { &mut *vm_ptr };
            let set_val = JsValue::from_bits(set_bits);
            let raw_val = JsValue::from_bits(val_bits);
            let val = if raw_val.as_number() == Some(0.0) {
                JsValue::from_int(0)
            } else {
                raw_val
            };
            if let Some(h) = set_val.as_handle()
                && h.kind() == HeapKind::Set
            {
                let can_insert = !vm.needs_gc_safepoint() && !vm.heap.over_limit();
                if let Some(i) = val.as_int() {
                    let n = f64::from(i);
                    if let Some(s) = vm.heap.js_set(h)
                        && s.has_number(n)
                    {
                        return set_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(8).is_ok() {
                        if let Some(s) = vm.heap.js_set_mut(h) {
                            s.insert_new_number(n, val);
                        }
                        return set_bits;
                    }
                } else if let Some(n) = val.as_number() {
                    if let Some(s) = vm.heap.js_set(h)
                        && s.has_number(n)
                    {
                        return set_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(8).is_ok() {
                        if let Some(s) = vm.heap.js_set_mut(h) {
                            s.insert_new_number(n, val);
                        }
                        return set_bits;
                    }
                } else if let Some(kh) = val.as_handle() {
                    match kh.kind() {
                        HeapKind::String => {
                            if !vm.heap.string_is_rope(kh) {
                                let hash = vm.heap.string_hash_mut(kh);
                                if let Some(st) = vm.heap.string_as_flat_str(kh) {
                                    if let Some(s) = vm.heap.js_set(h)
                                        && s.has_str_with_hash(hash, st)
                                    {
                                        return set_bits;
                                    }
                                    if can_insert {
                                        let owned = st.to_owned();
                                        if vm.heap.grow_accounting(8).is_ok() {
                                            if let Some(s) = vm.heap.js_set_mut(h) {
                                                s.insert_new_str_with_hash(hash, owned, val);
                                            }
                                            vm.heap.write_barrier(h.index() as usize);
                                            return set_bits;
                                        }
                                    }
                                }
                            }
                        }
                        HeapKind::BigInt => {}
                        _ => {
                            if let Some(s) = vm.heap.js_set(h)
                                && s.has_bits(val_bits)
                            {
                                return set_bits;
                            }
                            if can_insert && vm.heap.grow_accounting(8).is_ok() {
                                if let Some(s) = vm.heap.js_set_mut(h) {
                                    s.insert_new_bits(val_bits, val);
                                }
                                vm.heap.write_barrier(h.index() as usize);
                                return set_bits;
                            }
                        }
                    }
                } else {
                    if let Some(s) = vm.heap.js_set(h)
                        && s.has_bits(val_bits)
                    {
                        return set_bits;
                    }
                    if can_insert && vm.heap.grow_accounting(8).is_ok() {
                        if let Some(s) = vm.heap.js_set_mut(h) {
                            s.insert_new_bits(val_bits, val);
                        }
                        return set_bits;
                    }
                }
            }
        }
    }
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let set_val = JsValue::from_bits(set_bits);
        let raw_val = JsValue::from_bits(val_bits);
        let val = if raw_val.as_number() == Some(0.0) {
            JsValue::from_int(0)
        } else {
            raw_val
        };
        let Some(h) = set_val.as_handle().filter(|h| h.kind() == HeapKind::Set) else {
            return Err(crate::error::EcmaError::TypeError(
                "Expected Set receiver".into(),
            ));
        };
        if let Some(kh) = val.as_handle().filter(|kh| kh.kind() == HeapKind::String) {
            let _ = vm.heap.flatten_string(kh);
        }
        let new_key = {
            let lookup = crate::heap::CollectionKeyRef::from_value(&vm.heap, val);
            let s = vm.heap.js_set(h).ok_or_else(|| {
                crate::error::EcmaError::TypeError("Expected Set receiver".into())
            })?;
            if s.has_key(&lookup) {
                None
            } else {
                Some(lookup.to_owned_key())
            }
        };
        if let Some(owned) = new_key {
            if vm.needs_gc_safepoint() {
                vm.with_temp_roots(&[set_val, val], |vm| vm.gc_safepoint())?;
            }
            vm.heap.grow_accounting(8)?;
            if let Some(s) = vm.heap.js_set_mut(h) {
                s.insert_new_with_key(owned, val);
            }
            if val.as_handle().is_some() {
                vm.heap.write_barrier(h.index() as usize);
            }
        }
        Ok(set_bits)
    })
}

/// Fast path + full spec fallback for `Array.prototype.join(sep)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_join(ctx: *mut JitContext, arr_bits: u64, sep_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_array_join");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let arr_val = JsValue::from_bits(arr_bits);
        let sep_val = JsValue::from_bits(sep_bits);
        let sep_ok = sep_val.is_undefined()
            || sep_val.as_handle().is_some_and(|sh| {
                sh.kind() == HeapKind::String && !vm.heap.string_has_lone_surrogate(sh)
            });
        if sep_ok
            && let Some(h) = arr_val.as_handle()
            && h.kind() == HeapKind::Array
            && (vm.array_props.is_empty() || !vm.array_props.contains_key(&h))
            && let Some(len) = vm.heap.array_len(h)
        {
            if len == 0 {
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                return Ok(JsValue::from_handle(vm.heap.alloc_inline_ascii(b"")?).to_bits());
            }
            // Single-pass stack-buffer fast path for short ASCII joins (zero heap/scratch alloc).
            let sep_ascii_bytes: Option<&[u8]> = if sep_val.is_undefined() {
                Some(b",")
            } else if let Some(sh) = sep_val.as_handle() {
                vm.heap
                    .string_as_flat_str(sh)
                    .filter(|s| s.is_ascii())
                    .map(str::as_bytes)
            } else {
                None
            };
            if let Some(sep_b) = sep_ascii_bytes
                && let Some(elems) = vm.heap.array(h)
            {
                let mut stack_buf = [0u8; 128];
                let mut num_buf = [0u8; 12];
                let mut pos = 0usize;
                let mut stack_ok = true;
                for i in 0..len {
                    if i > 0 {
                        let next_pos = pos.saturating_add(sep_b.len());
                        if next_pos > stack_buf.len() {
                            stack_ok = false;
                            break;
                        }
                        stack_buf[pos..next_pos].copy_from_slice(sep_b);
                        pos = next_pos;
                    }
                    let Some(elem) = elems.at(i) else {
                        stack_ok = false;
                        break;
                    };
                    if elem.is_empty() {
                        stack_ok = false;
                        break;
                    }
                    if elem.is_null() || elem.is_undefined() {
                        continue;
                    }
                    if let Some(n) = elem.as_int() {
                        let bytes = format_i32_stack(n, &mut num_buf);
                        let next_pos = pos.saturating_add(bytes.len());
                        if next_pos > stack_buf.len() {
                            stack_ok = false;
                            break;
                        }
                        stack_buf[pos..next_pos].copy_from_slice(bytes);
                        pos = next_pos;
                        continue;
                    }
                    if let Some(eh) = elem.as_handle()
                        && eh.kind() == HeapKind::String
                        && !vm.heap.string_has_lone_surrogate(eh)
                        && let Some(s) = vm.heap.string_as_flat_str(eh)
                        && s.is_ascii()
                    {
                        let sb = s.as_bytes();
                        let next_pos = pos.saturating_add(sb.len());
                        if next_pos > stack_buf.len() {
                            stack_ok = false;
                            break;
                        }
                        stack_buf[pos..next_pos].copy_from_slice(sb);
                        pos = next_pos;
                        continue;
                    }
                    stack_ok = false;
                    break;
                }
                if stack_ok {
                    if vm.needs_gc_safepoint() {
                        vm.gc_safepoint()?;
                    }
                    let res = vm.heap.alloc_inline_ascii(&stack_buf[..pos])?;
                    return Ok(JsValue::from_handle(res).to_bits());
                }
            }
            let sep_cow = if sep_val.is_undefined() {
                None
            } else {
                vm.heap.as_str(sep_val)
            };
            let sep_str = sep_cow.as_deref().unwrap_or(",");
            let mut fast_ok = true;
            let mut out = std::mem::take(&mut vm.join_scratch);
            out.clear();
            let mut num_buf = [0u8; 12];
            if let Some(elems) = vm.heap.array(h) {
                for i in 0..len {
                    if i > 0 {
                        out.push_str(sep_str);
                    }
                    let Some(elem) = elems.at(i) else {
                        fast_ok = false;
                        break;
                    };
                    if elem.is_empty() {
                        fast_ok = false;
                        break;
                    }
                    if elem.is_null() || elem.is_undefined() {
                        continue;
                    }
                    if let Some(n) = elem.as_int() {
                        let bytes = format_i32_stack(n, &mut num_buf);
                        if let Ok(s) = std::str::from_utf8(bytes) {
                            out.push_str(s);
                        }
                        continue;
                    }
                    if let Some(eh) = elem.as_handle()
                        && eh.kind() == HeapKind::String
                        && !vm.heap.string_has_lone_surrogate(eh)
                        && let Some(s) = vm.heap.as_str(elem)
                    {
                        out.push_str(&s);
                        continue;
                    }
                    fast_ok = false;
                    break;
                }
            } else {
                fast_ok = false;
            }
            if fast_ok {
                if vm.needs_gc_safepoint()
                    && let Err(err) = vm.gc_safepoint()
                {
                    if out.capacity() <= 4096 {
                        vm.join_scratch = out;
                    }
                    return Err(err);
                }
                let res = vm.heap.alloc_str(&out);
                if out.capacity() <= 4096 {
                    vm.join_scratch = out;
                }
                return Ok(JsValue::from_handle(res?).to_bits());
            }
            if out.capacity() <= 4096 {
                vm.join_scratch = out;
            }
        }
        let args_buf = [sep_val];
        let args: &[JsValue] = if sep_val.is_undefined() {
            &[]
        } else {
            &args_buf
        };
        Ok(crate::builtins::arr_join(vm, arr_val, args)?.to_bits())
    })
}

/// Fast path + full spec fallback for `Array.prototype.slice(start, end)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_slice(
    ctx: *mut JitContext,
    arr_bits: u64,
    argc: u32,
    start_bits: u64,
    end_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_array_slice");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let arr_val = JsValue::from_bits(arr_bits);
        let start_val = JsValue::from_bits(start_bits);
        let end_val = JsValue::from_bits(end_bits);
        let start_ok = argc == 0 || start_val.is_undefined() || start_val.as_int().is_some();
        let end_ok = argc < 2 || end_val.is_undefined() || end_val.as_int().is_some();
        if start_ok
            && end_ok
            && array_species_ok_inner(vm, arr_bits)
            && let Some(h) = arr_val.as_handle()
            && let Some(len) = vm.heap.array_len(h)
        {
            let len_i = len as i64;
            let s_idx = if argc == 0 || start_val.is_undefined() {
                0usize
            } else if let Some(n) = start_val.as_int() {
                if n < 0 {
                    (len_i + i64::from(n)).max(0) as usize
                } else {
                    i64::from(n).min(len_i) as usize
                }
            } else {
                0usize
            };
            let e_idx = if argc < 2 || end_val.is_undefined() {
                len
            } else if let Some(n) = end_val.as_int() {
                if n < 0 {
                    (len_i + i64::from(n)).max(0) as usize
                } else {
                    i64::from(n).min(len_i) as usize
                }
            } else {
                len
            };
            let sliced = if s_idx < e_idx {
                match vm.heap.array(h) {
                    Some(elems) => elems[s_idx..e_idx].to_vec(),
                    None => Vec::new(),
                }
            } else {
                Vec::new()
            };
            if vm.needs_gc_safepoint() {
                vm.with_temp_roots(&[arr_val], |vm| vm.gc_safepoint())?;
            }
            let out = vm.heap.alloc_array(sliced)?;
            return Ok(JsValue::from_handle(out).to_bits());
        }
        let args_buf = [start_val, end_val];
        let args = &args_buf[..(argc as usize).min(2)];
        Ok(crate::builtins::arr_slice(vm, arr_val, args)?.to_bits())
    })
}

/// Fast path + full spec fallback for `String.prototype.indexOf(search)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_index_of(
    ctx: *mut JitContext,
    str_bits: u64,
    search_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_string_index_of");
    let empty = JsValue::empty().to_bits();
    if !ctx.is_null() {
        // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
        let vm_ptr = unsafe { (*ctx).vm };
        if !vm_ptr.is_null() {
            // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
            let vm = unsafe { &*vm_ptr };
            let str_val = JsValue::from_bits(str_bits);
            let search_val = JsValue::from_bits(search_bits);
            if let Some(sh) = str_val.as_handle().filter(|h| h.kind() == HeapKind::String)
                && let Some(nh) = search_val
                    .as_handle()
                    .filter(|h| h.kind() == HeapKind::String)
                && vm.heap.string_is_ascii(sh)
                && vm.heap.string_is_ascii(nh)
                && let (Some(hay_s), Some(needle_s)) = (
                    vm.heap.string_as_flat_str(sh),
                    vm.heap.string_as_flat_str(nh),
                )
            {
                let hay = hay_s.as_bytes();
                let needle = needle_s.as_bytes();
                let pos = match needle.split_first() {
                    None => 0,
                    Some((&first, rest)) => {
                        if rest.is_empty() {
                            hay.iter()
                                .position(|&b| b == first)
                                .map_or(-1, |p| p as i32)
                        } else if let Some(last) = hay.len().checked_sub(needle.len()) {
                            let mut i = 0usize;
                            let mut found = -1i32;
                            while i <= last {
                                let Some(rel) = hay[i..=last].iter().position(|&b| b == first)
                                else {
                                    break;
                                };
                                let p = i + rel;
                                if hay[p + 1..p + needle.len()] == *rest {
                                    found = p as i32;
                                    break;
                                }
                                i = p + 1;
                            }
                            found
                        } else {
                            -1
                        }
                    }
                };
                return JsValue::from_int(pos).to_bits();
            }
        }
    }
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let str_val = JsValue::from_bits(str_bits);
        let search_val = JsValue::from_bits(search_bits);
        let root_mark = vm.save_roots();
        let res = crate::builtins::str_index_of(vm, str_val, &[search_val]);
        vm.restore_roots(root_mark);
        Ok(res?.to_bits())
    })
}

/// Fast path for 0-arg `String.prototype.toLowerCase()` bypassing `with_ctx_vm_rooted`.
/// Returns `TAG_EMPTY` on guard failure, non-ASCII, rope, long string, or GC safepoint.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_to_lower_case(
    ctx: *mut JitContext,
    callee_bits: u64,
    recv_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    let expected_fn: crate::vm::BuiltinFn = crate::builtins::string::str_to_lower;
    if !matches!(
        vm.natives.get(id.0 as usize),
        Some(NativeCallable::Builtin(f, _)) if *f as usize == expected_fn as usize
    ) {
        return empty;
    }
    let Some(sh) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
    else {
        return empty;
    };
    if vm.heap.string_has_lone_surrogate(sh) {
        return empty;
    }
    let Some(s) = vm.heap.string_as_flat_str(sh) else {
        return empty;
    };
    if !s.is_ascii() {
        return empty;
    }
    let bytes = s.as_bytes();
    if !bytes.iter().any(|&b| b.is_ascii_uppercase()) {
        return recv_bits;
    }
    let len = bytes.len();
    if len > 32 || vm.needs_gc_safepoint() {
        return empty;
    }
    let mut buf = [0u8; 32];
    buf[..len].copy_from_slice(bytes);
    buf[..len].make_ascii_lowercase();
    match vm.heap.alloc_inline_ascii(&buf[..len]) {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(_) => empty,
    }
}

/// Direct fast path for `WeakMap.prototype.get(key)`.
/// Returns `TAG_EMPTY` if callee is not `WeakMap.prototype.get` or receiver is not a `WeakMap`
/// without running user code or mutating VM state.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_weakmap_get_direct(
    ctx: *mut JitContext,
    callee_bits: u64,
    this_bits: u64,
    key_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &*vm_ptr };
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    // `install_weak_map` allocates the 6 prototype methods (`get` at `id`) followed immediately
    // by `WeakMap`'s `BuiltinCtor` at `id + 6` with `prototype == weak_map_proto`.
    let id_idx = id.0 as usize;
    if !matches!(
        vm.natives.get(id_idx),
        Some(NativeCallable::Builtin(_, None))
    ) || !matches!(
        vm.natives.get(id_idx + 6),
        Some(NativeCallable::BuiltinCtor { prototype, .. })
            if Some(*prototype) == vm.cur_realm.weak_map_proto
    ) {
        return empty;
    }
    let Some(wh) = JsValue::from_bits(this_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::WeakMap)
    else {
        return empty;
    };
    let Some(wm) = vm.heap.weak_map(wh) else {
        return empty;
    };
    let Some(kh) = JsValue::from_bits(key_bits).as_handle() else {
        return JsValue::undefined().to_bits();
    };
    wm.entries
        .get(&kh)
        .unwrap_or_else(JsValue::undefined)
        .to_bits()
}

/// Direct 0-arg `String.prototype.toLowerCase()` fast path for flat ASCII strings only.
/// Used by `DirectNativeCall` where the callee identity is already guarded.
/// Returns `TAG_EMPTY` on any guard miss, non-ASCII, rope, long string, or GC safepoint
/// without running user code or mutating VM state.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_to_lower_direct(ctx: *mut JitContext, recv_bits: u64) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(sh) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
    else {
        return empty;
    };
    if !vm.heap.string_is_ascii(sh) {
        return empty;
    }
    let Some(s) = vm.heap.string_as_flat_str(sh) else {
        return empty;
    };
    let bytes = s.as_bytes();
    if !bytes.iter().any(|&b| b.is_ascii_uppercase()) {
        return recv_bits;
    }
    let len = bytes.len();
    if len > 32 || vm.needs_gc_safepoint() {
        return empty;
    }
    let mut buf = [0u8; 32];
    buf[..len].copy_from_slice(bytes);
    buf[..len].make_ascii_lowercase();
    match vm.heap.alloc_inline_ascii(&buf[..len]) {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(_) => empty,
    }
}

/// Fast path for 0-arg `String.prototype.trim()` bypassing `with_ctx_vm_rooted`.
/// Returns `TAG_EMPTY` on guard failure, non-ASCII, rope, or GC safepoint.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_trim(
    ctx: *mut JitContext,
    callee_bits: u64,
    recv_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    let expected_fn: crate::vm::BuiltinFn = crate::builtins::string::str_trim;
    if !matches!(
        vm.natives.get(id.0 as usize),
        Some(NativeCallable::Builtin(f, _)) if *f as usize == expected_fn as usize
    ) {
        return empty;
    }
    let Some(sh) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
    else {
        return empty;
    };
    if vm.heap.string_has_lone_surrogate(sh) {
        return empty;
    }
    let Some(s) = vm.heap.string_as_flat_str(sh) else {
        return empty;
    };
    if !s.is_ascii() {
        return empty;
    }
    let bytes = s.as_bytes();
    let is_ws = |b: u8| b <= 0x20 && matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let lo = bytes.iter().position(|&b| !is_ws(b)).unwrap_or(bytes.len());
    let hi = bytes.iter().rposition(|&b| !is_ws(b)).map_or(lo, |i| i + 1);
    if lo == 0 && hi == bytes.len() {
        return recv_bits;
    }
    if vm.needs_gc_safepoint() {
        return empty;
    }
    let slice_len = hi - lo;
    if slice_len <= 32 {
        let mut buf = [0u8; 32];
        buf[..slice_len].copy_from_slice(&bytes[lo..hi]);
        return match vm.heap.alloc_inline_ascii(&buf[..slice_len]) {
            Ok(h) => JsValue::from_handle(h).to_bits(),
            Err(_) => empty,
        };
    }
    match vm.heap.alloc_sliced_string(sh, lo, hi) {
        Ok(h) => JsValue::from_handle(h).to_bits(),
        Err(_) => empty,
    }
}

/// Fast path for `Array.prototype.indexOf(x[, from])` bypassing `with_ctx_vm_rooted`.
/// Returns `TAG_EMPTY` on guard failure, holes, f64/string/BigInt search, or non-array receiver.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_index_of(
    ctx: *mut JitContext,
    callee_bits: u64,
    recv_bits: u64,
    search_bits: u64,
    has_from: i32,
    from_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &*vm_ptr };
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    // `Array.prototype.install` allocates `push` (id-14), `pop` (id-13), `join` (id-4),
    // and `indexOf` (id) consecutively without intervening native allocations.
    let id_idx = id.0 as usize;
    if id_idx < 14
        || !matches!(
            vm.natives.get(id_idx),
            Some(NativeCallable::Builtin(_, None))
        )
        || !matches!(
            vm.natives.get(id_idx - 14),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPush)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 13),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPop)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 4),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayJoin)
            ))
        )
    {
        return empty;
    }
    let Some(ah) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Array)
    else {
        return empty;
    };
    if !vm.array_props.is_empty() && vm.array_props.contains_key(&ah) {
        return empty;
    }
    let Some(elems) = vm.heap.array(ah) else {
        return empty;
    };
    let search = JsValue::from_bits(search_bits);
    let search_is_int = search.as_int().is_some();
    if search.as_f64().is_some()
        || search
            .as_handle()
            .is_some_and(|h| matches!(h.kind(), HeapKind::String | HeapKind::BigInt))
    {
        return empty;
    }
    let start = if has_from == 0 {
        0usize
    } else if let Some(n) = JsValue::from_bits(from_bits).as_int()
        && n >= 0
    {
        n as usize
    } else {
        return empty;
    };
    if start >= elems.len() {
        return JsValue::from_int(-1).to_bits();
    }
    for (offset, &el) in elems[start..].iter().enumerate() {
        if el.is_empty() {
            return empty;
        }
        if el.to_bits() == search_bits {
            return JsValue::from_int((start + offset) as i32).to_bits();
        }
        if search_is_int && el.as_f64().is_some() {
            return empty;
        }
    }
    JsValue::from_int(-1).to_bits()
}

/// Returns `true` when neither `Array.prototype` nor `Object.prototype` has an own
/// `Symbol.isConcatSpreadable` property (or the symbol key has never been interned).
#[inline]
fn proto_has_no_concat_spreadable_jit(vm: &Vm) -> bool {
    let Some((id, _)) = vm
        .symbol_descriptions
        .iter()
        .find(|(_, d)| d.as_deref() == Some("Symbol.isConcatSpreadable"))
    else {
        return true;
    };
    let prefix = crate::vm::SYMBOL_KEY_PREFIX.as_bytes();
    let mut buf = [0u8; 40];
    if prefix.len() >= buf.len() {
        return false;
    }
    buf[..prefix.len()].copy_from_slice(prefix);
    let mut tmp = [0u8; 20];
    let mut pos = tmp.len();
    let mut n = *id;
    if n == 0 {
        pos -= 1;
        tmp[pos] = b'0';
    } else {
        while n > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    let digits = &tmp[pos..];
    let total = prefix.len() + digits.len();
    if total > buf.len() {
        return false;
    }
    buf[prefix.len()..total].copy_from_slice(digits);
    let Ok(key_str) = std::str::from_utf8(&buf[..total]) else {
        return false;
    };
    let Some(atom) = vm.shapes.atoms.lookup(key_str) else {
        return true;
    };
    let key = crate::atom::PropertyKey::String(atom);
    let Some(arr_proto) = vm.array_proto() else {
        return false;
    };
    let Some(arr_proto_obj) = vm.heap.obj(arr_proto) else {
        return false;
    };
    if arr_proto_obj.is_dict()
        || vm
            .heap
            .get_own_property_key(arr_proto, key, &vm.shapes)
            .is_some()
    {
        return false;
    }
    let Some(obj_proto) = arr_proto_obj.proto() else {
        return true;
    };
    let Some(obj_proto_obj) = vm.heap.obj(obj_proto) else {
        return false;
    };
    !obj_proto_obj.is_dict()
        && obj_proto_obj.proto().is_none()
        && vm
            .heap
            .get_own_property_key(obj_proto, key, &vm.shapes)
            .is_none()
}

/// Fast path for `Array.prototype.splice(start, 1)` bypassing `with_ctx_vm_rooted`.
/// Returns `TAG_EMPTY` on guard failure, holes, OOM, or pending GC safepoint.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_array_splice_1(
    ctx: *mut JitContext,
    recv_bits: u64,
    callee_bits: u64,
    start_bits: u64,
    del_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    if vm.needs_gc_safepoint() {
        return empty;
    }
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    // `Array.prototype.install` allocates `push` (id-22), `pop` (id-21), `some` (id-2),
    // `every` (id-1), and `splice` (id) consecutively without intervening native allocations.
    let id_idx = id.0 as usize;
    if id_idx < 22
        || !matches!(
            vm.natives.get(id_idx),
            Some(NativeCallable::Builtin(_, None))
        )
        || !matches!(
            vm.natives.get(id_idx - 22),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPush)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 21),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPop)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 2),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArraySome)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 1),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayEvery)
            ))
        )
    {
        return empty;
    }
    let Some(ah) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Array)
    else {
        return empty;
    };
    if (!vm.array_props.is_empty() && vm.array_props.contains_key(&ah))
        || vm.heap.is_maybe_global_this(ah)
        || !array_species_ok_inner(vm, recv_bits)
    {
        return empty;
    }
    let (Some(start_i), Some(1)) = (
        JsValue::from_bits(start_bits).as_int(),
        JsValue::from_bits(del_bits).as_int(),
    ) else {
        return empty;
    };
    if start_i < 0 {
        return empty;
    }
    let start = start_i as usize;
    let Some(elems) = vm.heap.array(ah) else {
        return empty;
    };
    if start >= elems.len() || elems[start..].iter().any(|v| v.is_empty()) {
        return empty;
    }
    let removed_bits = elems[start].to_bits();
    // Allocate before mutating `ah` so OOM falls back to `jit_call` without double-splicing.
    let Ok(res) = vm.heap.alloc_inline_array_bits(&[removed_bits]) else {
        return empty;
    };
    let _ = vm.heap.update_array_elems(ah, |a| {
        let _ = a.remove(start);
    });
    JsValue::from_handle(res).to_bits()
}

/// Fast path for `Array.prototype.concat(other)` bypassing `with_ctx_vm_rooted`.
/// Returns `TAG_EMPTY` on guard failure, holes, OOM, or pending GC safepoint.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub extern "C" fn jit_array_concat_1(
    ctx: *mut JitContext,
    recv_bits: u64,
    callee_bits: u64,
    arg0_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    if vm.needs_gc_safepoint() {
        return empty;
    }
    let Some(ch) = JsValue::from_bits(callee_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::NativeFn)
    else {
        return empty;
    };
    let Some(id) = vm.heap.native_fn(ch) else {
        return empty;
    };
    // `Array.prototype.install` allocates `push` (id-29), `pop` (id-28), `some` (id-9),
    // `every` (id-8), and `concat` (id) consecutively without intervening native allocations.
    let id_idx = id.0 as usize;
    if id_idx < 29
        || !matches!(
            vm.natives.get(id_idx),
            Some(NativeCallable::Builtin(_, None))
        )
        || !matches!(
            vm.natives.get(id_idx - 29),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPush)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 28),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayPop)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 9),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArraySome)
            ))
        )
        || !matches!(
            vm.natives.get(id_idx - 8),
            Some(NativeCallable::Builtin(
                _,
                Some(crate::ic::BuiltinId::ArrayEvery)
            ))
        )
    {
        return empty;
    }
    let Some(ah1) = JsValue::from_bits(recv_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Array)
    else {
        return empty;
    };
    let Some(ah2) = JsValue::from_bits(arg0_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Array)
    else {
        return empty;
    };
    if (!vm.array_props.is_empty()
        && (vm.array_props.contains_key(&ah1) || vm.array_props.contains_key(&ah2)))
        || vm.heap.is_maybe_global_this(ah1)
        || vm.heap.is_maybe_global_this(ah2)
        || {
            let p = vm.heap.cell_proto_index(ah2);
            p != 0 && Some(p) != vm.array_proto().map(Handle::index)
        }
        || (!vm.instance_protos.is_empty() && vm.instance_protos.contains_key(&ah2))
        || !array_species_ok_inner(vm, recv_bits)
        || !proto_has_no_concat_spreadable_jit(vm)
    {
        return empty;
    }
    let (Some(e1), Some(e2)) = (vm.heap.array(ah1), vm.heap.array(ah2)) else {
        return empty;
    };
    let s1 = e1.as_slice();
    let s2 = e2.as_slice();
    if s1.iter().any(|v| v.is_empty()) || s2.iter().any(|v| v.is_empty()) {
        return empty;
    }
    let Some(total_len) = s1.len().checked_add(s2.len()) else {
        return empty;
    };
    if total_len > u32::MAX as usize {
        return empty;
    }
    let res = if total_len <= crate::heap::INLINE_ARRAY_CAP {
        let mut buf = [0u64; crate::heap::INLINE_ARRAY_CAP];
        for (i, &v) in s1.iter().enumerate() {
            buf[i] = v.to_bits();
        }
        let off = s1.len();
        for (i, &v) in s2.iter().enumerate() {
            buf[off + i] = v.to_bits();
        }
        vm.heap.alloc_inline_array_bits(&buf[..total_len])
    } else {
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(s1);
        out.extend_from_slice(s2);
        vm.heap.alloc_array(out)
    };
    let Ok(res) = res else {
        return empty;
    };
    JsValue::from_handle(res).to_bits()
}

/// Fast path + full spec fallback for 1-arg `String.prototype.slice(start)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_slice_1(
    ctx: *mut JitContext,
    str_bits: u64,
    start_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_string_slice_1");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let str_val = JsValue::from_bits(str_bits);
        let start_val = JsValue::from_bits(start_bits);
        if let Some(h) = str_val.as_handle().filter(|h| h.kind() == HeapKind::String)
            && let Some(start) = start_val.as_int()
            && let Some(len) = vm.heap.string_utf16_len(h)
        {
            let len_i = len as i64;
            let s_idx = if start < 0 {
                (len_i + i64::from(start)).max(0) as usize
            } else {
                i64::from(start).min(len_i) as usize
            };
            if vm.needs_gc_safepoint() {
                vm.with_temp_roots(&[str_val], |vm| vm.gc_safepoint())?;
            }
            let new_h = vm.heap.alloc_sliced_utf16_string(h, s_idx, len)?;
            return Ok(JsValue::from_handle(new_h).to_bits());
        }
        vm.with_temp_roots(&[str_val, start_val], |vm| {
            Ok(crate::builtins::str_slice(vm, str_val, &[start_val])?.to_bits())
        })
    })
}

/// Fast path + full spec fallback for 1-arg `String.prototype.split(sep)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_split_1(
    ctx: *mut JitContext,
    str_bits: u64,
    sep_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_string_split_1");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let str_val = JsValue::from_bits(str_bits);
        let sep_val = JsValue::from_bits(sep_bits);
        if let Some(sh) = str_val.as_handle().filter(|h| h.kind() == HeapKind::String)
            && let Some(nh) = sep_val.as_handle().filter(|h| h.kind() == HeapKind::String)
        {
            let _ = vm.heap.flatten_string_info(sh);
            let _ = vm.heap.flatten_string_info(nh);
            let scan_res = if !vm.heap.string_has_lone_surrogate(sh)
                && !vm.heap.string_has_lone_surrogate(nh)
                && let (Some(hay), Some(needle)) =
                    (vm.heap.as_str(str_val), vm.heap.as_str(sep_val))
                && hay.is_ascii()
                && needle.is_ascii()
                && !needle.is_empty()
            {
                let hay_b = hay.as_bytes();
                let needle_b = needle.as_bytes();
                let hay_len = hay_b.len();
                let mut stack_ranges = [(0usize, 0usize); crate::heap::INLINE_ARRAY_CAP];
                let mut stack_len = 0usize;
                let mut heap_ranges: Option<Vec<(usize, usize)>> = None;
                let mut push_range = |s: usize, e: usize| {
                    if let Some(hr) = &mut heap_ranges {
                        hr.push((s, e));
                    } else if stack_len < crate::heap::INLINE_ARRAY_CAP {
                        stack_ranges[stack_len] = (s, e);
                        stack_len += 1;
                    } else {
                        let mut hr = Vec::with_capacity(crate::heap::INLINE_ARRAY_CAP * 2);
                        hr.extend_from_slice(&stack_ranges);
                        hr.push((s, e));
                        heap_ranges = Some(hr);
                    }
                };
                if needle_b.len() == 1 {
                    let sep_byte = needle_b[0];
                    let mut start = 0usize;
                    for (i, &b) in hay_b.iter().enumerate() {
                        if b == sep_byte {
                            push_range(start, i);
                            start = i + 1;
                        }
                    }
                    push_range(start, hay_len);
                } else {
                    let needle_s = needle.as_ref();
                    let hay_s = hay.as_ref();
                    let mut start = 0usize;
                    while let Some(rel) = hay_s[start..].find(needle_s) {
                        let end = start + rel;
                        push_range(start, end);
                        start = end + needle_s.len();
                    }
                    push_range(start, hay_len);
                }
                let mut single_bytes = [0u8; crate::heap::INLINE_ARRAY_CAP];
                if heap_ranges.is_none() {
                    for (i, &(s, e)) in stack_ranges[..stack_len].iter().enumerate() {
                        if e.saturating_sub(s) == 1 {
                            single_bytes[i] = hay_b[s];
                        }
                    }
                }
                Some((hay_len, stack_ranges, stack_len, heap_ranges, single_bytes))
            } else {
                None
            };
            if let Some((hay_len, stack_ranges, stack_len, heap_ranges, single_bytes)) = scan_res {
                let ranges = match &heap_ranges {
                    Some(hr) => hr.as_slice(),
                    None => &stack_ranges[..stack_len],
                };
                if ranges.len() <= crate::heap::INLINE_ARRAY_CAP {
                    let mark = vm.save_roots();
                    vm.push_root(str_val);
                    let mut bits = [JsValue::undefined().to_bits(); crate::heap::INLINE_ARRAY_CAP];
                    let build_res = (|| -> crate::EcmaResult<Handle> {
                        if vm.needs_gc_safepoint() {
                            vm.gc_safepoint()?;
                        }
                        for (i, &(s, e)) in ranges.iter().enumerate() {
                            let len = e.saturating_sub(s);
                            let val = if len == 0 {
                                vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle)?
                            } else if s == 0 && e == hay_len {
                                str_val
                            } else if len == 1 {
                                vm.get_or_alloc_ascii_char(single_bytes[i])?
                            } else {
                                vm.heap
                                    .alloc_sliced_string(sh, s, e)
                                    .map(JsValue::from_handle)?
                            };
                            if val != str_val {
                                vm.push_root(val);
                            }
                            bits[i] = val.to_bits();
                        }
                        vm.heap.alloc_inline_array_bits(&bits[..ranges.len()])
                    })();
                    vm.restore_roots(mark);
                    return Ok(JsValue::from_handle(build_res?).to_bits());
                }
                let out = vm.with_temp_roots(&[str_val], |vm| {
                    if vm.needs_gc_safepoint() {
                        vm.gc_safepoint()?;
                    }
                    let mut elems = Vec::with_capacity(ranges.len());
                    let mark = vm.save_roots();
                    let build_res = (|| -> crate::EcmaResult<Handle> {
                        for &(s, e) in ranges {
                            let len = e.saturating_sub(s);
                            let part = if len == 0 {
                                vm.heap.alloc_inline_ascii(b"").map(JsValue::from_handle)?
                            } else if s == 0 && e == hay_len {
                                str_val
                            } else if len == 1
                                && let Some(byte) = vm
                                    .heap
                                    .string_as_flat_str(sh)
                                    .and_then(|st| st.as_bytes().get(s).copied())
                            {
                                vm.get_or_alloc_ascii_char(byte)?
                            } else {
                                vm.heap
                                    .alloc_sliced_string(sh, s, e)
                                    .map(JsValue::from_handle)?
                            };
                            if part != str_val {
                                vm.push_root(part);
                            }
                            elems.push(part);
                        }
                        vm.heap.alloc_array(elems)
                    })();
                    vm.restore_roots(mark);
                    Ok::<u64, crate::EcmaError>(JsValue::from_handle(build_res?).to_bits())
                })?;
                return Ok(out);
            }
        }
        vm.with_temp_roots(&[str_val, sep_val], |vm| {
            Ok(crate::builtins::str_split(vm, str_val, &[sep_val])?.to_bits())
        })
    })
}

/// Fast path + full spec fallback for `parseInt(str, radix)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_parse_int_2(
    ctx: *mut JitContext,
    str_bits: u64,
    radix_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_parse_int_2");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let str_val = JsValue::from_bits(str_bits);
        let radix_val = JsValue::from_bits(radix_bits);
        let radix_is_undef = radix_val.is_undefined();
        let radix_is_10 = radix_is_undef || radix_val.as_int() == Some(10);
        if str_val
            .as_handle()
            .is_some_and(|h| h.kind() == HeapKind::Symbol)
        {
            return Err(crate::error::EcmaError::TypeError(
                "Cannot convert a Symbol value to a string".into(),
            ));
        }
        if radix_is_10
            && let Some(sh) = str_val.as_handle().filter(|h| h.kind() == HeapKind::String)
            && !vm.heap.string_has_lone_surrogate(sh)
            && let Some(s) = vm.heap.as_str(str_val)
        {
            let trimmed = s.trim_start_matches(crate::lexer::is_js_whitespace);
            let (neg, rest) = if let Some(r) = trimmed.strip_prefix('-') {
                (true, r)
            } else if let Some(r) = trimmed.strip_prefix('+') {
                (false, r)
            } else {
                (false, trimmed)
            };
            let is_hex_prefix =
                radix_is_undef && (rest.starts_with("0x") || rest.starts_with("0X"));
            if !is_hex_prefix {
                let bytes = rest.as_bytes();
                let mut idx = 0usize;
                let mut acc: i64 = 0;
                let mut overflow = false;
                while idx < bytes.len() && bytes[idx].is_ascii_digit() {
                    if !overflow {
                        acc = acc * 10 + i64::from(bytes[idx] - b'0');
                        if acc > i64::from(i32::MAX) + 1 {
                            overflow = true;
                        }
                    }
                    idx += 1;
                }
                if idx == 0 {
                    return Ok(JsValue::from_f64(f64::NAN).to_bits());
                }
                if !overflow {
                    if neg {
                        if acc == 0 {
                            return Ok(JsValue::from_f64(-0.0).to_bits());
                        }
                        if acc <= i64::from(i32::MAX) + 1 {
                            return Ok(JsValue::from_int((-acc) as i32).to_bits());
                        }
                    } else if acc <= i64::from(i32::MAX) {
                        return Ok(JsValue::from_int(acc as i32).to_bits());
                    }
                } else if let Ok(f) = rest[..idx].parse::<f64>() {
                    let val = if neg { -f } else { f };
                    return Ok(crate::vm::Vm::number_to_value(val).to_bits());
                }
            }
        }
        let pi_bits = vm.cur_realm.builtin_fn_bits[crate::ic::BuiltinId::ParseInt.index()];
        if pi_bits != 0 {
            let pi_val = JsValue::from_bits(pi_bits);
            if let Some(h) = pi_val.as_handle()
                && let Some(id) = vm.heap.native_fn(h)
                && let Some(&NativeCallable::Builtin(f, _)) = vm.natives.get(id.0 as usize)
            {
                let args_buf = [str_val, radix_val];
                let args: &[JsValue] = if radix_is_undef {
                    &args_buf[..1]
                } else {
                    &args_buf[..2]
                };
                let root_mark = vm.save_roots();
                let res = f(vm, JsValue::undefined(), args);
                vm.restore_roots(root_mark);
                return Ok(res?.to_bits());
            }
        }
        if let Some(pi_val) = vm.cur_realm.globals.get("parseInt").copied() {
            let args_buf = [str_val, radix_val];
            let args: &[JsValue] = if radix_is_undef {
                &args_buf[..1]
            } else {
                &args_buf[..2]
            };
            return Ok(vm.call_value(pi_val, JsValue::undefined(), args)?.to_bits());
        }
        Ok(JsValue::from_f64(f64::NAN).to_bits())
    })
}

/// Fast path + full spec fallback for `Array.isArray(val)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_is_array(ctx: *mut JitContext, val_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_array_is_array");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let val = JsValue::from_bits(val_bits);
        let Some(h) = val.as_handle() else {
            return Ok(JsValue::from_bool(false).to_bits());
        };
        if h.kind() == HeapKind::Array {
            return Ok(JsValue::from_bool(true).to_bits());
        }
        if h.kind() != HeapKind::Proxy {
            return Ok(JsValue::from_bool(false).to_bits());
        }
        Ok(crate::builtins::array_is_array(vm, JsValue::undefined(), &[val])?.to_bits())
    })
}

/// Fast path + full spec fallback for `Object.prototype.hasOwnProperty(key)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_has_own_prop(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
) -> u64 {
    record_rt_call_ctx(ctx, "jit_has_own_prop");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let obj_val = JsValue::from_bits(obj_bits);
        let key_val = JsValue::from_bits(key_bits);
        if let Some(oh) = obj_val.as_handle().filter(|h| h.kind() == HeapKind::Object)
            && vm.heap.obj(oh).is_some_and(|o| !o.has_host_data())
            && let Some(kh) = key_val.as_handle().filter(|h| h.kind() == HeapKind::String)
        {
            let _ = vm.heap.flatten_string(kh);
            if let Some(s) = vm.heap.as_str(key_val) {
                let s_ref = s.as_ref();
                if Some(oh) == vm.cur_realm.global_this.as_handle()
                    && crate::vm::Vm::lazy_builtin_bit(s_ref) != 0
                {
                    let owned = s_ref.to_string();
                    vm.ensure_lazy_global(&owned)?;
                }
                if let Some(s) = vm.heap.as_str(key_val) {
                    let s_ref = s.as_ref();
                    let pk = vm.shapes.atoms.lookup_key(s_ref);
                    let found = !matches!(
                        vm.own_property_of_handle(oh, s_ref, pk),
                        crate::vm::OwnPropLookup::Absent
                    );
                    return Ok(JsValue::from_bool(found).to_bits());
                }
            }
        }
        Ok(crate::builtins::obj_proto_has_own_property(vm, obj_val, &[key_val])?.to_bits())
    })
}

/// Leaf fast path for `Object.prototype.hasOwnProperty.call(obj, key)`.
/// Bypasses `with_ctx_vm_rooted`; returns `TAG_EMPTY` on any non-fast case.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_has_own_prop_call(
    ctx: *mut JitContext,
    obj_bits: u64,
    key_bits: u64,
) -> u64 {
    let empty = JsValue::empty().to_bits();
    if ctx.is_null() {
        return empty;
    }
    // SAFETY: `ctx` and `(*ctx).vm` remain live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return empty;
    }
    // SAFETY: the JIT holds no Rust references into `Vm` across this helper call.
    let vm = unsafe { &mut *vm_ptr };
    let Some(oh) = JsValue::from_bits(obj_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::Object)
    else {
        return empty;
    };
    if Some(oh) == vm.cur_realm.global_this.as_handle() {
        return empty;
    }
    let Some(obj_info) = vm
        .heap
        .obj(oh)
        .filter(|o| !o.has_host_data())
        .map(|o| (o.is_dict(), o.shape(), !o.frozen() && !o.is_prototype()))
    else {
        return empty;
    };
    let (is_dict, shape, allow_writable) = obj_info;
    let Some(kh) = JsValue::from_bits(key_bits)
        .as_handle()
        .filter(|h| h.kind() == HeapKind::String)
    else {
        return empty;
    };
    let atom = vm.heap.string_cached_atom(kh);
    if let Some(atom) = atom {
        let prop_key = crate::atom::PropertyKey::String(atom);
        if !is_dict {
            if let Some(slot_idx) = vm.shapes.lookup_key(shape, prop_key) {
                vm.record_mega_prop_own(shape, atom, slot_idx, allow_writable);
                return JsValue::from_bool(true).to_bits();
            }
            vm.record_mega_prop_absent(shape, atom);
            return JsValue::from_bool(false).to_bits();
        }
        let found = !matches!(
            vm.own_property_of_handle(oh, "", Some(prop_key)),
            crate::vm::OwnPropLookup::Absent
        );
        return JsValue::from_bool(found).to_bits();
    }
    let Some(pk) = vm
        .heap
        .string_as_flat_str(kh)
        .map(|s| vm.shapes.atoms.lookup_key(s))
    else {
        return empty;
    };
    if let Some(crate::atom::PropertyKey::String(atom)) = pk {
        vm.heap.set_string_cached_atom(kh, atom);
        if !is_dict {
            let prop_key = crate::atom::PropertyKey::String(atom);
            if let Some(slot_idx) = vm.shapes.lookup_key(shape, prop_key) {
                vm.record_mega_prop_own(shape, atom, slot_idx, allow_writable);
                return JsValue::from_bool(true).to_bits();
            }
            vm.record_mega_prop_absent(shape, atom);
            return JsValue::from_bool(false).to_bits();
        }
    }
    if let Some(s) = vm.heap.string_as_flat_str(kh) {
        let found = !matches!(
            vm.own_property_of_handle(oh, s, pk),
            crate::vm::OwnPropLookup::Absent
        );
        return JsValue::from_bool(found).to_bits();
    }
    empty
}

/// Fast path + full spec fallback for 1-arg `String(val)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_string_ctor_1(ctx: *mut JitContext, val_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_string_ctor_1");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let val = JsValue::from_bits(val_bits);
        if let Some(h) = val.as_handle() {
            if h.kind() == HeapKind::String {
                return Ok(val_bits);
            }
            if h.kind() == HeapKind::Symbol {
                let s = vm.format_value(val);
                if vm.needs_gc_safepoint() {
                    vm.gc_safepoint()?;
                }
                return Ok(vm.heap.alloc_string(s)?.to_bits());
            }
        }
        if let Some(n) = val.as_int() {
            let mut buf = [0u8; 12];
            let bytes = format_i32_stack(n, &mut buf);
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            return Ok(JsValue::from_handle(vm.heap.alloc_inline_ascii(bytes)?).to_bits());
        }
        if let Some(b) = val.as_bool() {
            let bytes: &[u8] = if b { b"true" } else { b"false" };
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            return Ok(JsValue::from_handle(vm.heap.alloc_inline_ascii(bytes)?).to_bits());
        }
        if val.is_null() {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            return Ok(JsValue::from_handle(vm.heap.alloc_inline_ascii(b"null")?).to_bits());
        }
        if val.is_undefined() {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            return Ok(JsValue::from_handle(vm.heap.alloc_inline_ascii(b"undefined")?).to_bits());
        }
        let s = vm.to_js_string(val)?;
        if vm.needs_gc_safepoint() {
            vm.gc_safepoint()?;
        }
        Ok(vm.heap.alloc_string(s)?.to_bits())
    })
}

/// Allocates an empty dense JS array with initial capacity `cap`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_new_dense(ctx: *mut JitContext, cap: u32) -> u64 {
    record_rt_call_ctx(ctx, "jit_array_new_dense");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        if vm.needs_gc_safepoint() {
            vm.gc_safepoint()?;
        }
        let h = vm.heap.alloc_array(Vec::with_capacity(cap as usize))?;
        Ok(JsValue::from_handle(h).to_bits())
    })
}

/// Returns `1` if `arr_bits` is an ordinary Array whose prototype is `Array.prototype`
/// with no indexed properties, no own `"constructor"` property, and default `Symbol.species`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_array_species_ok(ctx: *mut JitContext, arr_bits: u64) -> u32 {
    record_rt_call_ctx(ctx, "jit_array_species_ok");
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: `ctx` and `(*ctx).vm` stay live for this synchronous call.
    let vm_ptr = unsafe { (*ctx).vm };
    if vm_ptr.is_null() {
        return 0;
    }
    // SAFETY: the JIT never holds a Rust reference to `Vm` across a helper call.
    let vm = unsafe { &*vm_ptr };
    u32::from(array_species_ok_inner(vm, arr_bits))
}

/// Allocates an empty `Map` (`new Map()`).
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_new_map_0(ctx: *mut JitContext) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_map_0");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        if vm.needs_gc_safepoint() {
            vm.gc_safepoint()?;
        }
        let h = vm.heap.alloc_empty_map()?;
        Ok(JsValue::from_handle(h).to_bits())
    })
}

/// Fast path + full spec fallback for 1-arg `new Array(len)`.
#[allow(clippy::not_unsafe_ptr_arg_deref)]
pub(crate) extern "C" fn jit_new_array_1(ctx: *mut JitContext, len_bits: u64) -> u64 {
    record_rt_call_ctx(ctx, "jit_new_array_1");
    let empty = JsValue::empty().to_bits();
    with_ctx_vm_rooted(ctx, empty, |vm, _fi, _pid| {
        let arg = JsValue::from_bits(len_bits);
        if let Some(n) = arg.as_int()
            && (0..=65536).contains(&n)
        {
            if vm.needs_gc_safepoint() {
                vm.gc_safepoint()?;
            }
            let len = n as usize;
            vm.heap.check_budget(len.saturating_mul(8))?;
            let h = vm.heap.alloc_holey_array(len)?;
            return Ok(JsValue::from_handle(h).to_bits());
        }
        let ctor_bits = vm.cur_realm.builtin_fn_bits[crate::ic::BuiltinId::ArrayCtor.index()];
        let ctor = if ctor_bits != 0 {
            JsValue::from_bits(ctor_bits)
        } else {
            vm.cur_realm
                .globals
                .get("Array")
                .copied()
                .unwrap_or(JsValue::undefined())
        };
        Ok(vm.exec_new(ctor, &[arg])?.to_bits())
    })
}

#[cfg(all(test, feature = "jit"))]
mod tests {
    use crate::{EcmaResult, Realm, VmConfig};

    #[test]
    fn jit_alloc_loop_triggers_gc_under_tight_heap() -> EcmaResult<()> {
        let cfg = VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..VmConfig::default()
        };
        let mut rt = Realm::with_config(cfg)?;
        let src = r#"
            let sink = null;
            function churn() {
                let sum = 0;
                for (let i = 0; i < 50000; i++) {
                    const o = { a: i, b: i + 1 };
                    sink = o;
                    const arr = [o.a, o.b];
                    sum += arr[0] + arr[1];
                }
                return sum;
            }
            churn();
        "#;
        let val = rt.eval(src)?;
        let expected: f64 = (0..50_000_i64).map(|i| (2 * i + 1) as f64).sum();
        assert_eq!(val.as_number(), Some(expected));
        assert!(rt.stats().gc_runs > 0, "expected GC to run under 2 MiB cap");
        Ok(())
    }

    #[test]
    fn jit_call_roots_args_across_mid_call_gc() -> EcmaResult<()> {
        let cfg = VmConfig {
            max_heap_bytes: 2 * 1024 * 1024,
            ..VmConfig::default()
        };
        let mut rt = Realm::with_config(cfg)?;
        let src = r#"
            function forceGcAndRead(a, b) {
                for (let j = 0; j < 2000; j++) {
                    const tmp = { x: j, y: [j, j + 1] };
                    void tmp;
                }
                return this.tag + a.v + b.w;
            }
            function driver() {
                let total = 0;
                for (let i = 0; i < 500; i++) {
                    const receiver = { tag: i };
                    const arg1 = { v: i * 2 };
                    const arg2 = { w: i * 3 };
                    total += forceGcAndRead.call(receiver, arg1, arg2);
                }
                return total;
            }
            driver();
        "#;
        let val = rt.eval(src)?;
        let expected: f64 = (0..500_i64).map(|i| (i + 2 * i + 3 * i) as f64).sum();
        assert_eq!(val.as_number(), Some(expected));
        assert!(
            rt.stats().gc_runs > 0,
            "expected GC to run during mid-call pressure"
        );
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    extern "C" fn gc_with_stack_anchor_trampoline(vm: *mut crate::vm::Vm, top: usize) {
        // SAFETY: called synchronously from `test_keep_in_r12_and_collect` with a valid `&mut Vm`.
        let vm = unsafe { &mut *vm };
        let prev = vm.jit_stack_top;
        vm.jit_stack_top = top;
        let _ = vm.collect_garbage_auto();
        let _ = vm.collect_garbage();
        vm.jit_stack_top = prev;
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn test_keep_in_r12_and_collect(vm: &mut crate::vm::Vm, word: u64) {
        let anchor = 0u64;
        let top = (&raw const anchor) as usize;
        unsafe {
            std::arch::asm!(
                "push r12",
                "sub rsp, 8",
                "mov r12, {w}",
                "call {gc_fn}",
                "add rsp, 8",
                "pop r12",
                w = in(reg) word,
                gc_fn = sym gc_with_stack_anchor_trampoline,
                in("rdi") vm as *mut crate::vm::Vm,
                in("rsi") top,
                clobber_abi("C"),
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn conservative_gc_keeps_cell_in_callee_saved_register() -> crate::error::EcmaResult<()> {
        let mut realm = crate::Realm::new()?;
        let vm = realm.vm_mut();
        let obj = vm.heap.alloc_object(None)?;
        let cell = obj.index();
        let bits = crate::value::JsValue::from_handle(obj).to_bits();
        test_keep_in_r12_and_collect(vm, bits);
        assert!(
            vm.heap.gc().is_live(cell),
            "cell alive only in callee-saved register must survive minor and full GC"
        );
        let _ = vm.collect_garbage();
        assert!(
            !vm.heap.gc().is_live(cell),
            "unreferenced cell should be reclaimed after register is restored"
        );
        Ok(())
    }
}

/// Conservatively scans native stack words in `[sp, stack_top)` plus callee-saved registers
/// for live GC handles, interior arena pointers, and raw cell indices.
#[inline(never)]
pub(crate) fn scan_jit_native_stack(
    stack_top: usize,
    heap: &crate::heap::Heap,
    f: &mut impl FnMut(&'static str, JsValue),
) {
    let mut saved_regs = [0u64; 12];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "mov [{arr} + 0], rbx",
            "mov [{arr} + 8], rbp",
            "mov [{arr} + 16], r12",
            "mov [{arr} + 24], r13",
            "mov [{arr} + 32], r14",
            "mov [{arr} + 40], r15",
            arr = in(reg) saved_regs.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "stp x19, x20, [{arr}, #0]",
            "stp x21, x22, [{arr}, #16]",
            "stp x23, x24, [{arr}, #32]",
            "stp x25, x26, [{arr}, #48]",
            "stp x27, x28, [{arr}, #64]",
            "str x29, [{arr}, #80]",
            arr = in(reg) saved_regs.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        std::hint::black_box(&mut saved_regs);
    }
    let (arena_base, arena_end, max_cell_words) = heap.stack_scan_bounds();
    let sp = (&raw const saved_regs) as usize;
    if sp < stack_top && stack_top - sp <= 16 * 1024 * 1024 {
        let mut addr = sp & !7;
        let end = stack_top & !7;
        while addr < end {
            // SAFETY: `[sp, stack_top)` is a valid contiguous range of the current thread's
            // native stack between this frame's local buffer and the outermost JIT entry anchor.
            let word = unsafe { (addr as *const u64).read_unaligned() };
            heap.find_live_handle_for_stack_word_fast(
                word,
                arena_base,
                arena_end,
                max_cell_words,
                &mut |h| {
                    f("jit_native_stack", JsValue::from_handle(h));
                },
            );
            addr += 8;
        }
    }
}

/// Conservatively scans exact native JIT stack segments `(entry_sp, pause_sp)` plus
/// callee-saved registers, skipping interleaved Rust `run_frame_loop` frames.
#[inline(never)]
pub(crate) fn scan_jit_native_stack_segments(
    segments: &[(usize, usize)],
    heap: &crate::heap::Heap,
    f: &mut impl FnMut(&'static str, JsValue),
) {
    let mut saved_regs = [0u64; 12];
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::asm!(
            "mov [{arr} + 0], rbx",
            "mov [{arr} + 8], rbp",
            "mov [{arr} + 16], r12",
            "mov [{arr} + 24], r13",
            "mov [{arr} + 32], r14",
            "mov [{arr} + 40], r15",
            arr = in(reg) saved_regs.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "stp x19, x20, [{arr}, #0]",
            "stp x21, x22, [{arr}, #16]",
            "stp x23, x24, [{arr}, #32]",
            "stp x25, x26, [{arr}, #48]",
            "stp x27, x28, [{arr}, #64]",
            "str x29, [{arr}, #80]",
            arr = in(reg) saved_regs.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        std::hint::black_box(&mut saved_regs);
    }
    let (arena_base, arena_end, max_cell_words) = heap.stack_scan_bounds();
    for word in saved_regs {
        heap.find_live_handle_for_stack_word_fast(
            word,
            arena_base,
            arena_end,
            max_cell_words,
            &mut |h| {
                f("jit_native_stack", JsValue::from_handle(h));
            },
        );
    }
    let cur_sp = (&raw const saved_regs) as usize;
    for &(entry_sp, pause_sp) in segments {
        let low = if pause_sp != 0 { pause_sp } else { cur_sp };
        if low < entry_sp && entry_sp - low <= 16 * 1024 * 1024 {
            let mut addr = low & !7;
            let end = entry_sp & !7;
            while addr < end {
                // SAFETY: `[low, entry_sp)` is a valid contiguous range of the current thread's
                // native stack for an active or paused JIT segment.
                let word = unsafe { (addr as *const u64).read_unaligned() };
                heap.find_live_handle_for_stack_word_fast(
                    word,
                    arena_base,
                    arena_end,
                    max_cell_words,
                    &mut |h| {
                        f("jit_native_stack", JsValue::from_handle(h));
                    },
                );
                addr += 8;
            }
        }
    }
}
