//! Optional Cranelift-backed native JIT compiler and W^X executable memory manager.
//!
//! # Raw Pointers Held Across VM/GC Calls
//!
//! Compiled code (Cranelift Tier-2 and x86-64 Baseline) reads and writes several raw
//! pointers stored in [`JitContext`], inline-cache slots, or baked machine-code
//! immediates. Every pointer below must stay valid across any intervening VM helper call:
//!
//! | Pointer | Owner | Invalidated By | Guard / Refresh Rule |
//! | --- | --- | --- | --- |
//! | `GlobalIcSlot::var_cell_ptr` | Arena inline or overflow slot cell of realm 0 `globalThis` (never `DictProperties::entries`) | Any `Heap` storage growth/move/free, dict transition, shape/attr/accessor/proto/freeze change on a marked global cell, or GC | Guarded by `Heap::global_struct_epoch` (bumped inside `Heap` on every structural mutation of a marked global cell and on GC); `globalThis` and its overflow cell are remembered before minor GC so direct stores need no barrier; verified before every read and write under `ic-check` |
//! | `JitContext::global_ics_ptr` & `DirectCallTarget::global_ics_ptr` | `Vm::proto_global_ic[proto_id]` (`Vec<GlobalIcSlot>`) | Row resize in `jit_get_global`/`jit_set_global` | Refreshed in `with_ctx_vm_rooted` and resume paths |
//! | `JitContext::global_lex_ptr` | `Vm::global_lex_tables[realm].cells` (`Vec<GlobalLexCell>`) | New top-level `let`/`const`/`class` reallocating `cells` or realm switch | Refreshed in `with_ctx_vm_rooted` and `sync_jit_ctx_global_lex` |
//! | `JitContext::global_dict_entries_ptr` | `Box<DictProperties>::entries` for realm 0 `globalThis` | Dict growth or conversion | Refreshed in `with_ctx_vm_rooted` + bounds-checked by `global_dict_entries_len` + `Heap::global_struct_epoch` |
//! | `JitContext::regs_ptr` & `reg_stack_base_ptr` | `Vm::reg_stack` | Register stack growth | Refreshed in `with_ctx_vm_rooted` and Baseline `reload_cached_ptrs` |
//! | `JitContext::fast_meta_ptr`, `inline_slots_ptr`, `slot_gen_ptr` | `Heap` side slabs | Slab growth | Refreshed in `with_ctx_vm_rooted` and Baseline `reload_cached_ptrs` |
//! | `JitContext::direct_targets_ptr` | `Vm::jit_direct_targets` | `Vec` growth | Refreshed in `with_ctx_vm_rooted` |
//! | `JitContext::frame_stack` | `Vm::frames` raw header | Frame stack resize | Updated at JIT entry; never reallocated during direct JIT calls |
//! | `JitContext::arena_base` | `Heap` GC arena | `Vm` drop | Reloaded from `ctx`; non-moving arena |
//! | `JitContext::mega_prop_cache_ptr`, `ascii_chars_ptr`, `stop_word_ptr`, `helpers`, `global_epoch_ptr`, `global_struct_epoch_ptr`, `for_in_ver_ptr`, `array_props_len_ptr`, `iteration_intact_ptr`, `alloc.*` | `Vm` / `Heap` / `'static` | `Vm` drop | Fixed-address fields or `'static` |
//! | `JitContext::scalar_repl_ver_ptr`, `string_proto_ver_ptr`, `fast_array_iters_ptr` | `Vm::cur_realm` | Realm switch | Set at JIT entry; direct calls check `realm_index` |
//! | `LiveProtoIc` base (`iconst`) & `LiveProtoIc::cell_ptr` | `FunctionProto::live_proto_ics` (`Box<[LiveProtoIc]>`) & `Arc<ValidityCell>` | Replacing/dropping `live_proto_ics` while compiled code runs | Fixed-size `Box` updated in place; bg compile checks base stability |
//! | Baked `ValidityCell::version_ptr()` (`iconst`) | `CompiledNativeFn::validity_cells` (`Box<[Arc<ValidityCell>]>`) | Dropping compiled function | Pinned by `CompiledNativeFn::validity_cells` for code lifetime |
//! | `DictReadIc::dict_ptr` (`iconst`) | `Box<DictProperties>` in `Heap::side_tables().dict_props` | GC collecting object or leaving dict mode | GC sweep clears `proto.dict_read_ics` and invalidates compiled code |
//! | `OBJ_INLINE_OFFSET` on `DICT_MODE` `Object` cells | `Box<DictProperties>` in `Heap::side_tables().dict_props` | GC collecting object | Valid while cell is live; `Box<DictProperties>` never moves and is freed only when the cell is swept |
//! | `DirectCallTarget::fn_ptr` / `construct_fn_ptr` | `ExecMem` in `Vm::jit_table` | Eviction / GC invalidation | Loaded fresh from `direct_targets_ptr` per call; nulled on eviction |
//! | `SharedBaselineStubs` | Process-wide `LazyLock<Option<SharedBaselineStubs>>` | Never | Immutable `'static` RX mapping |

#[cfg(feature = "jit")]
pub mod baseline;
#[cfg(feature = "jit")]
pub mod bg;
pub mod cranelift;
pub mod exec_mem;
#[cfg(feature = "jit")]
mod ir;
pub mod opt;
pub mod perf_map;
pub mod runtime;

#[cfg(feature = "jit")]
pub use baseline::compile_baseline;
pub use cranelift::{
    CallSiteEntry, CompileOutcome, CompiledNativeFn, DeoptFrame, DeoptKind, DeoptSite,
    JIT_STATUS_BAILOUT, JIT_STATUS_ERROR, JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_BOOL,
    JIT_STATUS_OK_INT, JIT_STATUS_OK_UNDEF, JitCompiler, JitOutcome,
};
pub use exec_mem::{
    AllocError, CodeArena, ExecMem, MAX_JIT_CODE_BYTES, probe_wx_support, total_jit_code_bytes,
};
pub use runtime::{
    DEFAULT_JIT_HELPERS, JitAllocState, JitContext, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_ERROR,
    SINGLE_OP_OK, SINGLE_OP_RETURN, SavedJitEntry,
};

/// Observed runtime shape, element, and key feedback for a `GetIndex` or `SetIndex` bytecode PC.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IndexFeedback(u16);

impl IndexFeedback {
    /// Array with inline elements (`FAST_META_INLINE_ARRAY`).
    pub const OBJ_INLINE_ARRAY: Self = Self(1 << 0);
    /// Long dense array (`FAST_META_ARRAY`).
    pub const OBJ_DENSE_ARRAY: Self = Self(1 << 1);
    /// `Float64Array` (`FAST_META_TA_F64`).
    pub const OBJ_TYPED_F64: Self = Self(1 << 2);
    /// Any other fast `TypedArray` (`FAST_META_TA_*` except `F64`).
    pub const OBJ_TYPED_OTHER: Self = Self(1 << 3);
    /// Plain object, string, proxy, sparse/dict array, primitive, etc.
    pub const OBJ_OTHER: Self = Self(1 << 4);
    /// Element value is a 32-bit signed integer.
    pub const ELEM_I32: Self = Self(1 << 5);
    /// Element value is a floating-point number.
    pub const ELEM_F64: Self = Self(1 << 6);
    /// Element value is boxed (non-number, string, object, hole/undefined, etc.).
    pub const ELEM_BOXED: Self = Self(1 << 7);
    /// Key is a non-negative integer array index.
    pub const KEY_INT: Self = Self(1 << 8);
    /// Key is a string.
    pub const KEY_STRING: Self = Self(1 << 9);
    /// Key is negative, out-of-bounds, non-integer float, symbol, or object.
    pub const KEY_OTHER: Self = Self(1 << 10);
    /// A `CheckSeq` / `LoadSeqElement` / `StoreSeqElement` guard deoptimized at this PC.
    pub const SEQ_FAILED: Self = Self(1 << 11);

    /// Inserts all bits in `other` into `self`.
    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    /// Returns `true` if all bits in `other` are set in `self`.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if no feedback bits have been recorded.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` if an integer index key was observed.
    #[inline]
    pub const fn has_int_key(self) -> bool {
        self.contains(Self::KEY_INT)
    }

    /// Returns `true` if a string key was observed.
    #[inline]
    pub const fn has_string_key(self) -> bool {
        self.contains(Self::KEY_STRING)
    }

    /// Returns `true` if a non-index/non-string key was observed.
    #[inline]
    pub const fn has_other_key(self) -> bool {
        self.contains(Self::KEY_OTHER)
    }

    /// Returns `true` if a non-sequence object or primitive was observed.
    #[inline]
    pub const fn has_other_obj(self) -> bool {
        self.contains(Self::OBJ_OTHER)
    }

    /// Returns `true` if an inline array or any fast TypedArray was observed.
    #[inline]
    pub const fn has_inline_or_typed(self) -> bool {
        (self.0 & (Self::OBJ_INLINE_ARRAY.0 | Self::OBJ_TYPED_F64.0 | Self::OBJ_TYPED_OTHER.0)) != 0
    }

    /// Returns `true` if a non-i32 element (`ELEM_F64` or `ELEM_BOXED`) was observed.
    #[inline]
    pub const fn has_non_i32_elem(self) -> bool {
        (self.0 & (Self::ELEM_F64.0 | Self::ELEM_BOXED.0)) != 0
    }

    /// Returns `true` if a `CheckSeq` / `LoadSeqElement` / `StoreSeqElement` guard failed.
    #[inline]
    pub const fn seq_failed(self) -> bool {
        self.contains(Self::SEQ_FAILED)
    }
}

/// Records a function `proto_id` embedded as a constant in generated machine code.
#[inline]
pub(crate) fn record_embedded_proto_id(list: &mut Vec<u32>, proto_id: u32) {
    if proto_id != u32::MAX && !list.contains(&proto_id) {
        list.push(proto_id);
    }
}
