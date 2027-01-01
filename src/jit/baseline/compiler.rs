//! Single-pass linear baseline JIT compiler (Sparkplug-style).

use crate::bytecode::{FunctionProto, OpCode};
use crate::jit::CodeArena;
use crate::jit::cranelift::{CompileOutcome, CompiledNativeFn};

/// Compiles `proto` with the fast single-pass baseline emitter, returning `None`
/// on unsupported targets or ineligible prototypes.
pub fn compile_baseline(
    proto: &FunctionProto,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> Option<CompiledNativeFn> {
    compile_baseline_checked(proto, extra_boxed, arena).ok()
}

/// Compiles `proto` with the baseline emitter, distinguishing capacity exhaustion.
pub fn compile_baseline_checked(
    proto: &FunctionProto,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> CompileOutcome<CompiledNativeFn> {
    compile_baseline_for_proto_checked(proto, u32::MAX, extra_boxed, arena)
}

thread_local! {
    static LAST_BASELINE_PANIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(target_arch = "x86_64")]
static SHARED_STUBS_START: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(target_arch = "x86_64")]
static SHARED_STUBS_END: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Returns the `(start, end)` address range of the shared Baseline JIT stubs page, if initialized.
#[inline]
pub(crate) fn shared_baseline_stubs_range() -> Option<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    {
        let start = SHARED_STUBS_START.load(std::sync::atomic::Ordering::Acquire);
        let end = SHARED_STUBS_END.load(std::sync::atomic::Ordering::Acquire);
        if start != 0 && end > start {
            Some((start, end))
        } else {
            None
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        None
    }
}

/// Returns and clears whether the most recent baseline compile on this thread caught a panic.
#[inline]
pub fn take_last_baseline_panic() -> bool {
    LAST_BASELINE_PANIC.with(|c| c.replace(false))
}

/// Compiles `proto` with the baseline emitter, recording `proto_id` in its prologue
/// so direct calls can rely on the callee to populate `ctx.proto_id`.
pub fn compile_baseline_for_proto_checked(
    proto: &FunctionProto,
    proto_id: u32,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> CompileOutcome<CompiledNativeFn> {
    LAST_BASELINE_PANIC.with(|c| c.set(false));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(target_arch = "x86_64")]
        {
            x86_64_impl::compile_baseline_x64(proto, proto_id, extra_boxed, arena, None)
        }
        #[cfg(target_arch = "aarch64")]
        {
            let Some((bytes, call_sites)) =
                super::arm64::compile_baseline_arm64_bytes(proto, proto_id, extra_boxed)
            else {
                return CompileOutcome::Unsupported;
            };
            let boxed_regs = crate::jit::cranelift::collect_boxed_regs(proto, extra_boxed);
            CompiledNativeFn::from_bytes_checked(
                &bytes,
                usize::from(proto.param_count),
                boxed_regs,
                arena,
            )
            .map(|f| {
                f.with_proto_id(proto_id)
                    .with_call_sites(call_sites, Vec::new())
            })
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            let _ = (proto, proto_id, extra_boxed, arena);
            CompileOutcome::Unsupported
        }
    }));
    match res {
        Ok(outcome) => outcome,
        Err(_) => {
            LAST_BASELINE_PANIC.with(|c| c.set(true));
            CompileOutcome::Unsupported
        }
    }
}

/// Compiles `proto` for on-stack replacement starting at bytecode offset `entry_pc`.
/// Returns `None` on non-`x86_64` targets or ineligible prototypes.
pub fn compile_baseline_osr(
    proto: &FunctionProto,
    entry_pc: usize,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> Option<CompiledNativeFn> {
    compile_baseline_osr_checked(proto, entry_pc, extra_boxed, arena).ok()
}

/// Compiles `proto` for OSR with the baseline emitter, distinguishing capacity exhaustion.
pub fn compile_baseline_osr_checked(
    proto: &FunctionProto,
    entry_pc: usize,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> CompileOutcome<CompiledNativeFn> {
    LAST_BASELINE_PANIC.with(|c| c.set(false));
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        #[cfg(target_arch = "x86_64")]
        {
            x86_64_impl::compile_baseline_x64(proto, u32::MAX, extra_boxed, arena, Some(entry_pc))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (proto, entry_pc, extra_boxed, arena);
            CompileOutcome::Unsupported
        }
    }));
    match res {
        Ok(outcome) => outcome,
        Err(_) => {
            LAST_BASELINE_PANIC.with(|c| c.set(true));
            CompileOutcome::Unsupported
        }
    }
}

pub(super) fn touches_boxed(op: OpCode, boxed: &[u16]) -> bool {
    if boxed.is_empty() {
        return false;
    }
    let has = |r: u16| boxed.binary_search(&r).is_ok();
    match op {
        OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadConst { dst, .. }
        | OpCode::LoadThis { dst }
        | OpCode::NewObject { dst }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::SetGlobal { src: dst, .. }
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::StoreCtx { src: dst, .. }
        | OpCode::StoreCtxChecked { src: dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::DecLocal { dst }
        | OpCode::Return { src: dst }
        | OpCode::JumpIfFalse { cond: dst, .. }
        | OpCode::JumpIfTrue { cond: dst, .. }
        | OpCode::JumpIfUndef { val: dst, .. }
        | OpCode::JumpIfNullish { val: dst, .. }
        | OpCode::MakeClosure { dst, .. }
        | OpCode::PushTry { catch_reg: dst, .. } => has(dst),
        OpCode::Move { dst, src }
        | OpCode::ToNumeric { dst, src }
        | OpCode::Not { dst, src }
        | OpCode::Pos { dst, src }
        | OpCode::Neg { dst, src }
        | OpCode::Typeof { dst, src }
        | OpCode::GetPropIc { dst, obj: src, .. }
        | OpCode::GetSuperBase { dst, home: src }
        | OpCode::SetPropIc {
            obj: dst, val: src, ..
        }
        | OpCode::DefineOwnPropIc {
            obj: dst, val: src, ..
        }
        | OpCode::ObjectSpread { dst, src } => has(dst) || has(src),
        OpCode::ObjectKeys { dst, obj, snap } => {
            has(dst) || has(obj) || (snap != u16::MAX && (has(snap) || has(snap.saturating_add(1))))
        }
        OpCode::Add { dst, a, b }
        | OpCode::AddInt { dst, a, b }
        | OpCode::Sub { dst, a, b }
        | OpCode::Mul { dst, a, b }
        | OpCode::Div { dst, a, b }
        | OpCode::BitOr { dst, a, b }
        | OpCode::BitAnd { dst, a, b }
        | OpCode::BitXor { dst, a, b }
        | OpCode::Lt { dst, a, b }
        | OpCode::LessInt { dst, a, b }
        | OpCode::LtEq { dst, a, b }
        | OpCode::Gt { dst, a, b }
        | OpCode::GtEq { dst, a, b }
        | OpCode::StrictEq { dst, a, b }
        | OpCode::StrictNe { dst, a, b }
        | OpCode::EqEq { dst, a, b }
        | OpCode::BangEq { dst, a, b }
        | OpCode::ForInHasKey {
            dst,
            obj: a,
            key: b,
            ..
        }
        | OpCode::GetIndex {
            dst,
            obj: a,
            key: b,
        }
        | OpCode::SetIndex {
            obj: dst,
            key: a,
            val: b,
        }
        | OpCode::DefineOwnIndex {
            obj: dst,
            key: a,
            val: b,
        } => has(dst) || has(a) || has(b),
        OpCode::PrepareIndexKey { obj: a, key: b } => has(a) || has(b),
        OpCode::GetSuperProp {
            dst,
            base,
            key,
            receiver,
        } => has(dst) || has(base) || has(key) || has(receiver),
        OpCode::SetSuperProp {
            dst,
            base,
            key,
            val,
            receiver,
        } => has(dst) || has(base) || has(key) || has(val) || has(receiver),
        OpCode::Call {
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
        } => has(dst) || has(callee) || (0..argc).any(|i| has(base.saturating_add(i))),
        OpCode::NewArray { dst, start, count } => {
            has(dst) || (0..count).any(|i| has(start.saturating_add(i)))
        }
        OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
            ..
        } => {
            has(dst)
                || has(this_reg)
                || has(callee)
                || (0..argc).any(|i| has(base.saturating_add(i)))
        }
        _ => false,
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64_impl {
    use std::mem::offset_of;
    use std::sync::LazyLock;

    use crate::bytecode::{Constant, FunctionProto, OpCode};
    use crate::heap::{
        FAST_META_ARRAY, FAST_META_INLINE_ARRAY, FAST_META_TA_F32, FAST_META_TA_F64,
        FAST_META_TA_I8, FAST_META_TA_I16, FAST_META_TA_I32, FAST_META_TA_U8, FAST_META_TA_U8C,
        FAST_META_TA_U16, FAST_META_TA_U32, FN_BOUND_THIS_OFFSET, FN_FLAG_DIRECT,
        FN_STATE_BOUND_THIS, FN_STATE_OFFSET, FN_STATE_REALM_SHIFT, INLINE_PROP_SLOTS,
    };
    use crate::ic::{BuiltinId, CallTarget, IcState};
    use crate::ic::{GlobalIcSlot, GlobalLexCell};
    use crate::jit::CodeArena;
    use crate::jit::baseline::x64::{Cond, Reg, X64Asm, Xmm};
    use crate::jit::cranelift::{
        CompileOutcome, CompiledNativeFn, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR,
        JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT, collect_boxed_regs,
    };
    use crate::jit::exec_mem::ExecMem;
    use crate::jit::runtime::{
        CONTEXT_OP_POP, CONTEXT_OP_PUSH, DirectCallTarget, JitContext, JitFrame, JitHelpers,
        SINGLE_OP_BAILOUT, SINGLE_OP_OK, SINGLE_OP_RETURN,
    };
    use crate::value::{Handle, HeapKind, JsValue};
    use crate::vm::{FRAME_JIT, FrameStackRaw, GlobalIcEntry, NO_CONTEXT, RuntimeOp};

    const MAX_BASELINE_CODE_LEN: usize = 8192;

    const TAG_MASK: u64 = 0xffff_0000_0000_0000;
    const TAG_BASE_MASK: u64 = 0xfff8_0000_0000_0000;
    const CANONICAL_NAN: u64 = 0x7ff8_0000_0000_0000;
    const TAG_INT: u64 = 0xfff9_0000_0000_0000;
    const TAG_BOOL: u64 = 0xfffa_0000_0000_0000;
    const TAG_NULL: u64 = 0xfffb_0000_0000_0000;
    const TAG_UNDEFINED: u64 = 0xfffc_0000_0000_0000;
    const TAG_HANDLE: u64 = 0xfffd_0000_0000_0000;
    const TAG_EMPTY: u64 = 0xfffe_0000_0000_0000;
    const STRING_HANDLE_PREFIX: u64 = 0xfffd_0000;
    const OBJECT_HANDLE_PREFIX: u64 = 0xfffd_0001;
    const ARRAY_HANDLE_PREFIX: u64 = 0xfffd_0002;
    const FUNCTION_HANDLE_PREFIX: u64 = 0xfffd_0003;
    const SYMBOL_HANDLE_PREFIX: u64 = 0xfffd_0008;
    const TYPED_ARRAY_HANDLE_PREFIX: u64 = 0xfffd_000a;
    const BIGINT_HANDLE_PREFIX: u64 = 0xfffd_0012;

    // Fixed callee-saved register assignments matching the System V ABI contract.
    const CTX: Reg = Reg::Rbx;
    const REGS: Reg = Reg::R12;
    const FAST_META: Reg = Reg::R13;
    const INLINE_SLOTS: Reg = Reg::R14;
    const FUEL: Reg = Reg::R15;

    const OFF_HAS_ERROR: i32 = offset_of!(JitContext, has_error) as i32;
    const OFF_REGS_PTR: i32 = offset_of!(JitContext, regs_ptr) as i32;
    const OFF_FAST_META_PTR: i32 = offset_of!(JitContext, fast_meta_ptr) as i32;
    const OFF_INLINE_SLOTS_PTR: i32 = offset_of!(JitContext, inline_slots_ptr) as i32;
    const OFF_GLOBAL_EPOCH_PTR: i32 = offset_of!(JitContext, global_epoch_ptr) as i32;
    const OFF_GLOBAL_STRUCT_EPOCH_PTR: i32 = offset_of!(JitContext, global_struct_epoch_ptr) as i32;
    const OFF_ARRAY_PROPS_LEN_PTR: i32 = offset_of!(JitContext, array_props_len_ptr) as i32;
    const OFF_OBJECT_PROTO_CLEAN: i32 = offset_of!(JitContext, object_proto_clean) as i32;
    const OFF_TYPEOF_BITS: i32 = offset_of!(JitContext, typeof_bits) as i32;
    const OFF_GLOBAL_ICS_PTR: i32 = offset_of!(JitContext, global_ics_ptr) as i32;
    const OFF_GLOBAL_ICS_LEN: i32 = offset_of!(JitContext, global_ics_len) as i32;
    const OFF_GLOBAL_LEX_PTR: i32 = offset_of!(JitContext, global_lex_ptr) as i32;
    const OFF_GLOBAL_LEX_LEN: i32 = offset_of!(JitContext, global_lex_len) as i32;
    const OFF_GLOBAL_DICT_ENTRIES_PTR: i32 = offset_of!(JitContext, global_dict_entries_ptr) as i32;
    const OFF_GLOBAL_DICT_ENTRIES_LEN: i32 = offset_of!(JitContext, global_dict_entries_len) as i32;
    const OFF_REALM_INDEX: i32 = offset_of!(JitContext, realm_index) as i32;
    const OFF_THIS_BITS: i32 = offset_of!(JitContext, this_bits) as i32;
    const OFF_FUEL: i32 = offset_of!(JitContext, fuel) as i32;
    const OFF_STOP_WORD_PTR: i32 = offset_of!(JitContext, stop_word_ptr) as i32;
    const OFF_OSR_BUDGET: i32 = offset_of!(JitContext, baseline_osr_budget) as i32;
    const OFF_IC_HITS: i32 = offset_of!(JitContext, ic_hits) as i32;
    const OFF_OUT_BITS: i32 = offset_of!(JitContext, out_bits) as i32;
    const OFF_RESUME_PC: i32 = offset_of!(JitContext, resume_pc) as i32;
    const OFF_HELPERS: i32 = offset_of!(JitContext, helpers) as i32;
    const OFF_FAST_STATUS: i32 = offset_of!(JitContext, fast_status) as i32;
    const OFF_JIT_FP: i32 = offset_of!(JitContext, jit_fp) as i32;
    const OFF_CALLER_CALL_PC: i32 = offset_of!(JitContext, caller_call_pc) as i32;
    const OFF_PROTO_ID: i32 = offset_of!(JitContext, proto_id) as i32;
    const OFF_CONTEXT_BITS: i32 = offset_of!(JitContext, context_bits) as i32;
    const OFF_REG_COUNT: i32 = offset_of!(JitContext, reg_count) as i32;
    const OFF_ARENA_BASE: i32 = offset_of!(JitContext, arena_base) as i32;
    const OFF_ARENA_MASK: i32 = offset_of!(JitContext, arena_mask) as i32;
    const OFF_MEGA_PROP_CACHE_PTR: i32 = offset_of!(JitContext, mega_prop_cache_ptr) as i32;
    const OFF_DIRECT_TARGETS_PTR: i32 = offset_of!(JitContext, direct_targets_ptr) as i32;
    const OFF_DIRECT_TARGETS_LEN: i32 = offset_of!(JitContext, direct_targets_len) as i32;
    const OFF_FRAME_STACK: i32 = offset_of!(JitContext, frame_stack) as i32;
    const OFF_REG_STACK_BASE_PTR: i32 = offset_of!(JitContext, reg_stack_base_ptr) as i32;
    const OFF_REG_TOP_PTR: i32 = offset_of!(JitContext, reg_top_ptr) as i32;
    const OFF_REG_STACK_CAP: i32 = offset_of!(JitContext, reg_stack_cap) as i32;
    const OFF_NATIVE_STACK_LIMIT: i32 = offset_of!(JitContext, native_stack_limit) as i32;
    const OFF_GLOBAL_THIS_BITS: i32 = offset_of!(JitContext, global_this_bits) as i32;
    const OFF_FRAME_IDX: i32 = offset_of!(JitContext, frame_idx) as i32;
    const OFF_REG_BASE: i32 = offset_of!(JitContext, reg_base) as i32;

    const SIZE_DIRECT_TARGET: u32 = std::mem::size_of::<DirectCallTarget>() as u32;
    const OFF_DT_FN_PTR: i32 = offset_of!(DirectCallTarget, fn_ptr) as i32;
    const OFF_DT_REG_COUNT: i32 = offset_of!(DirectCallTarget, reg_count) as i32;
    const OFF_DT_PARAM_COUNT: i32 = offset_of!(DirectCallTarget, param_count) as i32;
    const OFF_DT_IS_STRICT: i32 = offset_of!(DirectCallTarget, is_strict) as i32;
    const OFF_DT_HAS_REST: i32 = offset_of!(DirectCallTarget, has_rest) as i32;
    const OFF_DT_USES_NEW_TARGET: i32 = offset_of!(DirectCallTarget, uses_new_target) as i32;
    const OFF_DT_RUNS: i32 = offset_of!(DirectCallTarget, runs) as i32;
    const OFF_DT_RUN_LIMIT: i32 = offset_of!(DirectCallTarget, run_limit) as i32;
    const OFF_DT_GLOBAL_ICS_PTR: i32 = offset_of!(DirectCallTarget, global_ics_ptr) as i32;
    const OFF_DT_GLOBAL_ICS_LEN: i32 = offset_of!(DirectCallTarget, global_ics_len) as i32;

    const SIZE_JIT_FRAME: u32 = std::mem::size_of::<JitFrame>() as u32;
    const OFF_JF_PROTO_ID: i32 = offset_of!(JitFrame, proto_id) as i32;
    const OFF_JF_FLAGS: i32 = offset_of!(JitFrame, flags) as i32;
    const OFF_JF_ARGC: i32 = offset_of!(JitFrame, argc) as i32;
    const OFF_JF_IP: i32 = offset_of!(JitFrame, ip) as i32;
    const OFF_JF_REG_BASE: i32 = offset_of!(JitFrame, reg_base) as i32;
    const OFF_JF_REG_COUNT: i32 = offset_of!(JitFrame, reg_count) as i32;
    const OFF_JF_THIS_VAL: i32 = offset_of!(JitFrame, this_val) as i32;
    const OFF_JF_CALLEE: i32 = offset_of!(JitFrame, callee) as i32;
    const OFF_JF_EXTRAS: i32 = offset_of!(JitFrame, extras) as i32;
    const OFF_JF_CONTEXT: i32 = offset_of!(JitFrame, context) as i32;

    const OFF_FS_PTR: i32 = offset_of!(FrameStackRaw, ptr) as i32;
    const OFF_FS_LEN: i32 = offset_of!(FrameStackRaw, len) as i32;
    const OFF_FS_CAP: i32 = offset_of!(FrameStackRaw, cap) as i32;

    const ARENA_HDR_SHAPE: i32 = 0;
    const ARENA_HDR_STATE: i32 = 5;
    const ARENA_HDR_FLAGS: i32 = 7;
    const ARENA_HDR_PROTO: i32 = 8;
    const ARENA_HDR_STORAGE: i32 = 12;
    const ARENA_OBJ_INLINE_SLOTS: i32 = 16;
    const ARENA_OBJ_SLOT_LEN: i32 = 16 + (INLINE_PROP_SLOTS as i32) * 8;
    const ARENA_HDR_DATA_PTR: i32 = 24;
    const ARENA_CTX_SLOTS: i32 = 16;
    const ARENA_CELL_STATE_OLD: i32 = 2;
    const ARENA_FLAG_FROZEN: u32 = 1 << 1;
    const ARENA_FLAG_IS_PROTOTYPE: u32 = 1 << 2;
    const ARENA_FLAG_DICT_MODE: u32 = 1 << 3;
    const ARENA_FLAG_HOST_COLLECTION_OVERRIDE: u32 = 1 << 5;

    const OFF_MATH_FLOOR: i32 = offset_of!(JitHelpers, math_floor) as i32;
    const OFF_MATH_SIN: i32 = offset_of!(JitHelpers, math_sin) as i32;
    const OFF_MATH_COS: i32 = offset_of!(JitHelpers, math_cos) as i32;
    const OFF_EXEC_SINGLE_OP: i32 = offset_of!(JitHelpers, exec_single_op) as i32;
    const OFF_ADD_SLOW: i32 = offset_of!(JitHelpers, add_slow) as i32;
    const OFF_CONTEXT_OP: i32 = offset_of!(JitHelpers, context_op) as i32;
    const OFF_MAKE_CLOSURE: i32 = offset_of!(JitHelpers, make_closure) as i32;
    const OFF_RUNTIME_OP: i32 = offset_of!(JitHelpers, runtime_op) as i32;
    const OFF_CONSTRUCT: i32 = offset_of!(JitHelpers, construct) as i32;
    const OFF_PUSH_TRY: i32 = offset_of!(JitHelpers, push_try) as i32;
    const OFF_POP_TRY: i32 = offset_of!(JitHelpers, pop_try) as i32;
    const OFF_IS_TRUTHY: i32 = offset_of!(JitHelpers, is_truthy) as i32;
    const OFF_LOAD_CTX: i32 = offset_of!(JitHelpers, load_ctx) as i32;
    const OFF_STORE_CTX: i32 = offset_of!(JitHelpers, store_ctx) as i32;
    const OFF_LOAD_CONST_STR: i32 = offset_of!(JitHelpers, load_const_str) as i32;
    const OFF_GET_GLOBAL: i32 = offset_of!(JitHelpers, get_global) as i32;
    const OFF_SET_GLOBAL: i32 = offset_of!(JitHelpers, set_global) as i32;
    const OFF_GET_PROP: i32 = offset_of!(JitHelpers, get_prop) as i32;
    const OFF_HC_HAS_NAMED: i32 = offset_of!(JitHelpers, hc_has_named) as i32;
    const OFF_SET_PROP: i32 = offset_of!(JitHelpers, set_prop) as i32;
    const OFF_DEFINE_OWN_PROP: i32 = offset_of!(JitHelpers, define_own_prop) as i32;
    const OFF_GET_INDEX: i32 = offset_of!(JitHelpers, get_index) as i32;
    const OFF_SET_INDEX: i32 = offset_of!(JitHelpers, set_index) as i32;
    const OFF_DEFINE_OWN_INDEX: i32 = offset_of!(JitHelpers, define_own_index) as i32;
    const OFF_CALL: i32 = offset_of!(JitHelpers, call) as i32;
    const OFF_CALL_HOST_METHOD: i32 = offset_of!(JitHelpers, call_host_method) as i32;
    const OFF_CALL_FAST_HOST: i32 = offset_of!(JitHelpers, call_fast_host) as i32;
    const OFF_RELEASE_FRAME_EXTRAS: i32 = offset_of!(JitHelpers, release_frame_extras) as i32;
    const OFF_GROW_CALL_BUFFERS: i32 = offset_of!(JitHelpers, grow_call_buffers) as i32;
    const OFF_H_REPORT_DIRECT_CALL_HOT: i32 = offset_of!(JitHelpers, report_direct_call_hot) as i32;
    const OFF_RESUME_CHILD_IN_PLACE: i32 = offset_of!(JitHelpers, resume_child_in_place) as i32;
    const OFF_TYPEOF_VAL: i32 = offset_of!(JitHelpers, typeof_val) as i32;
    const OFF_NEW_OBJECT: i32 = offset_of!(JitHelpers, new_object) as i32;
    const OFF_NEW_ARRAY: i32 = offset_of!(JitHelpers, new_array) as i32;
    const OFF_STR_EQ: i32 = offset_of!(JitHelpers, str_eq) as i32;
    const OFF_BARRIER_CELL: i32 = offset_of!(JitHelpers, barrier_cell) as i32;
    const OFF_INSTANCEOF: i32 = offset_of!(JitHelpers, instanceof) as i32;
    #[cfg(feature = "ic-check")]
    const OFF_IC_CHECK_PROP_HIT: i32 = offset_of!(JitHelpers, ic_check_prop_hit) as i32;
    #[cfg(feature = "ic-check")]
    const OFF_IC_CHECK_GLOBAL_HIT: i32 = offset_of!(JitHelpers, ic_check_global_hit) as i32;
    #[cfg(feature = "ic-check")]
    const OFF_IC_CHECK_GLOBAL_VAR_PTR: i32 = offset_of!(JitHelpers, ic_check_global_var_ptr) as i32;

    const OFF_GIC_E0_EPOCH: i32 =
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, epoch)) as i32;
    const OFF_GIC_E0_VALUE: i32 =
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, value)) as i32;
    const OFF_GIC_E1_EPOCH: i32 =
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, epoch)) as i32;
    const OFF_GIC_E1_VALUE: i32 =
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, value)) as i32;
    const SIZE_GLOBAL_IC: usize = std::mem::size_of::<GlobalIcSlot>();
    const OFF_GIC_LEX_SLOT: i32 = offset_of!(GlobalIcSlot, lex_slot) as i32;
    const OFF_GIC_VAR_WRITABLE: i32 = offset_of!(GlobalIcSlot, var_writable) as i32;
    const OFF_GIC_MISSING_TYPEOF: i32 = offset_of!(GlobalIcSlot, missing_typeof) as i32;
    const OFF_GIC_VAR_CELL_PTR: i32 = offset_of!(GlobalIcSlot, var_cell_ptr) as i32;
    const OFF_GIC_VAR_STRUCT_EPOCH: i32 = offset_of!(GlobalIcSlot, var_struct_epoch) as i32;
    const OFF_GIC_VAR_DICT_IDX: i32 = offset_of!(GlobalIcSlot, var_dict_idx) as i32;
    const DICT_ENTRY_STRIDE: u32 = crate::heap::DictProperties::ENTRY_STRIDE as u32;
    const DICT_ENTRY_VALUE_OFFSET: i32 = crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i32;
    const OFF_LEX_VALUE: i32 = offset_of!(GlobalLexCell, value_bits) as i32;
    const OFF_LEX_INITIALIZED: i32 = offset_of!(GlobalLexCell, initialized) as i32;
    const OFF_LEX_IS_CONST: i32 = offset_of!(GlobalLexCell, is_const) as i32;

    #[inline]
    fn reg_off(reg: u16) -> i32 {
        i32::from(reg) * 8
    }

    #[inline]
    fn reload_cached_ptrs(a: &mut X64Asm) {
        a.mov_rm(REGS, CTX, OFF_REGS_PTR);
        a.mov_rm(FAST_META, CTX, OFF_FAST_META_PTR);
        a.mov_rm(INLINE_SLOTS, CTX, OFF_INLINE_SLOTS_PTR);
        a.mov_rm(FUEL, CTX, OFF_FUEL);
    }

    /// Emits `inc qword ptr [CTX + disp32]` (7 bytes instead of 19).
    #[inline]
    fn emit_inc_ctx_u64(a: &mut X64Asm, disp: i32) {
        // CTX == Reg::Rbx (idx 3): REX.W FF /0 with mod=10 (disp32), rm=3.
        a.code.extend_from_slice(&[0x48, 0xFF, 0x83]);
        a.code.extend_from_slice(&disp.to_le_bytes());
    }

    /// Emits `jmp r10` (3 bytes).
    #[inline]
    fn emit_jmp_r10(a: &mut X64Asm) {
        a.code.extend_from_slice(&[0x41, 0xFF, 0xE2]);
    }

    #[inline]
    fn emit_rex_pair(a: &mut X64Asm, w: bool, reg: Reg, rm: Reg) {
        let rex =
            0x40 | (u8::from(w) << 3) | (((reg as u8) >> 3) & 1) << 2 | (((rm as u8) >> 3) & 1);
        if rex != 0x40 {
            a.code.push(rex);
        }
    }

    #[inline]
    fn emit_mem_disp32_raw(a: &mut X64Asm, reg_field: u8, base: Reg, disp: i32) {
        a.code
            .push(0x80 | ((reg_field & 7) << 3) | ((base as u8) & 7));
        if ((base as u8) & 7) == 4 {
            a.code.push(0x24);
        }
        a.code.extend_from_slice(&disp.to_le_bytes());
    }

    /// `movsx dst_32, byte ptr [base + disp32]` (sign-extends byte to 32-bit, zero-extends to 64-bit).
    #[inline]
    fn emit_movsx_rm8(a: &mut X64Asm, dst: Reg, base: Reg, disp: i32) {
        emit_rex_pair(a, false, dst, base);
        a.code.extend_from_slice(&[0x0F, 0xBE]);
        emit_mem_disp32_raw(a, dst as u8, base, disp);
    }

    /// `movzx dst_32, word ptr [base + disp32]` (zero-extends u16 to 64-bit).
    #[inline]
    fn emit_movzx_rm16(a: &mut X64Asm, dst: Reg, base: Reg, disp: i32) {
        emit_rex_pair(a, false, dst, base);
        a.code.extend_from_slice(&[0x0F, 0xB7]);
        emit_mem_disp32_raw(a, dst as u8, base, disp);
    }

    /// `movsx dst_32, word ptr [base + disp32]` (sign-extends i16 to 32-bit, zero-extends to 64-bit).
    #[inline]
    fn emit_movsx_rm16(a: &mut X64Asm, dst: Reg, base: Reg, disp: i32) {
        emit_rex_pair(a, false, dst, base);
        a.code.extend_from_slice(&[0x0F, 0xBF]);
        emit_mem_disp32_raw(a, dst as u8, base, disp);
    }

    /// `movsd dst_xmm, [base + disp32]` (scalar `f64` load).
    #[inline]
    fn emit_movsd_xm(a: &mut X64Asm, dst: Xmm, base: Reg, disp: i32) {
        a.code.push(0xF2);
        let rex = 0x40 | (((base as u8) >> 3) & 1);
        if rex != 0x40 {
            a.code.push(rex);
        }
        a.code.extend_from_slice(&[0x0F, 0x10]);
        emit_mem_disp32_raw(a, dst as u8, base, disp);
    }

    /// `imul dst_64, src_64`.
    #[inline]
    fn emit_imul_rr64(a: &mut X64Asm, dst: Reg, src: Reg) {
        emit_rex_pair(a, true, dst, src);
        a.code.extend_from_slice(&[0x0F, 0xAF]);
        a.code
            .push(0xC0 | (((dst as u8) & 7) << 3) | ((src as u8) & 7));
    }

    /// `mov word ptr [base + disp32], src_16`.
    #[inline]
    fn emit_mov_mr16(a: &mut X64Asm, base: Reg, disp: i32, src: Reg) {
        a.code.push(0x66);
        emit_rex_pair(a, false, src, base);
        a.code.push(0x89);
        emit_mem_disp32_raw(a, src as u8, base, disp);
    }

    /// Guards `(Rax >> 32) == prefix`. Clobbers `R9`, `R10`.
    fn emit_guard_handle_prefix_into(a: &mut X64Asm, prefix: u64, miss: &mut Vec<usize>) {
        a.mov_rr(Reg::R9, Reg::Rax);
        a.shr_ri8(Reg::R9, 32);
        a.mov_ri32(Reg::R10, prefix as u32);
        a.cmp_rr(Reg::R9, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ne));
    }

    /// Given `Rax = handle_bits` (already checked for the expected handle prefix),
    /// checks `arena_base != 0` and `(u32)Rax != 0`, then leaves zero-extended
    /// `cell_off` in `Rcx` and `hdr_ptr = arena_base + ((cell_off & arena_mask) << 3)` in `Rdx`.
    /// Clobbers `R9`, `R10`.
    fn emit_arena_hdr_into(a: &mut X64Asm, miss: &mut Vec<usize>) {
        a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
        a.test_rr(Reg::Rdx, Reg::Rdx);
        miss.push(a.jcc_rel32(Cond::E));

        a.mov_rr(Reg::Rcx, Reg::Rax);
        a.mov_ri32(Reg::R10, u32::MAX);
        a.and_rr(Reg::Rcx, Reg::R10);
        a.test_rr32(Reg::Rcx, Reg::Rcx);
        miss.push(a.jcc_rel32(Cond::E));

        a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
        a.and_rr32(Reg::R9, Reg::Rcx);
        a.shl_ri8(Reg::R9, 3);
        a.add_rr(Reg::Rdx, Reg::R9);
    }

    /// Process-wide table of shared Baseline JIT helper stubs allocated once in a W^X page.
    struct SharedBaselineStubs {
        // Keeps the sealed RX mapping alive for the lifetime of the process.
        _mem: ExecMem,
        single_op: usize,
        get_prop: usize,
        get_prop_mega: usize,
        set_prop: usize,
        define_own_prop: usize,
        get_index: usize,
        set_index: usize,
        direct_call: usize,
        new_obj: usize,
        new_arr: usize,
        add_slow: usize,
        make_closure: usize,
        push_context: usize,
        pop_context: usize,
        for_in_has_key: usize,
        runtime_op: usize,
        construct: usize,
        push_try: usize,
        pop_try: usize,
        write_barrier: usize,
        is_truthy: usize,
        guard_obj_hdr: usize,
        guard_obj_hdr_get: usize,
    }

    impl SharedBaselineStubs {
        fn get() -> Option<&'static Self> {
            static STUBS: LazyLock<Option<SharedBaselineStubs>> =
                LazyLock::new(SharedBaselineStubs::build);
            STUBS.as_ref()
        }

        fn build() -> Option<Self> {
            let mut a = X64Asm::with_capacity(4096);

            let single_op = emit_shared_single_op(&mut a);
            let get_prop = emit_shared_stub_with_error_check(&mut a, OFF_GET_PROP, false);
            let get_prop_mega = emit_shared_get_prop_mega(&mut a, get_prop);
            let set_prop = emit_shared_stub_with_error_check(&mut a, OFF_SET_PROP, true);
            let define_own_prop =
                emit_shared_stub_with_error_check(&mut a, OFF_DEFINE_OWN_PROP, true);
            let get_index = emit_shared_stub_with_error_check(&mut a, OFF_GET_INDEX, false);
            let set_index = emit_shared_stub_with_error_check(&mut a, OFF_SET_INDEX, true);
            let call = emit_shared_stub_with_error_check(&mut a, OFF_CALL, false);
            let direct_call = emit_shared_direct_call(&mut a, call);
            let new_obj = emit_shared_stub_with_error_check(&mut a, OFF_NEW_OBJECT, false);
            let new_arr = emit_shared_stub_with_error_check(&mut a, OFF_NEW_ARRAY, false);
            let add_slow = emit_shared_stub_with_error_check(&mut a, OFF_ADD_SLOW, false);
            let make_closure = emit_shared_stub_with_error_check(&mut a, OFF_MAKE_CLOSURE, false);
            let push_context = emit_shared_stub_with_error_check(&mut a, OFF_CONTEXT_OP, true);
            let pop_context = emit_shared_stub_simple(&mut a, OFF_CONTEXT_OP);
            let for_in_has_key = emit_shared_stub_simple(&mut a, OFF_RUNTIME_OP);
            let runtime_op = emit_shared_stub_with_error_check(&mut a, OFF_RUNTIME_OP, false);
            let construct = emit_shared_stub_with_error_check(&mut a, OFF_CONSTRUCT, false);
            let push_try = emit_shared_stub_simple(&mut a, OFF_PUSH_TRY);
            let pop_try = emit_shared_stub_simple(&mut a, OFF_POP_TRY);
            let write_barrier = emit_shared_write_barrier(&mut a);
            let is_truthy = emit_shared_is_truthy(&mut a);
            let guard_obj_hdr = emit_shared_guard_obj_hdr(&mut a);
            let guard_obj_hdr_get = emit_shared_guard_obj_hdr_get(&mut a);

            let mem = ExecMem::from_code_checked(&a.code, 0).ok()?;
            let base = mem.as_ptr() as usize;
            super::SHARED_STUBS_START.store(base, std::sync::atomic::Ordering::Release);
            super::SHARED_STUBS_END
                .store(base + a.code.len(), std::sync::atomic::Ordering::Release);
            Some(Self {
                _mem: mem,
                single_op: base + single_op,
                get_prop: base + get_prop,
                get_prop_mega: base + get_prop_mega,
                set_prop: base + set_prop,
                define_own_prop: base + define_own_prop,
                get_index: base + get_index,
                set_index: base + set_index,
                direct_call: base + direct_call,
                new_obj: base + new_obj,
                new_arr: base + new_arr,
                add_slow: base + add_slow,
                make_closure: base + make_closure,
                push_context: base + push_context,
                pop_context: base + pop_context,
                for_in_has_key: base + for_in_has_key,
                runtime_op: base + runtime_op,
                construct: base + construct,
                push_try: base + push_try,
                pop_try: base + pop_try,
                write_barrier: base + write_barrier,
                is_truthy: base + is_truthy,
                guard_obj_hdr: base + guard_obj_hdr,
                guard_obj_hdr_get: base + guard_obj_hdr_get,
            })
        }
    }

    fn emit_shared_single_op(a: &mut X64Asm) -> usize {
        let pos = a.pos();
        a.sub_ri64(Reg::Rsp, 8);
        a.mov_mr(CTX, OFF_FUEL, FUEL);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_EXEC_SINGLE_OP);
        a.call_r(Reg::Rax);
        reload_cached_ptrs(a);
        a.add_ri64(Reg::Rsp, 8);
        a.ret();
        pos
    }

    /// Emits a shared stub that saves fuel, calls `helpers[helper_off]`, reloads cached
    /// pointers, records `RESUME_PC = ebp` on error, and returns with `ZF=1` (OK) or
    /// `ZF=0` (error). Uses `lea rsp, [rsp + 8]` so `RFLAGS` is preserved across `ret`.
    fn emit_shared_stub_with_error_check(
        a: &mut X64Asm,
        helper_off: i32,
        i32_error: bool,
    ) -> usize {
        let pos = a.pos();
        a.sub_ri64(Reg::Rsp, 8);
        // Update caller's `Frame::ip = pc + 1` for accurate stack traces (`CTX.resume_pc` = `pc`).
        // Uses only scratch registers `rax`, `r10`, `r11` so helper args stay intact.
        a.mov_rm32(Reg::Rax, CTX, OFF_RESUME_PC);
        a.mov_mr(Reg::Rsp, 0, Reg::Rax);
        a.mov_rm(Reg::R11, CTX, OFF_FRAME_STACK);
        a.mov_rm(Reg::Rax, Reg::R11, OFF_FS_LEN);
        a.test_rr(Reg::Rax, Reg::Rax);
        let j_no_frame = a.jcc_rel32(Cond::E);
        a.sub_ri64(Reg::Rax, 1);
        a.mov_ri32(Reg::R10, SIZE_JIT_FRAME);
        emit_imul_rr64(a, Reg::Rax, Reg::R10);
        a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR);
        a.add_rr(Reg::R11, Reg::Rax);
        a.mov_rm(Reg::Rax, Reg::Rsp, 0);
        a.add_ri64(Reg::Rax, 1);
        a.mov_mr(Reg::R11, OFF_JF_IP, Reg::Rax);
        let has_frame_pos = a.pos();
        a.patch_rel32(j_no_frame, has_frame_pos);
        a.mov_mr(CTX, OFF_FUEL, FUEL);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, helper_off);
        a.call_r(Reg::Rax);
        reload_cached_ptrs(a);
        if i32_error {
            a.test_rr32(Reg::Rax, Reg::Rax);
        } else {
            a.mov_rm32(Reg::Rcx, CTX, OFF_HAS_ERROR);
            a.test_rr32(Reg::Rcx, Reg::Rcx);
        }
        let ok = a.jcc_rel32(Cond::E);
        a.mov_rm(Reg::R11, Reg::Rsp, 0);
        a.mov_mr32(CTX, OFF_RESUME_PC, Reg::R11);
        let ok_pos = a.pos();
        a.patch_rel32(ok, ok_pos);
        // `lea` does not modify RFLAGS, preserving ZF for the caller's branch.
        a.lea_rm(Reg::Rsp, Reg::Rsp, 8);
        a.ret();
        pos
    }

    /// Shared direct native-to-native call stub for `CallTarget::JsProto` / `PolyJs`.
    ///
    /// Entry contract (matches `stubs.call`):
    /// - `CTX` (`rbx`) = `*mut JitContext`, `rsp % 16 == 8`
    /// - `rsi` = `callee_bits`, `rdx` = `this_bits`, `rcx` = `args_ptr`,
    ///   `r8d` = `argc` (`<= 8`), `r9d` = `call_ic_idx`, `ebp` = `pc`.
    ///
    /// Return contract: `rax` = result bits, `ZF = 1` (OK) / `ZF = 0` (error with `RESUME_PC = ebp`),
    /// cached pointers (`REGS`, `FAST_META`, `INLINE_SLOTS`, `FUEL`) reloaded.
    /// On any guard miss, tail-jumps straight to `fallback_call_stub_pos` with all inputs untouched.
    fn emit_shared_direct_call(a: &mut X64Asm, fallback_call_stub_pos: usize) -> usize {
        let pos = a.pos();
        let mut miss = Vec::new();

        // 1. Guard callee is a Function handle.
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.shr_ri8(Reg::Rax, 32);
        a.mov_ri32(Reg::R10, FUNCTION_HANDLE_PREFIX as u32);
        a.cmp_rr(Reg::Rax, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ne));

        // 2. Resolve arena header `rdi = fn_hdr`.
        a.mov_rm(Reg::Rdi, CTX, OFF_ARENA_BASE);
        a.test_rr(Reg::Rdi, Reg::Rdi);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_ri32(Reg::R10, u32::MAX);
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.and_rr(Reg::Rax, Reg::R10);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
        a.and_rr(Reg::Rax, Reg::R10);
        a.shl_ri8(Reg::Rax, 3);
        a.add_rr(Reg::Rdi, Reg::Rax);

        // 3. Guard `FN_FLAG_DIRECT` is set.
        a.movzx_rm8(Reg::Rax, Reg::Rdi, ARENA_HDR_FLAGS);
        a.mov_ri32(Reg::R10, u32::from(FN_FLAG_DIRECT.bits()));
        a.test_rr32(Reg::Rax, Reg::R10);
        miss.push(a.jcc_rel32(Cond::E));

        // 4. Guard `fn_realm_idx == ctx.realm_index`.
        a.mov_rm32(Reg::Rax, Reg::Rdi, FN_STATE_OFFSET);
        a.shr_ri8(Reg::Rax, FN_STATE_REALM_SHIFT as u8);
        a.mov_rm32(Reg::R10, CTX, OFF_REALM_INDEX);
        a.cmp_rr32(Reg::Rax, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ne));

        // 5. Guard `actual_proto_id < direct_targets_len` and load `r10 = target_ptr`.
        a.mov_rm32(Reg::Rax, Reg::Rdi, ARENA_HDR_SHAPE);
        a.mov_rm(Reg::R10, CTX, OFF_DIRECT_TARGETS_LEN);
        a.cmp_rr(Reg::Rax, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ae));
        a.mov_rm(Reg::R10, CTX, OFF_DIRECT_TARGETS_PTR);
        a.test_rr(Reg::R10, Reg::R10);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_ri32(Reg::R11, SIZE_DIRECT_TARGET);
        emit_imul_rr64(a, Reg::Rax, Reg::R11);
        a.add_rr(Reg::R10, Reg::Rax);

        // 6. Guard `fn_ptr != 0`, no rest/unescaped args, and no `new.target`.
        a.mov_rm(Reg::Rax, Reg::R10, OFF_DT_FN_PTR);
        a.test_rr(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_HAS_REST);
        a.mov_ri32(
            Reg::R11,
            crate::jit::runtime::DT_FLAG_HAS_REST | crate::jit::runtime::DT_FLAG_UNESCAPED_ARGS,
        );
        a.test_rr32(Reg::Rax, Reg::R11);
        miss.push(a.jcc_rel32(Cond::Ne));
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_USES_NEW_TARGET);
        a.test_rr32(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::Ne));

        // 7. Guard `is_strict || valid_this` (null/undefined/object/function/array).
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_IS_STRICT);
        a.test_rr32(Reg::Rax, Reg::Rax);
        let j_this_ok_strict = a.jcc_rel32(Cond::Ne);
        a.mov_ri64(Reg::R11, TAG_UNDEFINED);
        a.cmp_rr(Reg::Rdx, Reg::R11);
        let j_this_ok_undef = a.jcc_rel32(Cond::E);
        a.mov_ri64(Reg::R11, TAG_NULL);
        a.cmp_rr(Reg::Rdx, Reg::R11);
        let j_this_ok_null = a.jcc_rel32(Cond::E);
        a.mov_rr(Reg::Rax, Reg::Rdx);
        a.shr_ri8(Reg::Rax, 32);
        a.mov_ri32(Reg::R11, OBJECT_HANDLE_PREFIX as u32);
        a.cmp_rr32(Reg::Rax, Reg::R11);
        let j_this_ok_obj = a.jcc_rel32(Cond::E);
        a.mov_ri32(Reg::R11, FUNCTION_HANDLE_PREFIX as u32);
        a.cmp_rr32(Reg::Rax, Reg::R11);
        let j_this_ok_fn = a.jcc_rel32(Cond::E);
        a.mov_ri32(Reg::R11, ARRAY_HANDLE_PREFIX as u32);
        a.cmp_rr32(Reg::Rax, Reg::R11);
        miss.push(a.jcc_rel32(Cond::Ne));
        let this_ok_pos = a.pos();
        a.patch_rel32(j_this_ok_strict, this_ok_pos);
        a.patch_rel32(j_this_ok_undef, this_ok_pos);
        a.patch_rel32(j_this_ok_null, this_ok_pos);
        a.patch_rel32(j_this_ok_obj, this_ok_pos);
        a.patch_rel32(j_this_ok_fn, this_ok_pos);

        // 8. Guard `frame_stack != null` and `rsp >= native_stack_limit`.
        a.mov_rm(Reg::R11, CTX, OFF_FRAME_STACK);
        a.test_rr(Reg::R11, Reg::R11);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_rm(Reg::Rax, CTX, OFF_NATIVE_STACK_LIMIT);
        a.cmp_rr(Reg::Rsp, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::B));

        // 9. Guard `argc <= target_param_count` and `caller_top + target_reg_count` does not wrap.
        a.mov_rm(Reg::R11, CTX, OFF_REG_TOP_PTR);
        a.mov_rm(Reg::R11, Reg::R11, 0);
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_PARAM_COUNT);
        a.cmp_rr32(Reg::R8, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::A));
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_REG_COUNT);
        a.add_rr(Reg::Rax, Reg::R11);
        miss.push(a.jcc_rel32(Cond::B));

        // 10. Guard `FUEL != 0`.
        a.test_rr(FUEL, FUEL);
        miss.push(a.jcc_rel32(Cond::E));

        // 11. Guard `frames.len < frames.cap` and `new_top <= reg_stack_cap`; grow in place on miss.
        a.mov_rm(Reg::R11, CTX, OFF_REG_STACK_CAP);
        a.cmp_rr(Reg::Rax, Reg::R11);
        let j_grow_reg = a.jcc_rel32(Cond::A);
        a.mov_rm(Reg::R11, CTX, OFF_FRAME_STACK);
        a.mov_rm(Reg::Rax, Reg::R11, OFF_FS_LEN);
        a.mov_rm(Reg::R11, Reg::R11, OFF_FS_CAP);
        a.cmp_rr(Reg::Rax, Reg::R11);
        let j_cap_ok = a.jcc_rel32(Cond::B);
        let grow_pos = a.pos();
        a.patch_rel32(j_grow_reg, grow_pos);
        // Convert `rcx` (`args_ptr`) to byte offset from `REGS` before `reg_stack` may reallocate.
        a.sub_rr(Reg::Rcx, REGS);
        // Save all live caller-saved regs (`rdi`, `rsi`, `rcx`, `rdx`, `r8`, `r9`, `r10`);
        // stub entry has `rsp % 16 == 8`, 7 pushes -> `rsp % 16 == 0`.
        a.push(Reg::Rdi);
        a.push(Reg::Rsi);
        a.push(Reg::Rcx);
        a.push(Reg::Rdx);
        a.push(Reg::R8);
        a.push(Reg::R9);
        a.push(Reg::R10);
        // Recompute `needed_reg_top = *ctx.reg_top_ptr + target.reg_count` into `rsi`.
        a.mov_rm(Reg::R11, CTX, OFF_REG_TOP_PTR);
        a.mov_rm(Reg::R11, Reg::R11, 0);
        a.mov_rm32(Reg::Rsi, Reg::R10, OFF_DT_REG_COUNT);
        a.add_rr(Reg::Rsi, Reg::R11);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_GROW_CALL_BUFFERS);
        a.call_r(Reg::Rax);
        a.pop(Reg::R10);
        a.pop(Reg::R9);
        a.pop(Reg::R8);
        a.pop(Reg::Rdx);
        a.pop(Reg::Rcx);
        a.pop(Reg::Rsi);
        a.pop(Reg::Rdi);
        // Refresh `REGS` from `ctx.regs_ptr` and rebase `rcx` onto the (possibly moved) `reg_stack`.
        a.mov_rm(REGS, CTX, OFF_REGS_PTR);
        a.add_rr(Reg::Rcx, REGS);
        a.test_rr32(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::E));
        let cap_ok_pos = a.pos();
        a.patch_rel32(j_cap_ok, cap_ok_pos);

        // All guards passed; link FP chain and allocate 16-byte-aligned scratch frame
        // (entry rsp%16==8, push rbp -> rsp%16==0, sub 128 -> rsp%16==0).
        a.push(Reg::Rbp);
        a.mov_rr(Reg::Rbp, Reg::Rsp);
        a.sub_ri64(Reg::Rsp, 128);

        // Save caller context fields in [rsp + 0..128].
        a.mov_rm(Reg::R11, CTX, OFF_FRAME_STACK);
        a.mov_mr(Reg::Rsp, 112, Reg::R11);
        a.mov_rm(Reg::Rax, Reg::R11, OFF_FS_LEN);
        a.mov_mr(Reg::Rsp, 0, Reg::Rax);
        a.mov_ri32(Reg::R11, SIZE_JIT_FRAME);
        emit_imul_rr64(a, Reg::Rax, Reg::R11);
        a.mov_mr(Reg::Rsp, 80, Reg::Rax);

        a.mov_rm(Reg::R11, CTX, OFF_REG_TOP_PTR);
        a.mov_mr(Reg::Rsp, 120, Reg::R11);
        a.mov_rm(Reg::Rax, Reg::R11, 0);
        a.mov_mr(Reg::Rsp, 8, Reg::Rax);

        a.mov_rm32(Reg::Rax, CTX, OFF_PROTO_ID);
        a.mov_mr(Reg::Rsp, 16, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_REG_COUNT);
        a.mov_mr(Reg::Rsp, 24, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_FRAME_IDX);
        a.mov_mr(Reg::Rsp, 32, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_CONTEXT_BITS);
        a.mov_mr(Reg::Rsp, 40, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_THIS_BITS);
        a.mov_mr(Reg::Rsp, 48, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_REG_BASE);
        a.mov_mr(Reg::Rsp, 56, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_PTR);
        a.mov_mr(Reg::Rsp, 64, Reg::Rax);
        a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_LEN);
        a.mov_mr(Reg::Rsp, 72, Reg::Rax);
        a.mov_rm32(Reg::Rax, CTX, OFF_RESUME_PC);
        a.mov_mr(Reg::Rsp, 88, Reg::Rax);

        a.mov_rm(Reg::Rax, Reg::R10, OFF_DT_FN_PTR);
        a.mov_mr(Reg::Rsp, 96, Reg::Rax);
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_REG_COUNT);
        a.mov_mr(Reg::Rsp, 104, Reg::Rax);

        // Coerce `this` (`rdx`) for sloppy mode null/undefined, then apply `FN_STATE_BOUND_THIS`.
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_IS_STRICT);
        a.test_rr32(Reg::Rax, Reg::Rax);
        let j_no_coerce = a.jcc_rel32(Cond::Ne);
        a.mov_ri64(Reg::R11, TAG_UNDEFINED);
        a.cmp_rr(Reg::Rdx, Reg::R11);
        let j_do_coerce1 = a.jcc_rel32(Cond::E);
        a.mov_ri64(Reg::R11, TAG_NULL);
        a.cmp_rr(Reg::Rdx, Reg::R11);
        let j_no_coerce2 = a.jcc_rel32(Cond::Ne);
        let coerce_pos = a.pos();
        a.patch_rel32(j_do_coerce1, coerce_pos);
        a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_THIS_BITS);
        a.mov_ri64(Reg::R11, TAG_UNDEFINED);
        a.cmp_rr(Reg::Rax, Reg::R11);
        let j_no_coerce3 = a.jcc_rel32(Cond::E);
        a.mov_rr(Reg::Rdx, Reg::Rax);
        let after_coerce_pos = a.pos();
        a.patch_rel32(j_no_coerce, after_coerce_pos);
        a.patch_rel32(j_no_coerce2, after_coerce_pos);
        a.patch_rel32(j_no_coerce3, after_coerce_pos);

        a.mov_rm32(Reg::Rax, Reg::Rdi, FN_STATE_OFFSET);
        a.mov_ri32(Reg::R11, FN_STATE_BOUND_THIS);
        a.test_rr32(Reg::Rax, Reg::R11);
        let j_no_bound = a.jcc_rel32(Cond::E);
        a.mov_rm(Reg::Rdx, Reg::Rdi, FN_BOUND_THIS_OFFSET);
        let after_bound_pos = a.pos();
        a.patch_rel32(j_no_bound, after_bound_pos);

        // Compute `frame_context` (r9d) and store `child_context_bits` into `ctx.context_bits`
        // (caller's `context_bits` is already saved at `[rsp + 40]`).
        let ctx_tag = JsValue::from_handle(Handle::new(HeapKind::Context, 0)).to_bits();
        a.mov_rm32(Reg::Rax, Reg::Rdi, ARENA_HDR_STORAGE);
        a.test_rr32(Reg::Rax, Reg::Rax);
        let j_no_ctx = a.jcc_rel32(Cond::E);
        a.mov_rr(Reg::R9, Reg::Rax);
        a.mov_ri64(Reg::R11, ctx_tag);
        a.or_rr(Reg::Rax, Reg::R11);
        a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::Rax);
        let j_ctx_done = a.jmp_rel32();
        let no_ctx_pos = a.pos();
        a.patch_rel32(j_no_ctx, no_ctx_pos);
        a.mov_ri32(Reg::R9, NO_CONTEXT);
        a.xor_rr32(Reg::Rax, Reg::Rax);
        a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::Rax);
        let ctx_done_pos = a.pos();
        a.patch_rel32(j_ctx_done, ctx_done_pos);

        // Write `JitFrame` at `frame_stack.ptr + jf_off` using `r11`.
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR);
        a.mov_rm(Reg::Rax, Reg::Rsp, 80);
        a.add_rr(Reg::R11, Reg::Rax);
        a.mov_rm32(Reg::Rax, Reg::Rdi, ARENA_HDR_SHAPE);
        a.mov_mr32(Reg::R11, OFF_JF_PROTO_ID, Reg::Rax);
        a.mov_ri32(Reg::Rax, u32::from(FRAME_JIT));
        emit_mov_mr16(a, Reg::R11, OFF_JF_FLAGS, Reg::Rax);
        emit_mov_mr16(a, Reg::R11, OFF_JF_ARGC, Reg::R8);
        a.xor_rr32(Reg::Rax, Reg::Rax);
        a.mov_mr(Reg::R11, OFF_JF_IP, Reg::Rax);
        a.mov_rm(Reg::Rax, Reg::Rsp, 8);
        a.mov_mr(Reg::R11, OFF_JF_REG_BASE, Reg::Rax);
        a.mov_rm(Reg::Rax, Reg::Rsp, 104);
        a.mov_mr(Reg::R11, OFF_JF_REG_COUNT, Reg::Rax);
        a.mov_mr(Reg::R11, OFF_JF_THIS_VAL, Reg::Rdx);
        a.mov_mr(Reg::R11, OFF_JF_CALLEE, Reg::Rsi);
        a.mov_ri32(Reg::Rax, u32::MAX);
        a.mov_mr32(Reg::R11, OFF_JF_EXTRAS, Reg::Rax);
        a.mov_mr32(Reg::R11, OFF_JF_CONTEXT, Reg::R9);

        // Update caller's `Frame::ip = pc + 1` for accurate stack traces (`[rsp + 88]` = `pc`).
        a.mov_rm(Reg::Rax, Reg::Rsp, 0);
        a.test_rr(Reg::Rax, Reg::Rax);
        let j_no_caller = a.jcc_rel32(Cond::E);
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR);
        a.mov_rm(Reg::Rax, Reg::Rsp, 80);
        a.add_rr(Reg::R11, Reg::Rax);
        a.mov_rm(Reg::Rax, Reg::Rsp, 88);
        a.add_ri64(Reg::Rax, 1);
        a.mov_mr(Reg::R11, OFF_JF_IP - (SIZE_JIT_FRAME as i32), Reg::Rax);
        let no_caller_pos = a.pos();
        a.patch_rel32(j_no_caller, no_caller_pos);

        // Bump `frame_stack.len` and `*reg_top_ptr` and `target.runs`.
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::Rax, Reg::Rsp, 0);
        a.add_ri64(Reg::Rax, 1);
        a.mov_mr(Reg::R11, OFF_FS_LEN, Reg::Rax);

        a.mov_rm(Reg::R11, Reg::Rsp, 120);
        a.mov_rm(Reg::Rax, Reg::Rsp, 8);
        a.mov_rm(Reg::R9, Reg::Rsp, 104);
        a.add_rr(Reg::Rax, Reg::R9);
        a.mov_mr(Reg::R11, 0, Reg::Rax);

        a.mov_rm32(Reg::R11, Reg::R10, OFF_DT_RUN_LIMIT);
        a.cmp_ri32(Reg::R11, u32::MAX as i32);
        let j_skip_hot_disabled = a.jcc_rel32(Cond::E);
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_RUNS);
        a.add_ri32(Reg::Rax, 1);
        a.mov_mr32(Reg::R10, OFF_DT_RUNS, Reg::Rax);
        a.cmp_rr32(Reg::Rax, Reg::R11);
        let j_skip_hot_report = a.jcc_rel32(Cond::Ne);
        // Cold path: report hot direct call; helper never allocates, GCs, throws, or touches regs.
        // `rsp` is 16-byte aligned here (4 pushes = 32 bytes preserves alignment).
        // Save live caller-saved regs: `rcx` (args_ptr), `rdx` (this_bits), `r8` (argc), `r10` (target_ptr).
        a.push(Reg::Rcx);
        a.push(Reg::Rdx);
        a.push(Reg::R8);
        a.push(Reg::R10);
        a.mov_rm32(Reg::Rsi, Reg::Rdi, ARENA_HDR_SHAPE);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_H_REPORT_DIRECT_CALL_HOT);
        a.call_r(Reg::Rax);
        a.pop(Reg::R10);
        a.pop(Reg::R8);
        a.pop(Reg::Rdx);
        a.pop(Reg::Rcx);
        let skip_hot_report_pos = a.pos();
        a.patch_rel32(j_skip_hot_disabled, skip_hot_report_pos);
        a.patch_rel32(j_skip_hot_report, skip_hot_report_pos);

        // Decrement fuel and update callee fields in `ctx`.
        a.sub_ri64(FUEL, 1);
        a.mov_mr(CTX, OFF_FUEL, FUEL);
        a.mov_ri64(Reg::Rax, u64::MAX);
        a.mov_mr(CTX, OFF_FRAME_IDX, Reg::Rax);
        a.mov_mr(CTX, OFF_THIS_BITS, Reg::Rdx);
        a.mov_rm(Reg::Rax, Reg::Rsp, 8);
        a.mov_mr(CTX, OFF_REG_BASE, Reg::Rax);
        a.mov_rm(Reg::R9, Reg::R10, OFF_DT_GLOBAL_ICS_PTR);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::R9);
        a.mov_rm(Reg::R9, Reg::R10, OFF_DT_GLOBAL_ICS_LEN);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::R9);

        // Compute `callee_regs_ptr` (rdi) = `reg_stack_base_ptr + caller_top * 8`.
        a.mov_rm(Reg::Rdi, CTX, OFF_REG_STACK_BASE_PTR);
        a.shl_ri8(Reg::Rax, 3);
        a.add_rr(Reg::Rdi, Reg::Rax);
        a.mov_mr(CTX, OFF_REGS_PTR, Reg::Rdi);

        // Copy `argc` (`r8`) qwords from `args_ptr` (`rcx`) to `callee_regs_ptr` (`rdi`).
        a.xor_rr32(Reg::R9, Reg::R9);
        let copy_hdr = a.pos();
        a.cmp_rr(Reg::R9, Reg::R8);
        let j_copy_done = a.jcc_rel32(Cond::Ae);
        a.mov_rm(Reg::Rax, Reg::Rcx, 0);
        a.mov_mr(Reg::Rdi, 0, Reg::Rax);
        a.add_ri64(Reg::Rcx, 8);
        a.add_ri64(Reg::Rdi, 8);
        a.add_ri64(Reg::R9, 1);
        let j_copy_loop = a.jmp_rel32();
        a.patch_rel32(j_copy_loop, copy_hdr);
        let copy_done_pos = a.pos();
        a.patch_rel32(j_copy_done, copy_done_pos);

        // Fill remaining `[argc..fill_limit]` slots with `TAG_UNDEFINED`, where
        // `fill_limit` is `param_count` when `DT_FLAG_SKIP_LOCAL_INIT` is set and
        // `reg_count` otherwise.
        a.mov_rm32(Reg::Rax, Reg::R10, OFF_DT_HAS_REST);
        a.mov_ri32(Reg::R11, crate::jit::runtime::DT_FLAG_SKIP_LOCAL_INIT);
        a.test_rr32(Reg::Rax, Reg::R11);
        let j_fill_all = a.jcc_rel32(Cond::E);
        a.mov_rm32(Reg::R8, Reg::R10, OFF_DT_PARAM_COUNT);
        let j_fill_limit_ready = a.jmp_rel32();
        let fill_all_pos = a.pos();
        a.patch_rel32(j_fill_all, fill_all_pos);
        a.mov_rm(Reg::R8, Reg::Rsp, 104);
        let fill_limit_ready_pos = a.pos();
        a.patch_rel32(j_fill_limit_ready, fill_limit_ready_pos);
        a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
        let fill_hdr = a.pos();
        a.cmp_rr(Reg::R9, Reg::R8);
        let j_fill_done = a.jcc_rel32(Cond::Ae);
        a.mov_mr(Reg::Rdi, 0, Reg::Rax);
        a.add_ri64(Reg::Rdi, 8);
        a.add_ri64(Reg::R9, 1);
        let j_fill_loop = a.jmp_rel32();
        a.patch_rel32(j_fill_loop, fill_hdr);
        let fill_done_pos = a.pos();
        a.patch_rel32(j_fill_done, fill_done_pos);

        // Call callee entry `fn_ptr(ctx)`.
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, Reg::Rsp, 96);
        a.call_r(Reg::Rax);

        // Callee epilogue restored `ctx.jit_fp` to this stub's `rbp`; unwind past
        // both `stubs.direct_call` (`rbp`) and the per-function trampoline (`[rbp]`)
        // to the real Baseline caller's frame pointer (`[[rbp]]`).
        a.mov_rm(Reg::R11, Reg::Rbp, 0);
        a.mov_rm(Reg::R11, Reg::R11, 0);
        a.mov_mr(CTX, OFF_JIT_FP, Reg::R11);

        // Check `status == JIT_STATUS_OK_INT`.
        a.cmp_ri32(Reg::Rax, JIT_STATUS_OK_INT);
        let j_resume = a.jcc_rel32(Cond::Ne);

        // OK fast path: release frame extras if allocated.
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 80);
        a.add_rr(Reg::R11, Reg::Rcx);
        a.mov_rm32(Reg::Rcx, Reg::R11, OFF_JF_EXTRAS);
        a.cmp_ri32(Reg::Rcx, u32::MAX as i32);
        let j_no_extras = a.jcc_rel32(Cond::E);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rsi, Reg::Rsp, 0);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_RELEASE_FRAME_EXTRAS);
        a.call_r(Reg::Rax);
        let no_extras_pos = a.pos();
        a.patch_rel32(j_no_extras, no_extras_pos);

        // Pop frame and restore caller `ctx` fields.
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 0);
        a.mov_mr(Reg::R11, OFF_FS_LEN, Reg::Rcx);
        a.mov_rm(Reg::R11, Reg::Rsp, 120);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 8);
        a.mov_mr(Reg::R11, 0, Reg::Rcx);

        a.mov_rm(Reg::Rcx, Reg::Rsp, 16);
        a.mov_mr32(CTX, OFF_PROTO_ID, Reg::Rcx);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 24);
        a.mov_mr(CTX, OFF_REG_COUNT, Reg::Rcx);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 32);
        a.mov_mr(CTX, OFF_FRAME_IDX, Reg::Rcx);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 40);
        a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::Rcx);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 48);
        a.mov_mr(CTX, OFF_THIS_BITS, Reg::Rcx);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 56);
        a.mov_mr(CTX, OFF_REG_BASE, Reg::Rcx);
        a.mov_rm(Reg::Rdx, Reg::Rsp, 64);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::Rdx);
        a.mov_rm(Reg::Rdx, Reg::Rsp, 72);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::Rdx);

        // Recompute `ctx.regs_ptr` from live `reg_stack_base_ptr` + `caller_reg_base * 8`.
        a.mov_rm(Reg::Rdx, CTX, OFF_REG_STACK_BASE_PTR);
        a.shl_ri8(Reg::Rcx, 3);
        a.add_rr(Reg::Rdx, Reg::Rcx);
        a.mov_mr(CTX, OFF_REGS_PTR, Reg::Rdx);

        reload_cached_ptrs(a);
        a.mov_rm(Reg::Rax, CTX, OFF_OUT_BITS);
        a.xor_rr32(Reg::Rcx, Reg::Rcx); // ZF = 1 (OK)
        a.lea_rm(Reg::Rsp, Reg::Rsp, 128);
        a.pop(Reg::Rbp);
        a.ret();

        // Non-OK slow path: capture child identity, restore caller ctx, call `resume_child_in_place`.
        let resume_pos = a.pos();
        a.patch_rel32(j_resume, resume_pos);
        a.mov_rr(Reg::Rsi, Reg::Rax); // status
        a.mov_rm32(Reg::Rdx, CTX, OFF_PROTO_ID); // child_proto_id
        a.mov_rm(Reg::Rcx, CTX, OFF_REG_BASE); // child_reg_base
        a.mov_rm32(Reg::R8, CTX, OFF_REG_COUNT); // child_reg_count
        a.mov_rm(Reg::R9, CTX, OFF_THIS_BITS); // child_this_bits

        a.mov_rm(Reg::R11, Reg::Rsp, 16);
        a.mov_mr32(CTX, OFF_PROTO_ID, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 24);
        a.mov_mr(CTX, OFF_REG_COUNT, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 32);
        a.mov_mr(CTX, OFF_FRAME_IDX, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 40);
        a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 48);
        a.mov_mr(CTX, OFF_THIS_BITS, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 56);
        a.mov_mr(CTX, OFF_REG_BASE, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 64);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 72);
        a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::R11);
        a.mov_rm(Reg::R11, Reg::Rsp, 88);
        a.mov_mr32(CTX, OFF_CALLER_CALL_PC, Reg::R11);

        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_RESUME_CHILD_IN_PLACE);
        a.call_r(Reg::Rax);

        // Pop frame and recompute `ctx.regs_ptr` after resume helper.
        a.mov_rm(Reg::R11, Reg::Rsp, 112);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 0);
        a.mov_mr(Reg::R11, OFF_FS_LEN, Reg::Rcx);
        a.mov_rm(Reg::R11, Reg::Rsp, 120);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 8);
        a.mov_mr(Reg::R11, 0, Reg::Rcx);

        a.mov_rm(Reg::Rcx, Reg::Rsp, 56);
        a.mov_rm(Reg::Rdx, CTX, OFF_REG_STACK_BASE_PTR);
        a.shl_ri8(Reg::Rcx, 3);
        a.add_rr(Reg::Rdx, Reg::Rcx);
        a.mov_mr(CTX, OFF_REGS_PTR, Reg::Rdx);

        reload_cached_ptrs(a);
        a.mov_rm32(Reg::Rcx, CTX, OFF_HAS_ERROR);
        a.test_rr32(Reg::Rcx, Reg::Rcx);
        let j_res_ok = a.jcc_rel32(Cond::E);
        a.mov_rm(Reg::R11, Reg::Rsp, 88);
        a.mov_mr32(CTX, OFF_RESUME_PC, Reg::R11);
        let res_ok_pos = a.pos();
        a.patch_rel32(j_res_ok, res_ok_pos);
        a.lea_rm(Reg::Rsp, Reg::Rsp, 128);
        a.pop(Reg::Rbp);
        a.ret();

        // Guard miss: tail-jump to `stubs.call` with all caller inputs untouched.
        let miss_pos = a.pos();
        for p in miss {
            a.patch_rel32(p, miss_pos);
        }
        let j_fb = a.jmp_rel32();
        a.patch_rel32(j_fb, fallback_call_stub_pos);
        pos
    }

    fn emit_shared_stub_simple(a: &mut X64Asm, helper_off: i32) -> usize {
        let pos = a.pos();
        a.sub_ri64(Reg::Rsp, 8);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, helper_off);
        a.call_r(Reg::Rax);
        a.add_ri64(Reg::Rsp, 8);
        a.ret();
        pos
    }

    fn emit_shared_write_barrier(a: &mut X64Asm) -> usize {
        let pos = a.pos();
        a.sub_ri64(Reg::Rsp, 8);
        a.mov_mr(CTX, OFF_FUEL, FUEL);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_BARRIER_CELL);
        a.call_r(Reg::Rax);
        reload_cached_ptrs(a);
        a.add_ri64(Reg::Rsp, 8);
        a.ret();
        pos
    }

    /// Shared `is_truthy` stub: input `rax = val_bits`, output `eax = 0` (falsy) or `!= 0` (truthy).
    fn emit_shared_is_truthy(a: &mut X64Asm) -> usize {
        let pos = a.pos();
        a.mov_ri64(Reg::R9, TAG_MASK);
        a.mov_rr(Reg::Rcx, Reg::Rax);
        a.and_rr(Reg::Rcx, Reg::R9);

        a.mov_ri64(Reg::Rdx, TAG_INT);
        a.cmp_rr(Reg::Rcx, Reg::Rdx);
        let is_int = a.jcc_rel32(Cond::E);
        a.mov_ri64(Reg::Rdx, TAG_BOOL);
        a.cmp_rr(Reg::Rcx, Reg::Rdx);
        let is_bool = a.jcc_rel32(Cond::E);

        a.mov_ri64(Reg::Rdx, TAG_NULL);
        a.cmp_rr(Reg::Rcx, Reg::Rdx);
        let is_null = a.jcc_rel32(Cond::E);
        a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
        a.cmp_rr(Reg::Rcx, Reg::Rdx);
        let is_undef = a.jcc_rel32(Cond::E);

        a.sub_ri64(Reg::Rsp, 8);
        a.mov_mr(CTX, OFF_FUEL, FUEL);
        a.mov_rr(Reg::Rsi, Reg::Rax);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_IS_TRUTHY);
        a.call_r(Reg::Rax);
        reload_cached_ptrs(a);
        a.add_ri64(Reg::Rsp, 8);
        a.ret();

        let int_bool_pos = a.pos();
        a.patch_rel32(is_int, int_bool_pos);
        a.patch_rel32(is_bool, int_bool_pos);
        a.test_rr32(Reg::Rax, Reg::Rax);
        let j_falsy = a.jcc_rel32(Cond::E);
        a.mov_ri32(Reg::Rax, 1);
        a.ret();

        let falsy_pos = a.pos();
        a.patch_rel32(is_null, falsy_pos);
        a.patch_rel32(is_undef, falsy_pos);
        a.patch_rel32(j_falsy, falsy_pos);
        a.xor_rr32(Reg::Rax, Reg::Rax);
        a.ret();
        pos
    }

    /// Shared non-dict Object arena-header guard stub.
    /// Input: `rax = obj_bits`. On hit: `rcx = cell_off`, `rdx = hdr_ptr` (non-zero).
    /// On miss: `rdx = 0`. Clobbers `r9`, `r10`.
    fn emit_shared_guard_obj_hdr(a: &mut X64Asm) -> usize {
        let pos = a.pos();
        let mut miss = Vec::new();
        emit_guard_handle_prefix_into(a, OBJECT_HANDLE_PREFIX, &mut miss);
        emit_arena_hdr_into(a, &mut miss);
        a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
        a.mov_ri32(
            Reg::R10,
            ARENA_FLAG_DICT_MODE | ARENA_FLAG_HOST_COLLECTION_OVERRIDE,
        );
        a.and_rr32(Reg::R9, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ne));
        a.ret();

        let miss_pos = a.pos();
        for p in miss {
            a.patch_rel32(p, miss_pos);
        }
        a.xor_rr32(Reg::Rdx, Reg::Rdx);
        a.ret();
        pos
    }

    /// Shared non-dict Object arena-header guard stub for non-`"length"`, non-index property reads.
    /// Allows `OBJ_FLAG_HOST_COLLECTION_OVERRIDE` when `JitHelpers::hc_has_named` returns `0`.
    /// Input: `rax = obj_bits`. On hit: `rcx = cell_off`, `rdx = hdr_ptr` (non-zero).
    /// On miss: `rdx = 0`. Clobbers `r9`, `r10`, `rdi`, `rsi`.
    fn emit_shared_guard_obj_hdr_get(a: &mut X64Asm) -> usize {
        let pos = a.pos();
        let mut miss = Vec::new();
        emit_guard_handle_prefix_into(a, OBJECT_HANDLE_PREFIX, &mut miss);
        emit_arena_hdr_into(a, &mut miss);
        a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
        a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
        a.and_rr32(Reg::R9, Reg::R10);
        miss.push(a.jcc_rel32(Cond::Ne));

        a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
        a.mov_ri32(Reg::R10, ARENA_FLAG_HOST_COLLECTION_OVERRIDE);
        a.and_rr32(Reg::R9, Reg::R10);
        let check_hc = a.jcc_rel32(Cond::Ne);
        a.ret();

        let check_hc_pos = a.pos();
        a.patch_rel32(check_hc, check_hc_pos);
        // Save `rcx` (cell_off) and `rdx` (hdr_ptr) across the leaf C call (16-byte aligned).
        a.sub_ri64(Reg::Rsp, 24);
        a.mov_mr(Reg::Rsp, 0, Reg::Rcx);
        a.mov_mr(Reg::Rsp, 8, Reg::Rdx);
        a.mov_rr(Reg::Rsi, Reg::Rax);
        a.mov_rr(Reg::Rdi, CTX);
        a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
        a.mov_rm(Reg::Rax, Reg::Rax, OFF_HC_HAS_NAMED);
        a.call_r(Reg::Rax);
        a.mov_rm(Reg::Rcx, Reg::Rsp, 0);
        a.mov_rm(Reg::Rdx, Reg::Rsp, 8);
        a.add_ri64(Reg::Rsp, 24);
        a.test_rr32(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::Ne));
        a.ret();

        let miss_pos = a.pos();
        for p in miss {
            a.patch_rel32(p, miss_pos);
        }
        a.xor_rr32(Reg::Rdx, Reg::Rdx);
        a.ret();
        pos
    }

    /// Shared `get_prop` stub that probes `JitContext::mega_prop_cache_ptr` for an own
    /// inline data property on a non-dict, non-host-collection-override `HeapKind::Object`
    /// before tail-jumping to the slow `get_prop` stub.
    /// Inputs: `rsi = obj_bits`, `edx = name_idx`, `ecx = ic_idx`, `r8d = atom_plus_one`, `ebp = pc`.
    /// Preserves `rsi`, `rdx`, `rcx`, `rbp` on the miss path.
    fn emit_shared_get_prop_mega(a: &mut X64Asm, fallback_stub_pos: usize) -> usize {
        const _: () = assert!(crate::vm::MEGA_PROP_CACHE_MASK == (1 << 12) - 1);
        let pos = a.pos();
        let mut miss = Vec::new();

        a.mov_rm(Reg::R10, CTX, OFF_MEGA_PROP_CACHE_PTR);
        a.test_rr(Reg::R10, Reg::R10);
        miss.push(a.jcc_rel32(Cond::E));

        // Guard `obj_bits` (`rsi`) is a `HeapKind::Object` handle.
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.shr_ri8(Reg::Rax, 32);
        a.cmp_ri32(Reg::Rax, OBJECT_HANDLE_PREFIX as i32);
        miss.push(a.jcc_rel32(Cond::Ne));

        // Resolve arena header into `r11` without clobbering `rsi`/`rdx`/`rcx`/`rbp`.
        a.mov_rm(Reg::R11, CTX, OFF_ARENA_BASE);
        a.test_rr(Reg::R11, Reg::R11);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_rr(Reg::Rax, Reg::Rsi);
        a.test_rr32(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::E));
        a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
        a.and_rr32(Reg::R9, Reg::Rax);
        a.shl_ri8(Reg::R9, 3);
        a.add_rr(Reg::R11, Reg::R9);

        // Reject dict-mode and host-collection-override objects.
        a.movzx_rm8(Reg::R9, Reg::R11, ARENA_HDR_FLAGS);
        a.mov_ri32(
            Reg::Rax,
            ARENA_FLAG_DICT_MODE | ARENA_FLAG_HOST_COLLECTION_OVERRIDE,
        );
        a.and_rr32(Reg::R9, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::Ne));

        // Load `shape_id` into `eax`; skip shape 0 (matches Cranelift `emit_mega_prop_get`).
        a.mov_rm32(Reg::Rax, Reg::R11, ARENA_HDR_SHAPE);
        a.test_rr32(Reg::Rax, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::E));

        // Hash `((shape_id.wrapping_mul(MEGA_PROP_HASH_MUL)) ^ atom_plus_one) & 0x7ff`, scaled by 64
        // (2 ways × 32 bytes per 64-byte L1 cache line).
        a.mov_ri32(Reg::R9, crate::vm::MEGA_PROP_HASH_MUL);
        a.imul_rr32(Reg::R9, Reg::Rax);
        a.xor_rr32(Reg::R9, Reg::R8);
        a.shl_ri8(Reg::R9, 64 - 11);
        a.shr_ri8(Reg::R9, 64 - 11 - 6);
        a.add_rr(Reg::R10, Reg::R9);

        // Probe way 0 at offset 0.
        a.mov_rm32(
            Reg::R9,
            Reg::R10,
            offset_of!(crate::vm::MegaPropEntry, shape_id) as i32,
        );
        a.cmp_rr32(Reg::R9, Reg::Rax);
        let j_w1_a = a.jcc_rel32(Cond::Ne);
        a.mov_rm32(
            Reg::R9,
            Reg::R10,
            offset_of!(crate::vm::MegaPropEntry, atom_plus_one) as i32,
        );
        a.cmp_rr32(Reg::R9, Reg::R8);
        let j_w1_b = a.jcc_rel32(Cond::Ne);
        let j_hit = a.jmp_rel32();

        // Probe way 1 at offset 32 (same 64-byte cache line).
        let try_w1_pos = a.pos();
        a.patch_rel32(j_w1_a, try_w1_pos);
        a.patch_rel32(j_w1_b, try_w1_pos);
        a.add_ri64(Reg::R10, 32);
        a.mov_rm32(
            Reg::R9,
            Reg::R10,
            offset_of!(crate::vm::MegaPropEntry, shape_id) as i32,
        );
        a.cmp_rr32(Reg::R9, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::Ne));
        a.mov_rm32(
            Reg::R9,
            Reg::R10,
            offset_of!(crate::vm::MegaPropEntry, atom_plus_one) as i32,
        );
        a.cmp_rr32(Reg::R9, Reg::R8);
        miss.push(a.jcc_rel32(Cond::Ne));

        let hit_tag_pos = a.pos();
        a.patch_rel32(j_hit, hit_tag_pos);

        // Require `FLAG_OWN_DATA` and `slot_idx < INLINE_PROP_SLOTS` and `slot_idx < slot_len`.
        a.mov_rm32(
            Reg::Rax,
            Reg::R10,
            offset_of!(crate::vm::MegaPropEntry, slot_and_flags) as i32,
        );
        a.mov_rr(Reg::R9, Reg::Rax);
        a.shr_ri8(Reg::R9, crate::vm::MegaPropEntry::FLAGS_SHIFT as u8);
        a.mov_ri32(Reg::R10, crate::vm::MegaPropEntry::FLAG_OWN_DATA);
        a.and_rr32(Reg::R9, Reg::R10);
        miss.push(a.jcc_rel32(Cond::E));

        a.mov_ri32(Reg::R10, crate::vm::MegaPropEntry::SLOT_MASK);
        a.and_rr32(Reg::Rax, Reg::R10);
        a.cmp_ri32(Reg::Rax, INLINE_PROP_SLOTS as i32);
        miss.push(a.jcc_rel32(Cond::Ae));

        a.mov_rm32(Reg::R9, Reg::R11, ARENA_OBJ_SLOT_LEN);
        a.cmp_rr32(Reg::R9, Reg::Rax);
        miss.push(a.jcc_rel32(Cond::Be));

        // Hit: load inline slot, bump `ic_hits`, set `ZF=1` (OK), and return.
        a.shl_ri8(Reg::Rax, 3);
        a.add_rr(Reg::R11, Reg::Rax);
        a.mov_rm(Reg::Rax, Reg::R11, ARENA_OBJ_INLINE_SLOTS);
        emit_inc_ctx_u64(a, OFF_IC_HITS);
        a.xor_rr32(Reg::R9, Reg::R9);
        a.ret();

        // Miss: tail-jump to the shared `get_prop` stub with `rsi`/`rdx`/`rcx`/`rbp` intact.
        let miss_pos = a.pos();
        for p in miss {
            a.patch_rel32(p, miss_pos);
        }
        let j_fb = a.jmp_rel32();
        a.patch_rel32(j_fb, fallback_stub_pos);
        pos
    }

    struct BaselineEmitter {
        a: X64Asm,
        exit_ok_patches: Vec<usize>,
        exit_bailout_patches: Vec<usize>,
        exit_error_patches: Vec<usize>,
        exit_fuel_patches: Vec<usize>,
        single_op_patches: Vec<usize>,
        get_prop_patches: Vec<usize>,
        get_prop_mega_patches: Vec<usize>,
        set_prop_patches: Vec<usize>,
        define_own_prop_patches: Vec<usize>,
        get_index_patches: Vec<usize>,
        set_index_patches: Vec<usize>,
        direct_call_patches: Vec<usize>,
        new_obj_patches: Vec<usize>,
        new_arr_patches: Vec<usize>,
        write_barrier_patches: Vec<usize>,
        is_truthy_patches: Vec<usize>,
        add_slow_patches: Vec<usize>,
        make_closure_patches: Vec<usize>,
        push_context_patches: Vec<usize>,
        pop_context_patches: Vec<usize>,
        for_in_has_key_patches: Vec<usize>,
        runtime_op_patches: Vec<usize>,
        construct_patches: Vec<usize>,
        push_try_patches: Vec<usize>,
        pop_try_patches: Vec<usize>,
        guard_obj_hdr_patches: Vec<usize>,
        guard_obj_hdr_get_patches: Vec<usize>,
        pc_patches: Vec<(usize, u32)>,
        embedded_proto_ids: Vec<u32>,
        validity_cells: Vec<std::sync::Arc<crate::vm::ValidityCell>>,
    }

    impl BaselineEmitter {
        fn new(code_len: usize) -> Self {
            Self {
                a: X64Asm::with_capacity(code_len.saturating_mul(16).max(256)),
                exit_ok_patches: Vec::new(),
                exit_bailout_patches: Vec::new(),
                exit_error_patches: Vec::new(),
                exit_fuel_patches: Vec::new(),
                single_op_patches: Vec::new(),
                get_prop_patches: Vec::new(),
                get_prop_mega_patches: Vec::new(),
                set_prop_patches: Vec::new(),
                define_own_prop_patches: Vec::new(),
                get_index_patches: Vec::new(),
                set_index_patches: Vec::new(),
                direct_call_patches: Vec::new(),
                new_obj_patches: Vec::new(),
                new_arr_patches: Vec::new(),
                write_barrier_patches: Vec::new(),
                is_truthy_patches: Vec::new(),
                add_slow_patches: Vec::new(),
                make_closure_patches: Vec::new(),
                push_context_patches: Vec::new(),
                pop_context_patches: Vec::new(),
                for_in_has_key_patches: Vec::new(),
                runtime_op_patches: Vec::new(),
                construct_patches: Vec::new(),
                push_try_patches: Vec::new(),
                pop_try_patches: Vec::new(),
                guard_obj_hdr_patches: Vec::new(),
                guard_obj_hdr_get_patches: Vec::new(),
                pc_patches: Vec::new(),
                embedded_proto_ids: Vec::new(),
                validity_cells: Vec::new(),
            }
        }

        fn emit_prologue(&mut self, proto_id: u32, reg_count: u16) {
            self.a.push(Reg::Rbp);
            self.a.mov_rr(Reg::Rbp, Reg::Rsp);
            self.a.push(Reg::Rbx);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            // Entry RSP % 16 == 8; 6 pushes = 48 bytes; sub 88 aligns RSP % 16 == 0
            // and reserves `[rsp + 0..64]` as an inline `args: [u64; 8]` call buffer.
            self.a.sub_ri64(Reg::Rsp, 88);
            self.a.mov_rr(CTX, Reg::Rdi);
            self.a.mov_mr(CTX, OFF_JIT_FP, Reg::Rbp);
            if proto_id != u32::MAX {
                self.a.mov_ri32(Reg::Rax, proto_id);
                self.a.mov_mr32(CTX, OFF_PROTO_ID, Reg::Rax);
            }
            self.a.mov_ri64(Reg::Rax, u64::from(reg_count));
            self.a.mov_mr(CTX, OFF_REG_COUNT, Reg::Rax);
            reload_cached_ptrs(&mut self.a);
        }

        fn emit_epilogue_restore_ret(&mut self) {
            self.a.mov_rm(Reg::R11, Reg::Rbp, 0);
            self.a.mov_mr(CTX, OFF_JIT_FP, Reg::R11);
            self.a.add_ri64(Reg::Rsp, 88);
            self.a.pop(Reg::R15);
            self.a.pop(Reg::R14);
            self.a.pop(Reg::R13);
            self.a.pop(Reg::R12);
            self.a.pop(Reg::Rbx);
            self.a.pop(Reg::Rbp);
            self.a.ret();
        }

        fn emit_exit_stubs(&mut self, stubs: &SharedBaselineStubs) {
            let ok_pos = self.a.pos();
            for p in self.exit_ok_patches.drain(..) {
                self.a.patch_rel32(p, ok_pos);
            }
            self.a.mov_mr(CTX, OFF_OUT_BITS, Reg::Rax);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_OK_INT as u32);
            self.emit_epilogue_restore_ret();

            let bail_pos = self.a.pos();
            for p in self.exit_bailout_patches.drain(..) {
                self.a.patch_rel32(p, bail_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_BAILOUT as u32);
            self.emit_epilogue_restore_ret();

            let err_pos = self.a.pos();
            for p in self.exit_error_patches.drain(..) {
                self.a.patch_rel32(p, err_pos);
            }
            self.a.mov_ri32(Reg::Rax, 1);
            self.a.mov_mr32(
                CTX,
                offset_of!(JitContext, resume_pc_is_next) as i32,
                Reg::Rax,
            );
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_ERROR as u32);
            self.emit_epilogue_restore_ret();

            let fuel_pos = self.a.pos();
            for p in self.exit_fuel_patches.drain(..) {
                self.a.patch_rel32(p, fuel_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_ri32(Reg::Rax, JIT_STATUS_FUEL_EXHAUSTED as u32);
            self.emit_epilogue_restore_ret();

            // Shared error-unwind landing pad for all trampolines in this function.
            let has_err_tramp = !self.get_prop_patches.is_empty()
                || !self.get_prop_mega_patches.is_empty()
                || !self.set_prop_patches.is_empty()
                || !self.define_own_prop_patches.is_empty()
                || !self.get_index_patches.is_empty()
                || !self.set_index_patches.is_empty()
                || !self.direct_call_patches.is_empty()
                || !self.new_obj_patches.is_empty()
                || !self.new_arr_patches.is_empty()
                || !self.add_slow_patches.is_empty()
                || !self.make_closure_patches.is_empty()
                || !self.push_context_patches.is_empty()
                || !self.runtime_op_patches.is_empty()
                || !self.construct_patches.is_empty();
            let err_unwind_pos = if has_err_tramp {
                let pos = self.a.pos();
                self.a.pop(Reg::Rbp);
                self.a.add_ri64(Reg::Rsp, 8);
                let j_err = self.a.jmp_rel32();
                self.a.patch_rel32(j_err, err_pos);
                pos
            } else {
                err_pos
            };

            // Tiny per-function `slow_single_op` trampoline calling `stubs.single_op`.
            if !self.single_op_patches.is_empty() {
                let stub_pos = self.a.pos();
                for p in self.single_op_patches.drain(..) {
                    self.a.patch_rel32(p, stub_pos);
                }
                self.a.sub_ri64(Reg::Rsp, 8);
                self.a.mov_ri64(Reg::R10, stubs.single_op as u64);
                self.a.call_r(Reg::R10);
                self.a.cmp_ri32(Reg::Rax, SINGLE_OP_OK);
                let ok_ret = self.a.jcc_rel32(Cond::E);
                self.a.cmp_ri32(Reg::Rax, SINGLE_OP_BAILOUT);
                let bail_exit = self.a.jcc_rel32(Cond::E);
                self.a.cmp_ri32(Reg::Rax, SINGLE_OP_RETURN);
                let ret_exit = self.a.jcc_rel32(Cond::E);
                self.a.add_ri64(Reg::Rsp, 16);
                let j_err = self.a.jmp_rel32();
                self.a.patch_rel32(j_err, err_pos);
                let bail_exit_pos = self.a.pos();
                self.a.patch_rel32(bail_exit, bail_exit_pos);
                self.a.add_ri64(Reg::Rsp, 16);
                let j_bail = self.a.jmp_rel32();
                self.a.patch_rel32(j_bail, bail_pos);
                let ret_exit_pos = self.a.pos();
                self.a.patch_rel32(ret_exit, ret_exit_pos);
                self.a.add_ri64(Reg::Rsp, 16);
                self.a.mov_rm(Reg::Rax, CTX, OFF_OUT_BITS);
                let j_ret = self.a.jmp_rel32();
                self.a.patch_rel32(j_ret, ok_pos);
                let ok_ret_pos = self.a.pos();
                self.a.patch_rel32(ok_ret, ok_ret_pos);
                self.a.add_ri64(Reg::Rsp, 8);
                self.a.ret();
            }

            let p = std::mem::take(&mut self.get_prop_patches);
            self.emit_stub_trampoline_err(p, stubs.get_prop, err_unwind_pos);
            let p = std::mem::take(&mut self.get_prop_mega_patches);
            self.emit_stub_trampoline_err(p, stubs.get_prop_mega, err_unwind_pos);
            let p = std::mem::take(&mut self.set_prop_patches);
            self.emit_stub_trampoline_err(p, stubs.set_prop, err_unwind_pos);
            let p = std::mem::take(&mut self.define_own_prop_patches);
            self.emit_stub_trampoline_err(p, stubs.define_own_prop, err_unwind_pos);
            let p = std::mem::take(&mut self.get_index_patches);
            self.emit_stub_trampoline_err(p, stubs.get_index, err_unwind_pos);
            let p = std::mem::take(&mut self.set_index_patches);
            self.emit_stub_trampoline_err(p, stubs.set_index, err_unwind_pos);
            let p = std::mem::take(&mut self.direct_call_patches);
            self.emit_stub_trampoline_err(p, stubs.direct_call, err_unwind_pos);
            let p = std::mem::take(&mut self.new_obj_patches);
            self.emit_stub_trampoline_err(p, stubs.new_obj, err_unwind_pos);
            let p = std::mem::take(&mut self.new_arr_patches);
            self.emit_stub_trampoline_err(p, stubs.new_arr, err_unwind_pos);
            let p = std::mem::take(&mut self.add_slow_patches);
            self.emit_stub_trampoline_err(p, stubs.add_slow, err_unwind_pos);
            let p = std::mem::take(&mut self.make_closure_patches);
            self.emit_stub_trampoline_err(p, stubs.make_closure, err_unwind_pos);
            let p = std::mem::take(&mut self.push_context_patches);
            self.emit_stub_trampoline_err(p, stubs.push_context, err_unwind_pos);
            let p = std::mem::take(&mut self.pop_context_patches);
            self.emit_stub_trampoline_simple(p, stubs.pop_context);
            let p = std::mem::take(&mut self.for_in_has_key_patches);
            self.emit_stub_trampoline_simple(p, stubs.for_in_has_key);
            let p = std::mem::take(&mut self.runtime_op_patches);
            self.emit_stub_trampoline_err(p, stubs.runtime_op, err_unwind_pos);
            let p = std::mem::take(&mut self.construct_patches);
            self.emit_stub_trampoline_err(p, stubs.construct, err_unwind_pos);
            let p = std::mem::take(&mut self.push_try_patches);
            self.emit_stub_trampoline_simple(p, stubs.push_try);
            let p = std::mem::take(&mut self.pop_try_patches);
            self.emit_stub_trampoline_simple(p, stubs.pop_try);
            let p = std::mem::take(&mut self.write_barrier_patches);
            self.emit_stub_trampoline_simple(p, stubs.write_barrier);
            let p = std::mem::take(&mut self.is_truthy_patches);
            self.emit_stub_trampoline_simple(p, stubs.is_truthy);
            let p = std::mem::take(&mut self.guard_obj_hdr_patches);
            self.emit_stub_trampoline_simple(p, stubs.guard_obj_hdr);
            let p = std::mem::take(&mut self.guard_obj_hdr_get_patches);
            self.emit_stub_trampoline_simple(p, stubs.guard_obj_hdr_get);
        }

        fn emit_stub_trampoline_err(
            &mut self,
            patches: Vec<usize>,
            stub_addr: usize,
            err_unwind_pos: usize,
        ) {
            if patches.is_empty() {
                return;
            }
            let pos = self.a.pos();
            for p in patches {
                self.a.patch_rel32(p, pos);
            }
            self.a.push(Reg::Rbp);
            self.a.mov_rr(Reg::Rbp, Reg::Rsp);
            self.a.mov_ri64(Reg::R10, stub_addr as u64);
            self.a.call_r(Reg::R10);
            if let Ok(ret_off) = u32::try_from(self.a.pos()) {
                self.a.call_sites.push(crate::jit::CallSiteEntry {
                    start_off: ret_off,
                    end_off: ret_off,
                    pc: u32::MAX,
                    inline_chain_id: u32::MAX,
                });
            }
            let j_err = self.a.jcc_rel32(Cond::Ne);
            self.a.patch_rel32(j_err, err_unwind_pos);
            self.a.pop(Reg::Rbp);
            self.a.ret();
        }

        fn emit_stub_trampoline_simple(&mut self, patches: Vec<usize>, stub_addr: usize) {
            if patches.is_empty() {
                return;
            }
            let pos = self.a.pos();
            for p in patches {
                self.a.patch_rel32(p, pos);
            }
            self.a.mov_ri64(Reg::R10, stub_addr as u64);
            emit_jmp_r10(&mut self.a);
        }

        fn emit_call_get_prop_stub(
            &mut self,
            pc: u32,
            dst: u16,
            obj: u16,
            name_idx: u16,
            ic_idx: u16,
            atom_plus_one: Option<u32>,
        ) {
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_ri32(Reg::Rdx, u32::from(name_idx));
            self.a.mov_ri32(Reg::Rcx, u32::from(ic_idx));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            if let Some(atom_p1) = atom_plus_one {
                self.a.mov_ri32(Reg::R8, atom_p1);
                let call_off = self.a.call_rel32();
                self.get_prop_mega_patches.push(call_off);
            } else {
                let call_off = self.a.call_rel32();
                self.get_prop_patches.push(call_off);
            }
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_call_set_prop_stub(
            &mut self,
            pc: u32,
            obj: u16,
            name_idx: u16,
            val: u16,
            ic_idx: u16,
            define_own: bool,
        ) {
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
            self.a.mov_ri32(Reg::Rdx, u32::from(name_idx));
            self.a.mov_ri32(Reg::R8, u32::from(ic_idx));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            if define_own {
                self.define_own_prop_patches.push(call_off);
            } else {
                self.set_prop_patches.push(call_off);
            }
        }

        fn emit_call_get_index_stub(&mut self, pc: u32, dst: u16, obj: u16, key: u16) {
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(key));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            self.get_index_patches.push(call_off);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_call_set_index_stub(&mut self, pc: u32, obj: u16, key: u16, val: u16) {
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(key));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            self.set_index_patches.push(call_off);
        }

        fn emit_single_op(&mut self, pc: u32) {
            self.a.mov_ri32(Reg::Rsi, pc);
            let call_off = self.a.call_rel32();
            self.single_op_patches.push(call_off);
        }

        fn emit_load_ctx(&mut self, pc: u32, dst: u16, depth: u16, slot: u16, checked: bool) {
            let mut j_done = None;
            let mut miss = Vec::new();
            if depth <= 8 {
                // Load ctx_bits; fast path requires non-zero and arena_base != 0.
                self.a.mov_rm(Reg::Rax, CTX, OFF_CONTEXT_BITS);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                miss.push(self.a.jcc_rel32(Cond::E));
                self.emit_arena_hdr(&mut miss);

                // Walk `depth` parent links (`dword[ctx_hdr + 8]`).
                for _ in 0..depth {
                    self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                    self.a.test_rr32(Reg::Rcx, Reg::Rcx);
                    miss.push(self.a.jcc_rel32(Cond::E));
                    self.a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
                    self.a.and_rr32(Reg::R9, Reg::Rcx);
                    self.a.shl_ri8(Reg::R9, 3);
                    self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
                    self.a.add_rr(Reg::Rdx, Reg::R9);
                }

                // Guard slot < len (dword[ctx_hdr + 12]).
                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::R9, i32::from(slot));
                miss.push(self.a.jcc_rel32(Cond::Be));

                // Load slot value; checked falls back on TAG_EMPTY, unchecked yields undefined.
                let slot_off = ARENA_CTX_SLOTS + i32::from(slot) * 8;
                self.a.mov_rm(Reg::Rax, Reg::Rdx, slot_off);
                self.a.mov_ri64(Reg::R10, TAG_EMPTY);
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                if checked {
                    miss.push(self.a.jcc_rel32(Cond::E));
                } else {
                    let j_not_empty = self.a.jcc_rel32(Cond::Ne);
                    self.a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
                    let not_empty_pos = self.a.pos();
                    self.a.patch_rel32(j_not_empty, not_empty_pos);
                }

                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                j_done = Some(self.a.jmp_rel32());
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            if checked {
                self.emit_single_op(pc);
            } else {
                self.a.mov_mr(CTX, OFF_FUEL, FUEL);
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_ri32(Reg::Rsi, u32::from(depth));
                self.a.mov_ri32(Reg::Rdx, u32::from(slot));
                self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_LOAD_CTX);
                self.a.call_r(Reg::Rax);
                reload_cached_ptrs(&mut self.a);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            }

            if let Some(j) = j_done {
                let done_pos = self.a.pos();
                self.a.patch_rel32(j, done_pos);
            }
        }

        fn emit_store_ctx(&mut self, pc: u32, depth: u16, slot: u16, src: u16, checked: bool) {
            let mut j_done = None;
            let mut miss = Vec::new();
            if depth <= 8 {
                // Load ctx_bits; fast path requires non-zero and arena_base != 0.
                self.a.mov_rm(Reg::Rax, CTX, OFF_CONTEXT_BITS);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                miss.push(self.a.jcc_rel32(Cond::E));
                self.emit_arena_hdr(&mut miss);

                // Walk `depth` parent links (`dword[ctx_hdr + 8]`).
                for _ in 0..depth {
                    self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                    self.a.test_rr32(Reg::Rcx, Reg::Rcx);
                    miss.push(self.a.jcc_rel32(Cond::E));
                    self.a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
                    self.a.and_rr32(Reg::R9, Reg::Rcx);
                    self.a.shl_ri8(Reg::R9, 3);
                    self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
                    self.a.add_rr(Reg::Rdx, Reg::R9);
                }

                // Guard slot < len (dword[ctx_hdr + 12]).
                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::R9, i32::from(slot));
                miss.push(self.a.jcc_rel32(Cond::Be));

                // Store value into `qword[ctx_hdr + 16 + slot * 8]`, then sticky write barrier.
                let slot_off = ARENA_CTX_SLOTS + i32::from(slot) * 8;
                if checked {
                    self.a.mov_rm(Reg::Rax, Reg::Rdx, slot_off);
                    self.a.mov_ri64(Reg::R10, TAG_EMPTY);
                    self.a.cmp_rr(Reg::Rax, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::E));
                }
                self.a.mov_rm(Reg::R8, REGS, reg_off(src));
                self.a.mov_mr(Reg::Rdx, slot_off, Reg::R8);
                self.emit_arena_write_barrier(Reg::Rcx, Reg::Rdx, Reg::R8);
                j_done = Some(self.a.jmp_rel32());
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            if checked {
                self.emit_single_op(pc);
            } else {
                self.a.mov_mr(CTX, OFF_FUEL, FUEL);
                self.a.mov_rm(Reg::Rcx, REGS, reg_off(src));
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_ri32(Reg::Rsi, u32::from(depth));
                self.a.mov_ri32(Reg::Rdx, u32::from(slot));
                self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_STORE_CTX);
                self.a.call_r(Reg::Rax);
                reload_cached_ptrs(&mut self.a);
                self.emit_check_i32_error(pc);
            }

            if let Some(j) = j_done {
                let done_pos = self.a.pos();
                self.a.patch_rel32(j, done_pos);
            }
        }

        /// Checks `ctx.has_error != 0` without clobbering `rax`; sets `resume_pc = pc` on error.
        fn emit_check_has_error(&mut self, pc: u32) {
            self.a.mov_rm32(Reg::Rcx, CTX, OFF_HAS_ERROR);
            self.a.test_rr32(Reg::Rcx, Reg::Rcx);
            let ok = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri32(Reg::Rcx, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rcx);
            let j_err = self.a.jmp_rel32();
            self.exit_error_patches.push(j_err);
            let ok_pos = self.a.pos();
            self.a.patch_rel32(ok, ok_pos);
        }

        /// Checks `eax != 0` after an `i32`-returning helper; sets `resume_pc = pc` on error.
        fn emit_check_i32_error(&mut self, pc: u32) {
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let ok = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri32(Reg::Rcx, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rcx);
            let j_err = self.a.jmp_rel32();
            self.exit_error_patches.push(j_err);
            let ok_pos = self.a.pos();
            self.a.patch_rel32(ok, ok_pos);
        }

        /// Guards `(Rax >> 32) == prefix`. Clobbers `R9`, `R10`.
        fn emit_guard_handle_prefix(&mut self, prefix: u64, miss: &mut Vec<usize>) {
            emit_guard_handle_prefix_into(&mut self.a, prefix, miss);
        }

        /// Given `Rax = handle_bits` (already checked for the expected handle prefix),
        /// checks `arena_base != 0` and `(u32)Rax != 0`, then leaves zero-extended
        /// `cell_off` in `Rcx` and `hdr_ptr = arena_base + ((cell_off & arena_mask) << 3)` in `Rdx`.
        /// Clobbers `R9`, `R10`.
        fn emit_arena_hdr(&mut self, miss: &mut Vec<usize>) {
            emit_arena_hdr_into(&mut self.a, miss);
        }

        /// Emits a sticky-mark arena write barrier after storing `val_reg` into cell
        /// `(cell_off_reg, hdr_reg)`. Calls `JitHelpers::barrier_cell(CTX, cell_off)` if
        /// `(val_reg >> 48) == 0xfffd` and `byte[hdr_reg + 5] == CellState::Old (2)`.
        /// Preserves `CTX`, `REGS`, `FAST_META`, `INLINE_SLOTS`, and `FUEL`.
        fn emit_arena_write_barrier(&mut self, cell_off_reg: Reg, hdr_reg: Reg, val_reg: Reg) {
            self.a.mov_rr(Reg::Rax, val_reg);
            self.a.shr_ri8(Reg::Rax, 48);
            self.a.cmp_ri32(Reg::Rax, 0xfffd);
            let skip1 = self.a.jcc_rel32(Cond::Ne);

            self.a.movzx_rm8(Reg::Rax, hdr_reg, ARENA_HDR_STATE);
            self.a.cmp_ri32(Reg::Rax, ARENA_CELL_STATE_OLD);
            let skip2 = self.a.jcc_rel32(Cond::Ne);

            if cell_off_reg != Reg::Rsi {
                self.a.mov_rr(Reg::Rsi, cell_off_reg);
            }
            let call_off = self.a.call_rel32();
            self.write_barrier_patches.push(call_off);

            let done = self.a.pos();
            self.a.patch_rel32(skip1, done);
            self.a.patch_rel32(skip2, done);
        }

        fn emit_load_const_str(&mut self, pc: u32, dst: u16, idx: u16) {
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_LOAD_CONST_STR);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        #[cfg(feature = "ic-check")]
        fn emit_ic_check_global_hit(&mut self, name_idx: u16) {
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm32(Reg::Rsi, CTX, OFF_PROTO_ID);
            self.a.mov_ri32(Reg::Rdx, u32::from(name_idx));
            self.a.mov_ri32(Reg::R8, 1);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_IC_CHECK_GLOBAL_HIT);
            self.a.call_r(Reg::Rax);
        }

        #[cfg(feature = "ic-check")]
        fn emit_ic_check_global_var_ptr(&mut self, name_idx: u16, is_write: u32) {
            self.a.mov_mr(Reg::Rsp, 8, Reg::Rcx);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rr(Reg::Rsi, Reg::Rcx);
            self.a.mov_rm32(Reg::Rdx, CTX, OFF_PROTO_ID);
            self.a.mov_ri32(Reg::Rcx, u32::from(name_idx));
            self.a.mov_ri32(Reg::R8, is_write);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a
                .mov_rm(Reg::Rax, Reg::Rax, OFF_IC_CHECK_GLOBAL_VAR_PTR);
            self.a.call_r(Reg::Rax);
            self.a.mov_rm(Reg::Rcx, Reg::Rsp, 8);
        }

        #[cfg(feature = "ic-check")]
        fn emit_ic_check_prop_hit(&mut self, obj: u16, name_idx: u16, ic_idx: u16, kind_code: u32) {
            self.a.mov_mr(Reg::Rsp, 8, Reg::Rax);
            self.a.mov_rr(Reg::R9, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm32(Reg::Rdx, CTX, OFF_PROTO_ID);
            self.a.mov_ri32(Reg::Rcx, u32::from(name_idx));
            self.a.mov_ri32(Reg::R8, u32::from(ic_idx));
            self.a.mov_ri32(Reg::R10, kind_code);
            self.a.mov_mr(Reg::Rsp, 0, Reg::R10);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_IC_CHECK_PROP_HIT);
            self.a.call_r(Reg::Rax);
            self.a.mov_rm(Reg::Rax, Reg::Rsp, 8);
        }

        fn emit_get_global(&mut self, proto: &FunctionProto, pc: u32, dst: u16, name_idx: u16) {
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_LEN);
            self.a.mov_ri32(Reg::Rcx, u32::from(name_idx));
            self.a.cmp_rr(Reg::Rcx, Reg::Rax);
            let s1 = self.a.jcc_rel32(Cond::Ae);

            let byte_off = (usize::from(name_idx) * SIZE_GLOBAL_IC) as i32;
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_PTR);
            self.a
                .mov_rm32(Reg::R8, Reg::Rax, byte_off + OFF_GIC_LEX_SLOT);
            self.a.cmp_ri32(Reg::R8, -1i32);
            let j_global_this = self.a.jcc_rel32(Cond::E);

            // GlobalLexCell inline fast path (realm 0 only).
            self.a.mov_rm32(Reg::R9, CTX, OFF_REALM_INDEX);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_lex_realm = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_rm(Reg::Rcx, CTX, OFF_GLOBAL_LEX_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let s_lex_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm32(Reg::R9, CTX, OFF_GLOBAL_LEX_LEN);
            self.a.cmp_rr32(Reg::R8, Reg::R9);
            let s_lex_oob = self.a.jcc_rel32(Cond::Ae);
            self.a.shl_ri8(Reg::R8, 4);
            self.a.add_rr(Reg::Rcx, Reg::R8);
            self.a.movzx_rm8(Reg::R9, Reg::Rcx, OFF_LEX_INITIALIZED);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_lex_tdz = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm(Reg::Rax, Reg::Rcx, OFF_LEX_VALUE);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_done_lex = self.a.jmp_rel32();

            let global_this_pos = self.a.pos();
            self.a.patch_rel32(j_global_this, global_this_pos);
            // Direct globalThis slot fast path guarded by global_struct_epoch (realm 0 only).
            self.a.mov_rm32(Reg::R9, CTX, OFF_REALM_INDEX);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let j_var_miss_realm = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_rm(Reg::Rdx, CTX, OFF_GLOBAL_STRUCT_EPOCH_PTR);
            self.a.mov_rm(Reg::Rdx, Reg::Rdx, 0);
            self.a.test_rr(Reg::Rdx, Reg::Rdx);
            let j_var_miss_zero = self.a.jcc_rel32(Cond::E);
            self.a
                .mov_rm(Reg::R8, Reg::Rax, byte_off + OFF_GIC_VAR_STRUCT_EPOCH);
            self.a.cmp_rr(Reg::R8, Reg::Rdx);
            let j_var_miss_epoch = self.a.jcc_rel32(Cond::Ne);
            self.a
                .mov_rm(Reg::Rcx, Reg::Rax, byte_off + OFF_GIC_VAR_CELL_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let j_var_arena_hit = self.a.jcc_rel32(Cond::Ne);
            let allow_missing_for_typeof = matches!(
                proto.code.get((pc + 1) as usize),
                Some(OpCode::Typeof { src, .. }) if *src == dst
            );
            self.a
                .mov_rm32(Reg::R8, Reg::Rax, byte_off + OFF_GIC_VAR_DICT_IDX);
            self.a.cmp_ri32(Reg::R8, -1i32);
            let (j_var_miss_dict_idx, j_missing_check) = if allow_missing_for_typeof {
                (None, Some(self.a.jcc_rel32(Cond::E)))
            } else {
                (Some(self.a.jcc_rel32(Cond::E)), None)
            };
            self.a.mov_rm(Reg::Rcx, CTX, OFF_GLOBAL_DICT_ENTRIES_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let j_var_miss_dict_ptr = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm32(Reg::R9, CTX, OFF_GLOBAL_DICT_ENTRIES_LEN);
            self.a.cmp_rr32(Reg::R8, Reg::R9);
            let j_var_miss_dict_oob = self.a.jcc_rel32(Cond::Ae);
            self.a.mov_ri32(Reg::R9, DICT_ENTRY_STRIDE);
            self.a.imul_rr32(Reg::R8, Reg::R9);
            self.a.add_rr(Reg::Rcx, Reg::R8);
            self.a.add_ri64(Reg::Rcx, DICT_ENTRY_VALUE_OFFSET);
            let var_hit_pos = self.a.pos();
            self.a.patch_rel32(j_var_arena_hit, var_hit_pos);
            #[cfg(feature = "ic-check")]
            self.emit_ic_check_global_var_ptr(name_idx, 0);
            self.a.mov_rm(Reg::Rax, Reg::Rcx, 0);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            #[cfg(feature = "ic-check")]
            self.emit_ic_check_global_hit(name_idx);
            let j_done_var = self.a.jmp_rel32();

            let (j_missing_not_set, j_done_missing) = if let Some(j_mc) = j_missing_check {
                let missing_pos = self.a.pos();
                self.a.patch_rel32(j_mc, missing_pos);
                self.a
                    .movzx_rm8(Reg::R9, Reg::Rax, byte_off + OFF_GIC_MISSING_TYPEOF);
                self.a.test_rr32(Reg::R9, Reg::R9);
                let j_not_set = self.a.jcc_rel32(Cond::E);
                self.a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                (Some(j_not_set), Some(self.a.jmp_rel32()))
            } else {
                (None, None)
            };

            let check_epoch_pos = self.a.pos();
            self.a.patch_rel32(j_var_miss_realm, check_epoch_pos);
            self.a.patch_rel32(j_var_miss_zero, check_epoch_pos);
            self.a.patch_rel32(j_var_miss_epoch, check_epoch_pos);
            if let Some(j) = j_var_miss_dict_idx {
                self.a.patch_rel32(j, check_epoch_pos);
            }
            if let Some(j) = j_missing_not_set {
                self.a.patch_rel32(j, check_epoch_pos);
            }
            self.a.patch_rel32(j_var_miss_dict_ptr, check_epoch_pos);
            self.a.patch_rel32(j_var_miss_dict_oob, check_epoch_pos);
            self.a.mov_rm(Reg::Rdx, CTX, OFF_GLOBAL_EPOCH_PTR);
            self.a.mov_rm(Reg::Rdx, Reg::Rdx, 0);
            self.a.test_rr(Reg::Rdx, Reg::Rdx);
            let s2 = self.a.jcc_rel32(Cond::E);

            self.a
                .mov_rm(Reg::Rcx, Reg::Rax, byte_off + OFF_GIC_E0_EPOCH);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let j_hit0 = self.a.jcc_rel32(Cond::E);

            self.a
                .mov_rm(Reg::Rcx, Reg::Rax, byte_off + OFF_GIC_E1_EPOCH);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let s3 = self.a.jcc_rel32(Cond::Ne);

            self.a
                .mov_rm(Reg::Rax, Reg::Rax, byte_off + OFF_GIC_E1_VALUE);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            #[cfg(feature = "ic-check")]
            self.emit_ic_check_global_hit(name_idx);
            let j_done1 = self.a.jmp_rel32();

            let hit0_pos = self.a.pos();
            self.a.patch_rel32(j_hit0, hit0_pos);
            self.a
                .mov_rm(Reg::Rax, Reg::Rax, byte_off + OFF_GIC_E0_VALUE);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            #[cfg(feature = "ic-check")]
            self.emit_ic_check_global_hit(name_idx);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s_lex_realm, slow_pos);
            self.a.patch_rel32(s_lex_null, slow_pos);
            self.a.patch_rel32(s_lex_oob, slow_pos);
            self.a.patch_rel32(s_lex_tdz, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(s3, slow_pos);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(name_idx));
            self.a
                .mov_ri32(Reg::Rdx, u32::from(allow_missing_for_typeof));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_GET_GLOBAL);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_done1, done_pos);
            self.a.patch_rel32(j_done_lex, done_pos);
            self.a.patch_rel32(j_done_var, done_pos);
            if let Some(j) = j_done_missing {
                self.a.patch_rel32(j, done_pos);
            }
        }

        fn emit_set_global(&mut self, pc: u32, name_idx: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_LEN);
            self.a.mov_ri32(Reg::Rcx, u32::from(name_idx));
            self.a.cmp_rr(Reg::Rcx, Reg::Rax);
            let s1 = self.a.jcc_rel32(Cond::Ae);

            let byte_off = (usize::from(name_idx) * SIZE_GLOBAL_IC) as i32;
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_PTR);
            self.a
                .mov_rm32(Reg::R8, Reg::Rax, byte_off + OFF_GIC_LEX_SLOT);
            self.a.cmp_ri32(Reg::R8, -1i32);
            let j_var_check = self.a.jcc_rel32(Cond::E);

            // GlobalLexCell inline fast path (realm 0 only).
            self.a.mov_rm32(Reg::R9, CTX, OFF_REALM_INDEX);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_realm = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_rm(Reg::Rcx, CTX, OFF_GLOBAL_LEX_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let s_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm32(Reg::R9, CTX, OFF_GLOBAL_LEX_LEN);
            self.a.cmp_rr32(Reg::R8, Reg::R9);
            let s_oob = self.a.jcc_rel32(Cond::Ae);
            self.a.shl_ri8(Reg::R8, 4);
            self.a.add_rr(Reg::Rcx, Reg::R8);
            self.a.movzx_rm8(Reg::R9, Reg::Rcx, OFF_LEX_INITIALIZED);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_tdz = self.a.jcc_rel32(Cond::E);
            self.a.movzx_rm8(Reg::R9, Reg::Rcx, OFF_LEX_IS_CONST);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_const = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(src));
            self.a.mov_mr(Reg::Rcx, OFF_LEX_VALUE, Reg::Rdx);
            let j_done_lex = self.a.jmp_rel32();

            // Direct globalThis slot fast path guarded by global_struct_epoch (realm 0, writable).
            let var_check_pos = self.a.pos();
            self.a.patch_rel32(j_var_check, var_check_pos);
            self.a.mov_rm32(Reg::R9, CTX, OFF_REALM_INDEX);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_var_realm = self.a.jcc_rel32(Cond::Ne);
            self.a
                .movzx_rm8(Reg::R9, Reg::Rax, byte_off + OFF_GIC_VAR_WRITABLE);
            self.a.test_rr32(Reg::R9, Reg::R9);
            let s_var_ro = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm(Reg::Rdx, CTX, OFF_GLOBAL_STRUCT_EPOCH_PTR);
            self.a.mov_rm(Reg::Rdx, Reg::Rdx, 0);
            self.a.test_rr(Reg::Rdx, Reg::Rdx);
            let s_var_zero = self.a.jcc_rel32(Cond::E);
            self.a
                .mov_rm(Reg::R8, Reg::Rax, byte_off + OFF_GIC_VAR_STRUCT_EPOCH);
            self.a.cmp_rr(Reg::R8, Reg::Rdx);
            let s_var_epoch = self.a.jcc_rel32(Cond::Ne);
            self.a
                .mov_rm(Reg::Rcx, Reg::Rax, byte_off + OFF_GIC_VAR_CELL_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let j_var_arena_store = self.a.jcc_rel32(Cond::Ne);
            self.a
                .mov_rm32(Reg::R8, Reg::Rax, byte_off + OFF_GIC_VAR_DICT_IDX);
            self.a.cmp_ri32(Reg::R8, -1i32);
            let s_var_dict_idx = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm(Reg::Rcx, CTX, OFF_GLOBAL_DICT_ENTRIES_PTR);
            self.a.test_rr(Reg::Rcx, Reg::Rcx);
            let s_var_dict_ptr = self.a.jcc_rel32(Cond::E);
            self.a.mov_rm32(Reg::R9, CTX, OFF_GLOBAL_DICT_ENTRIES_LEN);
            self.a.cmp_rr32(Reg::R8, Reg::R9);
            let s_var_dict_oob = self.a.jcc_rel32(Cond::Ae);
            self.a.mov_ri32(Reg::R9, DICT_ENTRY_STRIDE);
            self.a.imul_rr32(Reg::R8, Reg::R9);
            self.a.add_rr(Reg::Rcx, Reg::R8);
            self.a.add_ri64(Reg::Rcx, DICT_ENTRY_VALUE_OFFSET);
            let var_store_pos = self.a.pos();
            self.a.patch_rel32(j_var_arena_store, var_store_pos);
            #[cfg(feature = "ic-check")]
            self.emit_ic_check_global_var_ptr(name_idx, 1);
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(src));
            self.a.mov_mr(Reg::Rcx, 0, Reg::Rdx);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s_realm, slow_pos);
            self.a.patch_rel32(s_null, slow_pos);
            self.a.patch_rel32(s_oob, slow_pos);
            self.a.patch_rel32(s_tdz, slow_pos);
            self.a.patch_rel32(s_const, slow_pos);
            self.a.patch_rel32(s_var_realm, slow_pos);
            self.a.patch_rel32(s_var_ro, slow_pos);
            self.a.patch_rel32(s_var_zero, slow_pos);
            self.a.patch_rel32(s_var_epoch, slow_pos);
            self.a.patch_rel32(s_var_dict_idx, slow_pos);
            self.a.patch_rel32(s_var_dict_ptr, slow_pos);
            self.a.patch_rel32(s_var_dict_oob, slow_pos);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(src));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(name_idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_SET_GLOBAL);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_done_lex, done_pos);
        }

        fn emit_get_prop_ic(
            &mut self,
            proto: &FunctionProto,
            pc: u32,
            dst: u16,
            obj: u16,
            name_idx: u16,
            ic_idx: u16,
        ) {
            let mut done_jumps = Vec::new();
            let mut miss = Vec::new();
            let is_length = matches!(
                proto.constants.get(usize::from(name_idx)),
                Some(Constant::String(s)) if s.as_ref() == "length"
            );
            let ic_slot = proto
                .ic_slot(usize::from(ic_idx))
                .filter(|ic| ic.state() != IcState::Megamorphic);

            if is_length && proto.code.len() > 256 {
                // Fast `.length` for Arrays and Strings.
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.a.mov_rr(Reg::R9, Reg::Rax);
                self.a.shr_ri8(Reg::R9, 32);
                self.a.mov_ri32(Reg::R10, ARRAY_HANDLE_PREFIX as u32);
                self.a.cmp_rr(Reg::R9, Reg::R10);
                let try_str = self.a.jcc_rel32(Cond::Ne);

                self.emit_arena_hdr(&mut miss);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.cmp_ri32(Reg::Rcx, FAST_META_ARRAY as i32);
                let arr_ok1 = self.a.jcc_rel32(Cond::E);
                self.a.cmp_ri32(Reg::Rcx, FAST_META_INLINE_ARRAY as i32);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                let arr_ok_pos = self.a.pos();
                self.a.patch_rel32(arr_ok1, arr_ok_pos);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::Rax, i32::MAX);
                miss.push(self.a.jcc_rel32(Cond::A));
                self.emit_store_smi_rax(dst);
                emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                done_jumps.push(self.a.jmp_rel32());

                let try_str_pos = self.a.pos();
                self.a.patch_rel32(try_str, try_str_pos);
                self.a.mov_ri32(Reg::R10, STRING_HANDLE_PREFIX as u32);
                self.a.cmp_rr(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                self.emit_arena_hdr(&mut miss);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::Rax, i32::MAX);
                miss.push(self.a.jcc_rel32(Cond::A));
                self.emit_store_smi_rax(dst);
                emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                done_jumps.push(self.a.jmp_rel32());
            } else if let Some(ic) = ic_slot {
                let inline_entries: Vec<_> = ic
                    .entries()
                    .iter()
                    .take(4)
                    .filter(|e| (e.slot as usize) < INLINE_PROP_SLOTS)
                    .collect();
                let proto_entries: Vec<_> = ic
                    .as_full()
                    .map(|full| {
                        full.proto_entries()
                            .iter()
                            .filter_map(Option::as_ref)
                            .take(4)
                            .filter(|e| {
                                e.getter.is_none()
                                    && e.receiver_kind == crate::value::HeapKind::Object
                                    && (e.holder_slot as usize) < INLINE_PROP_SLOTS
                                    && e.is_cell_valid()
                            })
                            .collect()
                    })
                    .unwrap_or_default();

                if !inline_entries.is_empty() || !proto_entries.is_empty() {
                    self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                    let call_off = self.a.call_rel32();
                    self.guard_obj_hdr_get_patches.push(call_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    miss.push(self.a.jcc_rel32(Cond::E));

                    self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                    let total_arms = inline_entries.len() + proto_entries.len();
                    let last_arm = total_arms - 1;

                    for (idx, entry) in inline_entries.iter().enumerate() {
                        self.a.cmp_ri32(Reg::Rcx, entry.shape.0 as i32);
                        let next_entry = if idx < last_arm {
                            Some(self.a.jcc_rel32(Cond::Ne))
                        } else {
                            miss.push(self.a.jcc_rel32(Cond::Ne));
                            None
                        };

                        self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                        self.a.cmp_ri32(Reg::R9, entry.slot as i32);
                        miss.push(self.a.jcc_rel32(Cond::Be));

                        let off = ARENA_OBJ_INLINE_SLOTS + (entry.slot as i32) * 8;
                        self.a.mov_rm(Reg::Rax, Reg::Rdx, off);
                        #[cfg(feature = "ic-check")]
                        self.emit_ic_check_prop_hit(obj, name_idx, ic_idx, 2);
                        self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());

                        if let Some(ne) = next_entry {
                            let next_pos = self.a.pos();
                            self.a.patch_rel32(ne, next_pos);
                        }
                    }

                    let own_count = inline_entries.len();
                    for (pidx, entry) in proto_entries.iter().enumerate() {
                        let arm_idx = own_count + pidx;
                        let is_last = arm_idx == last_arm;
                        let mut next_arm = Vec::new();
                        let expected_proto_idx = entry.expected_proto.map_or(0, |h| h.index());
                        let holder_idx = entry.holder_handle.index();
                        let direct_proto_shape = entry.proto_shape.filter(|_| {
                            expected_proto_idx != 0 && holder_idx == expected_proto_idx
                        });

                        self.a.mov_ri32(Reg::R10, entry.receiver_shape.0);
                        self.a.cmp_rr32(Reg::Rcx, Reg::R10);
                        let j_shape = self.a.jcc_rel32(Cond::Ne);
                        if is_last {
                            miss.push(j_shape);
                        } else {
                            next_arm.push(j_shape);
                        }

                        if let Some(ps) = direct_proto_shape {
                            // 1-hop direct prototype read: check proto != 0 and holder shape == ps.
                            self.a.mov_rm32(Reg::R8, Reg::Rdx, ARENA_HDR_PROTO);
                            self.a.test_rr32(Reg::R8, Reg::R8);
                            let j_proto = self.a.jcc_rel32(Cond::E);
                            if is_last {
                                miss.push(j_proto);
                            } else {
                                next_arm.push(j_proto);
                            }

                            // Resolve proto header in `r8` (preserving `rdx` and `rcx`).
                            self.a.mov_rm(Reg::R9, CTX, OFF_ARENA_BASE);
                            self.a.test_rr(Reg::R9, Reg::R9);
                            miss.push(self.a.jcc_rel32(Cond::E));
                            self.a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
                            self.a.and_rr32(Reg::R8, Reg::R10);
                            self.a.shl_ri8(Reg::R8, 3);
                            self.a.add_rr(Reg::R8, Reg::R9);

                            // Reject dict-mode holder and verify cached prototype shape.
                            self.a.movzx_rm8(Reg::R9, Reg::R8, ARENA_HDR_FLAGS);
                            self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                            self.a.and_rr32(Reg::R9, Reg::R10);
                            let j_dict = self.a.jcc_rel32(Cond::Ne);
                            if is_last {
                                miss.push(j_dict);
                            } else {
                                next_arm.push(j_dict);
                            }

                            self.a.mov_rm32(Reg::R9, Reg::R8, ARENA_HDR_SHAPE);
                            self.a.mov_ri32(Reg::R10, ps.0);
                            self.a.cmp_rr32(Reg::R9, Reg::R10);
                            let j_ps = self.a.jcc_rel32(Cond::Ne);
                            if is_last {
                                miss.push(j_ps);
                            } else {
                                next_arm.push(j_ps);
                            }
                        } else {
                            // General prototype-chain hit: check expected_proto, validity cell, and holder.
                            self.a.mov_rm32(Reg::R8, Reg::Rdx, ARENA_HDR_PROTO);
                            self.a.mov_ri32(Reg::R10, expected_proto_idx);
                            self.a.cmp_rr32(Reg::R8, Reg::R10);
                            let j_proto = self.a.jcc_rel32(Cond::Ne);
                            if is_last {
                                miss.push(j_proto);
                            } else {
                                next_arm.push(j_proto);
                            }

                            if let Some(guard) = entry.cell.as_ref() {
                                self.a.mov_ri64(Reg::R9, guard.version_ptr() as u64);
                                self.a.mov_rm32(Reg::R9, Reg::R9, 0);
                                self.a.mov_ri32(Reg::R10, guard.version);
                                self.a.cmp_rr32(Reg::R9, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                                self.validity_cells.push(std::sync::Arc::clone(&guard.cell));
                            }

                            // Resolve holder object header in `r8` (preserving `rdx` and `rcx`).
                            self.a.mov_rm(Reg::R8, CTX, OFF_ARENA_BASE);
                            self.a.test_rr(Reg::R8, Reg::R8);
                            miss.push(self.a.jcc_rel32(Cond::E));
                            self.a.mov_ri32(Reg::R10, holder_idx);
                            self.a.test_rr32(Reg::R10, Reg::R10);
                            miss.push(self.a.jcc_rel32(Cond::E));
                            self.a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
                            self.a.and_rr32(Reg::R9, Reg::R10);
                            self.a.shl_ri8(Reg::R9, 3);
                            self.a.add_rr(Reg::R8, Reg::R9);

                            // Reject dict-mode holder and verify optional cached holder shape.
                            self.a.movzx_rm8(Reg::R9, Reg::R8, ARENA_HDR_FLAGS);
                            self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                            self.a.and_rr32(Reg::R9, Reg::R10);
                            miss.push(self.a.jcc_rel32(Cond::Ne));

                            if let Some(ps) = entry.proto_shape {
                                self.a.mov_rm32(Reg::R9, Reg::R8, ARENA_HDR_SHAPE);
                                self.a.mov_ri32(Reg::R10, ps.0);
                                self.a.cmp_rr32(Reg::R9, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                        }

                        self.a.mov_rm32(Reg::R9, Reg::R8, ARENA_OBJ_SLOT_LEN);
                        self.a.cmp_ri32(Reg::R9, entry.holder_slot as i32);
                        miss.push(self.a.jcc_rel32(Cond::Be));

                        let off = ARENA_OBJ_INLINE_SLOTS + (entry.holder_slot as i32) * 8;
                        self.a.mov_rm(Reg::Rax, Reg::R8, off);
                        #[cfg(feature = "ic-check")]
                        self.emit_ic_check_prop_hit(obj, name_idx, ic_idx, 3);
                        self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());

                        if !next_arm.is_empty() {
                            let next_pos = self.a.pos();
                            for j in next_arm {
                                self.a.patch_rel32(j, next_pos);
                            }
                        }
                    }
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            let atom_plus_one = if !cfg!(feature = "ic-check") {
                proto
                    .const_keys
                    .get(usize::from(name_idx))
                    .and_then(|k| match k {
                        Some(crate::atom::PropertyKey::String(atom)) if atom.0 < u32::MAX => {
                            Some(atom.0 + 1)
                        }
                        _ => None,
                    })
            } else {
                None
            };
            self.emit_call_get_prop_stub(pc, dst, obj, name_idx, ic_idx, atom_plus_one);

            let done_pos = self.a.pos();
            for j in done_jumps {
                self.a.patch_rel32(j, done_pos);
            }
        }

        #[allow(clippy::too_many_arguments)]
        fn emit_set_prop_ic(
            &mut self,
            proto: &FunctionProto,
            pc: u32,
            obj: u16,
            name_idx: u16,
            val: u16,
            ic_idx: u16,
            define_own: bool,
        ) {
            let mut done_jumps = Vec::new();
            let mut miss = Vec::new();
            if let Some(ic) = proto
                .ic_slot(usize::from(ic_idx))
                .filter(|ic| ic.state() != IcState::Megamorphic)
            {
                let inline_entries: Vec<_> = ic
                    .entries()
                    .iter()
                    .take(4)
                    .filter(|e| (e.slot as usize) < INLINE_PROP_SLOTS)
                    .collect();
                if !inline_entries.is_empty() {
                    self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                    let call_off = self.a.call_rel32();
                    self.guard_obj_hdr_patches.push(call_off);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    miss.push(self.a.jcc_rel32(Cond::E));

                    // Reject frozen and prototype objects (dict mode was checked by guard stub).
                    self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                    self.a
                        .mov_ri32(Reg::R10, ARENA_FLAG_FROZEN | ARENA_FLAG_IS_PROTOTYPE);
                    self.a.and_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ne));

                    self.a.mov_rr(Reg::R8, Reg::Rcx);
                    self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                    let last = inline_entries.len() - 1;
                    for (idx, entry) in inline_entries.iter().enumerate() {
                        self.a.cmp_ri32(Reg::Rcx, entry.shape.0 as i32);
                        let next_entry = if idx < last {
                            Some(self.a.jcc_rel32(Cond::Ne))
                        } else {
                            miss.push(self.a.jcc_rel32(Cond::Ne));
                            None
                        };

                        self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                        self.a.cmp_ri32(Reg::R9, entry.slot as i32);
                        miss.push(self.a.jcc_rel32(Cond::Be));

                        self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
                        let off = ARENA_OBJ_INLINE_SLOTS + (entry.slot as i32) * 8;
                        self.a.mov_mr(Reg::Rdx, off, Reg::Rcx);
                        self.emit_arena_write_barrier(Reg::R8, Reg::Rdx, Reg::Rcx);

                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());

                        if let Some(ne) = next_entry {
                            let next_pos = self.a.pos();
                            self.a.patch_rel32(ne, next_pos);
                        }
                    }
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_call_set_prop_stub(pc, obj, name_idx, val, ic_idx, define_own);

            let done_pos = self.a.pos();
            for j in done_jumps {
                self.a.patch_rel32(j, done_pos);
            }
        }

        #[cfg(not(feature = "ic-check"))]
        fn collect_private_entries(proto: &FunctionProto, ic_idx: u16) -> Vec<(u32, u32)> {
            let Some(slot) = proto.ic_slot(usize::from(ic_idx)) else {
                return Vec::new();
            };
            let mut out = Vec::new();
            match slot {
                crate::ic::IcSlot::Empty => {}
                crate::ic::IcSlot::MonoOwn(e) => {
                    if e.slot != u32::MAX {
                        out.push((e.shape.0, e.slot));
                    }
                }
                crate::ic::IcSlot::Full(ic) => {
                    if ic.state() == IcState::Megamorphic
                        || ic.proto_count() != 0
                        || ic.setter_count() != 0
                    {
                        return Vec::new();
                    }
                    for entry in ic.entries() {
                        if out.len() >= 4 {
                            break;
                        }
                        if entry.slot != u32::MAX {
                            out.push((entry.shape.0, entry.slot));
                        }
                    }
                }
            }
            out
        }

        /// Resolves overflow slot address for object header in `Rdx`.
        /// On hit, leaves overflow cell handle in `R11`, overflow header pointer in `R9`,
        /// and returns the byte offset inside the overflow cell (`24 + ov_idx * 8`).
        #[cfg(not(feature = "ic-check"))]
        fn emit_private_overflow_addr(&mut self, slot: u32, miss: &mut Vec<usize>) -> Option<i32> {
            let ov_idx = slot.checked_sub(INLINE_PROP_SLOTS as u32)?;
            let ov_off = 24i32.checked_add(i32::try_from(ov_idx.checked_mul(8)?).ok()?)?;
            let ov_idx_i32 = i32::try_from(ov_idx).ok()?;

            self.a.mov_rm32(Reg::R11, Reg::Rdx, ARENA_HDR_STORAGE);
            self.a.test_rr32(Reg::R11, Reg::R11);
            miss.push(self.a.jcc_rel32(Cond::E));

            self.a.mov_rm(Reg::R9, CTX, OFF_ARENA_BASE);
            self.a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
            self.a.and_rr32(Reg::R10, Reg::R11);
            self.a.shl_ri8(Reg::R10, 3);
            self.a.add_rr(Reg::R9, Reg::R10);

            self.a.mov_rm32(Reg::R10, Reg::R9, 16);
            self.a.cmp_ri32(Reg::R10, ov_idx_i32);
            miss.push(self.a.jcc_rel32(Cond::Be));
            Some(ov_off)
        }

        fn emit_get_private(
            &mut self,
            proto: &FunctionProto,
            pc: u32,
            dst: u16,
            obj: u16,
            ic_idx: u16,
        ) {
            #[cfg(feature = "ic-check")]
            {
                let _ = (proto, dst, obj, ic_idx);
                self.emit_single_op(pc);
            }
            #[cfg(not(feature = "ic-check"))]
            {
                let entries = Self::collect_private_entries(proto, ic_idx);
                if entries.is_empty() {
                    self.emit_single_op(pc);
                    return;
                }

                let mut done_jumps = Vec::new();
                let mut miss = Vec::new();

                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                self.a.and_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                let last = entries.len() - 1;
                for (idx, &(shape, slot)) in entries.iter().enumerate() {
                    self.a.cmp_ri32(Reg::Rcx, shape as i32);
                    let next_entry = if idx < last {
                        Some(self.a.jcc_rel32(Cond::Ne))
                    } else {
                        miss.push(self.a.jcc_rel32(Cond::Ne));
                        None
                    };

                    self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                    self.a.cmp_ri32(Reg::R9, slot as i32);
                    miss.push(self.a.jcc_rel32(Cond::Be));

                    if (slot as usize) < INLINE_PROP_SLOTS {
                        let off = ARENA_OBJ_INLINE_SLOTS + (slot as i32) * 8;
                        self.a.mov_rm(Reg::Rax, Reg::Rdx, off);
                        self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());
                    } else if let Some(ov_off) = self.emit_private_overflow_addr(slot, &mut miss) {
                        self.a.mov_rm(Reg::Rax, Reg::R9, ov_off);
                        self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());
                    } else {
                        miss.push(self.a.jmp_rel32());
                    }

                    if let Some(ne) = next_entry {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(ne, next_pos);
                    }
                }

                let slow_pos = self.a.pos();
                for p in miss {
                    self.a.patch_rel32(p, slow_pos);
                }
                self.emit_single_op(pc);

                let done_pos = self.a.pos();
                for j in done_jumps {
                    self.a.patch_rel32(j, done_pos);
                }
            }
        }

        fn emit_set_private(
            &mut self,
            proto: &FunctionProto,
            pc: u32,
            obj: u16,
            val: u16,
            ic_idx: u16,
        ) {
            #[cfg(feature = "ic-check")]
            {
                let _ = (proto, obj, val, ic_idx);
                self.emit_single_op(pc);
            }
            #[cfg(not(feature = "ic-check"))]
            {
                let entries = Self::collect_private_entries(proto, ic_idx);
                if entries.is_empty() {
                    self.emit_single_op(pc);
                    return;
                }

                let mut done_jumps = Vec::new();
                let mut miss = Vec::new();

                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                self.a.and_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rr(Reg::R8, Reg::Rcx);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                let last = entries.len() - 1;
                for (idx, &(shape, slot)) in entries.iter().enumerate() {
                    self.a.cmp_ri32(Reg::Rcx, shape as i32);
                    let next_entry = if idx < last {
                        Some(self.a.jcc_rel32(Cond::Ne))
                    } else {
                        miss.push(self.a.jcc_rel32(Cond::Ne));
                        None
                    };

                    self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                    self.a.cmp_ri32(Reg::R9, slot as i32);
                    miss.push(self.a.jcc_rel32(Cond::Be));

                    if (slot as usize) < INLINE_PROP_SLOTS {
                        self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
                        let off = ARENA_OBJ_INLINE_SLOTS + (slot as i32) * 8;
                        self.a.mov_mr(Reg::Rdx, off, Reg::Rcx);
                        self.emit_arena_write_barrier(Reg::R8, Reg::Rdx, Reg::Rcx);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());
                    } else if let Some(ov_off) = self.emit_private_overflow_addr(slot, &mut miss) {
                        self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
                        self.a.mov_mr(Reg::R9, ov_off, Reg::Rcx);
                        self.emit_arena_write_barrier(Reg::R11, Reg::R9, Reg::Rcx);
                        emit_inc_ctx_u64(&mut self.a, OFF_IC_HITS);
                        done_jumps.push(self.a.jmp_rel32());
                    } else {
                        miss.push(self.a.jmp_rel32());
                    }

                    if let Some(ne) = next_entry {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(ne, next_pos);
                    }
                }

                let slow_pos = self.a.pos();
                for p in miss {
                    self.a.patch_rel32(p, slow_pos);
                }
                self.emit_single_op(pc);

                let done_pos = self.a.pos();
                for j in done_jumps {
                    self.a.patch_rel32(j, done_pos);
                }
            }
        }

        fn emit_get_index(&mut self, proto: &FunctionProto, pc: u32, dst: u16, obj: u16, key: u16) {
            let fb = proto.index_feedback.get(pc as usize).copied().unwrap_or(0);
            if fb == 0 {
                self.emit_call_get_index_stub(pc, dst, obj, key);
                return;
            }
            let emit_arr = (fb & crate::bytecode::IDX_FB_ARRAY) != 0;
            let emit_f32 = (fb & crate::bytecode::IDX_FB_TA_F32) != 0;
            let emit_i32 = (fb & crate::bytecode::IDX_FB_TA_I32) != 0;
            let emit_f64 = (fb & crate::bytecode::IDX_FB_TA_F64) != 0;
            let emit_u8 = (fb & crate::bytecode::IDX_FB_TA_U8) != 0;
            let emit_u8c = (fb & crate::bytecode::IDX_FB_TA_U8C) != 0;
            let emit_i8 = (fb & crate::bytecode::IDX_FB_TA_I8) != 0;
            let emit_i16 = (fb & crate::bytecode::IDX_FB_TA_I16) != 0;
            let emit_u16 = (fb & crate::bytecode::IDX_FB_TA_U16) != 0;
            let emit_u32 = (fb & crate::bytecode::IDX_FB_TA_U32) != 0;
            let emit_ta = emit_f32
                || emit_i32
                || emit_f64
                || emit_u8
                || emit_u8c
                || emit_i8
                || emit_i16
                || emit_u16
                || emit_u32;
            if !emit_arr && !emit_ta {
                self.emit_call_get_index_stub(pc, dst, obj, key);
                return;
            }

            let mut miss = Vec::new();
            let mut done_jumps = Vec::new();

            if emit_arr {
                let mut not_array = Vec::new();
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(
                    ARRAY_HANDLE_PREFIX,
                    if emit_ta { &mut not_array } else { &mut miss },
                );
                self.emit_arena_hdr(&mut miss);

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.cmp_ri32(Reg::R9, FAST_META_ARRAY as i32);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::R10, u32::MAX as i32);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_rr(Reg::R9, Reg::Rcx);
                self.a.mov_ri32(Reg::R11, u32::MAX);
                self.a.and_rr(Reg::R9, Reg::R11);
                self.a.cmp_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ae));

                self.a.mov_rm(Reg::Rdx, Reg::Rdx, ARENA_HDR_DATA_PTR);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.shl_ri8(Reg::R9, 3);
                self.a.add_rr(Reg::Rdx, Reg::R9);
                self.a.mov_rm(Reg::Rax, Reg::Rdx, 0);
                self.a.mov_ri64(Reg::R10, TAG_EMPTY);
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                done_jumps.push(self.a.jmp_rel32());

                if emit_ta {
                    let next_pos = self.a.pos();
                    for p in not_array {
                        self.a.patch_rel32(p, next_pos);
                    }
                }
            }

            if emit_ta {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(TYPED_ARRAY_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                // Shared bounds check and `data_ptr` load before shape dispatch.
                self.a.mov_rr(Reg::R9, Reg::Rcx);
                self.a.mov_ri32(Reg::R10, u32::MAX);
                self.a.and_rr(Reg::R9, Reg::R10);
                self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ae));

                self.a.mov_rm32(Reg::R11, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.mov_rm(Reg::Rdx, Reg::Rdx, ARENA_HDR_DATA_PTR);
                self.a.test_rr(Reg::Rdx, Reg::Rdx);
                miss.push(self.a.jcc_rel32(Cond::E));

                let mut kinds: Vec<(u32, u8, u8)> = Vec::with_capacity(9);
                // kind code: 0=f32, 1=i32, 2=f64, 3=u8/u8c, 4=i8, 5=u16, 6=i16, 7=u32
                if emit_f32 {
                    kinds.push((FAST_META_TA_F32, 2, 0));
                }
                if emit_i32 {
                    kinds.push((FAST_META_TA_I32, 2, 1));
                }
                if emit_f64 {
                    kinds.push((FAST_META_TA_F64, 3, 2));
                }
                if emit_u8 {
                    kinds.push((FAST_META_TA_U8, 0, 3));
                }
                if emit_u8c {
                    kinds.push((FAST_META_TA_U8C, 0, 3));
                }
                if emit_i8 {
                    kinds.push((FAST_META_TA_I8, 0, 4));
                }
                if emit_u16 {
                    kinds.push((FAST_META_TA_U16, 1, 5));
                }
                if emit_i16 {
                    kinds.push((FAST_META_TA_I16, 1, 6));
                }
                if emit_u32 {
                    kinds.push((FAST_META_TA_U32, 2, 7));
                }

                for (idx, (shape, shift, kind)) in kinds.iter().copied().enumerate() {
                    let is_last = idx + 1 == kinds.len();
                    self.a.cmp_ri32(Reg::R11, shape as i32);
                    let j_next = self.a.jcc_rel32(Cond::Ne);
                    if is_last {
                        miss.push(j_next);
                    }

                    if shift != 0 {
                        self.a.shl_ri8(Reg::R9, shift);
                    }
                    self.a.add_rr(Reg::Rdx, Reg::R9);
                    match kind {
                        0 => {
                            self.a.movss_xm(Xmm::Xmm0, Reg::Rdx, 0);
                            self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                            self.emit_store_xmm_f64(dst, Xmm::Xmm0);
                        }
                        1 => {
                            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
                            self.emit_store_smi_rax(dst);
                        }
                        2 => {
                            emit_movsd_xm(&mut self.a, Xmm::Xmm0, Reg::Rdx, 0);
                            self.emit_store_xmm_f64(dst, Xmm::Xmm0);
                        }
                        3 => {
                            self.a.movzx_rm8(Reg::Rax, Reg::Rdx, 0);
                            self.emit_store_smi_rax(dst);
                        }
                        4 => {
                            emit_movsx_rm8(&mut self.a, Reg::Rax, Reg::Rdx, 0);
                            self.emit_store_smi_rax(dst);
                        }
                        5 => {
                            emit_movzx_rm16(&mut self.a, Reg::Rax, Reg::Rdx, 0);
                            self.emit_store_smi_rax(dst);
                        }
                        6 => {
                            emit_movsx_rm16(&mut self.a, Reg::Rax, Reg::Rdx, 0);
                            self.emit_store_smi_rax(dst);
                        }
                        7 => {
                            self.a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
                            self.a.test_rr32(Reg::Rax, Reg::Rax);
                            let j_u32_f64 = self.a.jcc_rel32(Cond::S);
                            self.emit_store_smi_rax(dst);
                            done_jumps.push(self.a.jmp_rel32());
                            let f64_pos = self.a.pos();
                            self.a.patch_rel32(j_u32_f64, f64_pos);
                            self.a.cvtsi2sd_xr64(Xmm::Xmm0, Reg::Rax);
                            self.emit_store_xmm_f64(dst, Xmm::Xmm0);
                        }
                        _ => {}
                    }
                    done_jumps.push(self.a.jmp_rel32());

                    if !is_last {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(j_next, next_pos);
                    }
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_call_get_index_stub(pc, dst, obj, key);

            let done_pos = self.a.pos();
            for j in done_jumps {
                self.a.patch_rel32(j, done_pos);
            }
        }

        fn emit_set_index(&mut self, proto: &FunctionProto, pc: u32, obj: u16, key: u16, val: u16) {
            let fb = proto.index_feedback.get(pc as usize).copied().unwrap_or(0);
            if fb == 0 {
                self.emit_call_set_index_stub(pc, obj, key, val);
                return;
            }
            let emit_arr = (fb & crate::bytecode::IDX_FB_ARRAY) != 0;
            let emit_f32 = (fb & crate::bytecode::IDX_FB_TA_F32) != 0;
            let emit_i32 = (fb & crate::bytecode::IDX_FB_TA_I32) != 0;
            let emit_u32 = (fb & crate::bytecode::IDX_FB_TA_U32) != 0;
            let emit_ta = emit_f32 || emit_i32 || emit_u32;
            if !emit_arr && !emit_ta {
                self.emit_call_set_index_stub(pc, obj, key, val);
                return;
            }

            let mut miss = Vec::new();
            let mut done_jumps = Vec::new();

            if emit_arr {
                let mut not_array = Vec::new();
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(
                    ARRAY_HANDLE_PREFIX,
                    if emit_ta { &mut not_array } else { &mut miss },
                );
                self.emit_arena_hdr(&mut miss);
                // Preserve cell_off across key/val loads for the arena write barrier.
                self.a.mov_rr(Reg::R8, Reg::Rcx);

                self.a.mov_rm(Reg::R9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
                self.a.mov_rm(Reg::R9, Reg::R9, 0);
                self.a.test_rr(Reg::R9, Reg::R9);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::R9, CTX, OFF_OBJECT_PROTO_CLEAN);
                self.a.test_rr32(Reg::R9, Reg::R9);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.cmp_ri32(Reg::R9, FAST_META_ARRAY as i32);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                self.a.cmp_ri32(Reg::R10, u32::MAX as i32);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_rr(Reg::R9, Reg::Rcx);
                self.a.mov_ri32(Reg::R11, u32::MAX);
                self.a.and_rr(Reg::R9, Reg::R11);
                self.a.cmp_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ae));

                self.a.mov_rm(Reg::R11, Reg::Rdx, ARENA_HDR_DATA_PTR);
                self.a.test_rr(Reg::R11, Reg::R11);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
                self.a.mov_ri64(Reg::R10, TAG_EMPTY);
                self.a.cmp_rr(Reg::Rcx, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.shl_ri8(Reg::R9, 3);
                self.a.add_rr(Reg::R11, Reg::R9);
                self.a.mov_mr(Reg::R11, 0, Reg::Rcx);
                self.emit_arena_write_barrier(Reg::R8, Reg::Rdx, Reg::Rcx);
                done_jumps.push(self.a.jmp_rel32());

                if emit_ta {
                    let ta_pos = self.a.pos();
                    for p in not_array {
                        self.a.patch_rel32(p, ta_pos);
                    }
                }
            }

            if emit_ta {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(TYPED_ARRAY_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                // TypedArray writable flag (TA_FLAG_WRITABLE in header flags byte).
                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a
                    .mov_ri32(Reg::R11, u32::from(crate::heap::TA_FLAG_WRITABLE.bits()));
                self.a.test_rr32(Reg::R9, Reg::R11);
                miss.push(self.a.jcc_rel32(Cond::E));

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_SHAPE);

                if emit_f32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_F32 as i32);
                    let j_not_f32 = self.a.jcc_rel32(Cond::Ne);
                    if !emit_i32 && !emit_u32 {
                        miss.push(j_not_f32);
                    }

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.mov_ri32(Reg::R10, u32::MAX);
                    self.a.and_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ae));

                    // Keep element address in R11 (preserved across emit_load_number_xmm).
                    self.a.mov_rm(Reg::R11, Reg::Rdx, ARENA_HDR_DATA_PTR);
                    self.a.test_rr(Reg::R11, Reg::R11);
                    miss.push(self.a.jcc_rel32(Cond::E));
                    self.a.shl_ri8(Reg::R9, 2);
                    self.a.add_rr(Reg::R11, Reg::R9);

                    self.emit_load_number_xmm(val, Xmm::Xmm0, &mut miss);
                    self.a.cvtsd2ss(Xmm::Xmm0, Xmm::Xmm0);
                    self.a.movss_mx(Reg::R11, 0, Xmm::Xmm0);
                    done_jumps.push(self.a.jmp_rel32());

                    if emit_i32 || emit_u32 {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(j_not_f32, next_pos);
                    }
                }

                if emit_i32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_I32 as i32);
                    let j_not_i32 = self.a.jcc_rel32(Cond::Ne);
                    if !emit_u32 {
                        miss.push(j_not_i32);
                    }

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.mov_ri32(Reg::R10, u32::MAX);
                    self.a.and_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ae));

                    self.a.mov_rm(Reg::R11, Reg::Rdx, ARENA_HDR_DATA_PTR);
                    self.a.test_rr(Reg::R11, Reg::R11);
                    miss.push(self.a.jcc_rel32(Cond::E));
                    self.a.shl_ri8(Reg::R9, 2);
                    self.a.add_rr(Reg::R11, Reg::R9);

                    self.a.mov_rm(Reg::Rax, REGS, reg_off(val));
                    miss.push(self.emit_guard_smi(Reg::Rax, Reg::Rcx, Reg::R9));
                    self.a.mov_mr32(Reg::R11, 0, Reg::Rax);
                    done_jumps.push(self.a.jmp_rel32());

                    if emit_u32 {
                        let u32_pos = self.a.pos();
                        self.a.patch_rel32(j_not_i32, u32_pos);
                    }
                }

                if emit_u32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_U32 as i32);
                    miss.push(self.a.jcc_rel32(Cond::Ne));

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.mov_ri32(Reg::R10, u32::MAX);
                    self.a.and_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ae));

                    self.a.mov_rm(Reg::R11, Reg::Rdx, ARENA_HDR_DATA_PTR);
                    self.a.test_rr(Reg::R11, Reg::R11);
                    miss.push(self.a.jcc_rel32(Cond::E));
                    self.a.shl_ri8(Reg::R9, 2);
                    self.a.add_rr(Reg::R11, Reg::R9);

                    self.a.mov_rm(Reg::Rax, REGS, reg_off(val));
                    miss.push(self.emit_guard_smi(Reg::Rax, Reg::Rcx, Reg::R9));
                    self.a.mov_mr32(Reg::R11, 0, Reg::Rax);
                    done_jumps.push(self.a.jmp_rel32());
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_call_set_index_stub(pc, obj, key, val);

            let done_pos = self.a.pos();
            for j in done_jumps {
                self.a.patch_rel32(j, done_pos);
            }
        }

        fn emit_define_own_index(&mut self, pc: u32, obj: u16, key: u16, val: u16) {
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(key));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_DEFINE_OWN_INDEX);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);
        }

        #[allow(clippy::too_many_arguments)]
        fn emit_call_op(
            &mut self,
            proto: &FunctionProto,
            pc: u32,
            dst: u16,
            this_reg: Option<u16>,
            callee: u16,
            base: u16,
            argc: u16,
            call_ic_idx: u16,
        ) {
            if argc > 8 {
                self.emit_single_op(pc);
                return;
            }
            for i in 0..argc {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(base + i));
                self.a.mov_mr(Reg::Rsp, i32::from(i) * 8, Reg::Rax);
            }

            let mut j_after_host = None;
            let mut j_after_fast_host = None;
            let mut miss = Vec::new();
            let call_target = proto
                .call_ics
                .get(usize::from(call_ic_idx))
                .map(|ic| ic.target);
            if let Some(CallTarget::NativeBuiltin { id }) = call_target
                && argc == 1
                && matches!(
                    id,
                    BuiltinId::MathSqrt
                        | BuiltinId::MathAbs
                        | BuiltinId::MathFloor
                        | BuiltinId::MathSin
                        | BuiltinId::MathCos
                )
            {
                let b_off = (offset_of!(JitContext, builtin_fn_bits) + id.index() * 8) as i32;
                self.a.mov_rm(Reg::Rcx, CTX, b_off);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::E));
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.emit_load_number_xmm(base, Xmm::Xmm0, &mut miss);
                match id {
                    BuiltinId::MathSqrt => {
                        self.a.sqrtsd(Xmm::Xmm0, Xmm::Xmm0);
                    }
                    BuiltinId::MathAbs => {
                        self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                        self.a.mov_ri64(Reg::R10, 0x7fff_ffff_ffff_ffff);
                        self.a.and_rr(Reg::Rax, Reg::R10);
                        self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
                    }
                    BuiltinId::MathFloor => {
                        self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                        self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_MATH_FLOOR);
                        self.a.call_r(Reg::Rax);
                    }
                    BuiltinId::MathSin => {
                        self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                        self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_MATH_SIN);
                        self.a.call_r(Reg::Rax);
                    }
                    BuiltinId::MathCos => {
                        self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                        self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_MATH_COS);
                        self.a.call_r(Reg::Rax);
                    }
                    _ => {}
                }
                self.emit_store_xmm_f64(dst, Xmm::Xmm0);
                j_after_fast_host = Some(self.a.jmp_rel32());
            } else if let Some(CallTarget::NativeBuiltin { id }) = call_target
                && argc == 2
                && matches!(id, BuiltinId::MathMin | BuiltinId::MathMax)
            {
                let b_off = (offset_of!(JitContext, builtin_fn_bits) + id.index() * 8) as i32;
                self.a.mov_rm(Reg::Rcx, CTX, b_off);
                self.a.test_rr(Reg::Rcx, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::E));
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.emit_load_number_xmm(base, Xmm::Xmm0, &mut miss);
                self.emit_load_number_xmm(base + 1, Xmm::Xmm1, &mut miss);
                self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
                let j_nan = self.a.jcc_rel32(Cond::P);
                let j_eq = self.a.jcc_rel32(Cond::E);

                let pick_rhs_cond = match id {
                    BuiltinId::MathMin => Cond::A,
                    BuiltinId::MathMax => Cond::B,
                    _ => Cond::A,
                };
                let j_pick_rhs = self.a.jcc_rel32(pick_rhs_cond);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                let j_store = self.a.jmp_rel32();

                let eq_pos = self.a.pos();
                self.a.patch_rel32(j_eq, eq_pos);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
                self.a.movq_rx(Reg::Rcx, Xmm::Xmm1);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                let j_store_eq = self.a.jmp_rel32();

                let rhs_pos = self.a.pos();
                self.a.patch_rel32(j_pick_rhs, rhs_pos);
                self.a.movq_rx(Reg::Rax, Xmm::Xmm1);
                let j_store2 = self.a.jmp_rel32();

                let nan_pos = self.a.pos();
                self.a.patch_rel32(j_nan, nan_pos);
                self.a.mov_ri64(Reg::Rax, CANONICAL_NAN);

                let store_pos = self.a.pos();
                self.a.patch_rel32(j_store, store_pos);
                self.a.patch_rel32(j_store_eq, store_pos);
                self.a.patch_rel32(j_store2, store_pos);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                j_after_fast_host = Some(self.a.jmp_rel32());
            } else if let Some(CallTarget::FastHost {
                fast_id,
                callee_bits,
            }) = call_target
            {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.a.mov_ri64(Reg::Rcx, callee_bits);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                if let Some(tr) = this_reg {
                    self.a.mov_rm(Reg::Rdx, REGS, reg_off(tr));
                } else {
                    self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
                }
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_ri32(Reg::Rsi, fast_id);
                self.a.lea_rm(Reg::Rcx, Reg::Rsp, 0);
                self.a.mov_ri32(Reg::R8, u32::from(argc));
                self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_CALL_FAST_HOST);
                self.a.call_r(Reg::Rax);

                self.a.mov_rm32(Reg::Rcx, CTX, OFF_FAST_STATUS);
                self.a.test_rr32(Reg::Rcx, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                j_after_fast_host = Some(self.a.jmp_rel32());
            } else if let Some(CallTarget::HostMethod {
                native_id,
                callee_bits,
            }) = call_target
            {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.a.mov_ri64(Reg::Rcx, callee_bits);
                self.a.cmp_rr(Reg::Rax, Reg::Rcx);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                // Update caller's `Frame::ip = pc + 1` so native calls (e.g. `Error.captureStackTrace`)
                // observe the exact call-site PC.
                self.a.mov_rm(Reg::R11, CTX, OFF_FRAME_STACK);
                self.a.mov_rm(Reg::Rax, Reg::R11, OFF_FS_LEN);
                self.a.test_rr(Reg::Rax, Reg::Rax);
                let j_no_frame = self.a.jcc_rel32(Cond::E);
                self.a.sub_ri64(Reg::Rax, 1);
                self.a.mov_ri32(Reg::R10, SIZE_JIT_FRAME);
                emit_imul_rr64(&mut self.a, Reg::Rax, Reg::R10);
                self.a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR);
                self.a.add_rr(Reg::R11, Reg::Rax);
                self.a.mov_ri32(Reg::Rax, pc.saturating_add(1));
                self.a.mov_mr(Reg::R11, OFF_JF_IP, Reg::Rax);
                let has_frame_pos = self.a.pos();
                self.a.patch_rel32(j_no_frame, has_frame_pos);
                self.a.mov_mr(CTX, OFF_FUEL, FUEL);
                if let Some(tr) = this_reg {
                    self.a.mov_rm(Reg::Rdx, REGS, reg_off(tr));
                } else {
                    self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
                }
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_ri32(Reg::Rsi, native_id);
                self.a.lea_rm(Reg::Rcx, Reg::Rsp, 0);
                self.a.mov_ri32(Reg::R8, u32::from(argc));
                self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_CALL_HOST_METHOD);
                self.a.call_r(Reg::Rax);
                j_after_host = Some(self.a.jmp_rel32());
            }

            let generic_pos = self.a.pos();
            for jm in miss {
                self.a.patch_rel32(jm, generic_pos);
            }
            if let Some(tr) = this_reg {
                self.a.mov_rm(Reg::Rdx, REGS, reg_off(tr));
            } else {
                self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            }
            self.a.lea_rm(Reg::Rcx, Reg::Rsp, 0);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(callee));
            self.a.mov_ri32(Reg::R8, u32::from(argc));
            self.a.mov_ri32(Reg::R9, u32::from(call_ic_idx));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            if let Ok(ret_off) = u32::try_from(self.a.pos()) {
                self.a.call_sites.push(crate::jit::CallSiteEntry {
                    start_off: ret_off,
                    end_off: ret_off,
                    pc,
                    inline_chain_id: u32::MAX,
                });
            }
            self.direct_call_patches.push(call_off);
            let j_stub_done = j_after_host.map(|_| self.a.jmp_rel32());

            if let Some(ja) = j_after_host {
                let host_after_pos = self.a.pos();
                self.a.patch_rel32(ja, host_after_pos);
                reload_cached_ptrs(&mut self.a);
                self.emit_check_has_error(pc);
            }
            let store_pos = self.a.pos();
            if let Some(js) = j_stub_done {
                self.a.patch_rel32(js, store_pos);
            }
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_pos = self.a.pos();
            if let Some(jaf) = j_after_fast_host {
                self.a.patch_rel32(jaf, done_pos);
            }
        }

        fn emit_load_bits(&mut self, dst: u16, bits: u64) {
            self.a.mov_ri64(Reg::Rax, bits);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        /// Checks `(val >> 48) == 0xfff9` (`TAG_INT`); jumps to returned patch offset if not.
        fn emit_guard_smi(&mut self, val: Reg, scratch: Reg, _mask_reg: Reg) -> usize {
            self.a.mov_rr(scratch, val);
            self.a.shr_ri8(scratch, 48);
            self.a.cmp_ri32(scratch, (TAG_INT >> 48) as i32);
            self.a.jcc_rel32(Cond::Ne)
        }

        /// Unboxes a JS number (`f64` or `i32` Smi) already in `val_reg` into `dst`.
        /// Clobbers `Rdx`, `R9`, `R10`; preserves `val_reg` (if not `Rdx`/`R9`/`R10`), `Rcx`, `R8`, `R11`.
        fn emit_unbox_reg_xmm(&mut self, val_reg: Reg, dst: Xmm, miss: &mut Vec<usize>) {
            self.a.mov_ri64(Reg::R9, TAG_BASE_MASK);
            self.a.cmp_rr(val_reg, Reg::R9);
            let is_f64 = self.a.jcc_rel32(Cond::B);

            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rdx, val_reg);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            miss.push(self.a.jcc_rel32(Cond::Ne));
            self.a.cvtsi2sd_xr32(dst, val_reg);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(is_f64, f64_pos);
            self.a.movq_xr(dst, val_reg);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        /// Loads a JS number (`f64` or `i32` Smi) from `reg` into `dst`.
        /// Clobbers `Rax`, `Rdx`, `R9`, `R10`; preserves `Rcx`, `R8`, `R11`.
        fn emit_load_number_xmm(&mut self, reg: u16, dst: Xmm, miss: &mut Vec<usize>) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(reg));
            self.emit_unbox_reg_xmm(Reg::Rax, dst, miss);
        }

        /// Stores `src` (`f64`) to `dst`, canonicalizing NaN to `CANONICAL_NAN`.
        fn emit_store_xmm_f64(&mut self, dst: u16, src: Xmm) {
            self.a.ucomisd(src, src);
            let is_ordered = self.a.jcc_rel32(Cond::Np);
            self.a.mov_ri64(Reg::Rax, CANONICAL_NAN);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_done = self.a.jmp_rel32();

            let ord_pos = self.a.pos();
            self.a.patch_rel32(is_ordered, ord_pos);
            self.a.movq_rx(Reg::Rax, src);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        /// Boxes the 32-bit integer result in `rax` (already zero-extended) as `TAG_INT | eax`.
        fn emit_store_smi_rax(&mut self, dst: u16) {
            self.a.mov_ri64(Reg::Rcx, TAG_INT);
            self.a.or_rr(Reg::Rax, Reg::Rcx);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_store_bool(&mut self, dst: u16, cond_true: Cond) {
            let j_true = self.a.jcc_rel32(cond_true);
            self.emit_load_bits(dst, TAG_BOOL);
            let j_end = self.a.jmp_rel32();
            let t_pos = self.a.pos();
            self.a.patch_rel32(j_true, t_pos);
            self.emit_load_bits(dst, TAG_BOOL | 1);
            let end_pos = self.a.pos();
            self.a.patch_rel32(j_end, end_pos);
        }

        #[allow(clippy::too_many_arguments)]
        fn emit_smi_binary_f64(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            use_add_slow: bool,
            emit_smi: impl FnOnce(&mut X64Asm) -> Option<usize>,
            _emit_f64: impl FnOnce(&mut X64Asm),
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            let ovf = emit_smi(&mut self.a);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            if let Some(o) = ovf {
                self.a.patch_rel32(o, slow_pos);
            }
            if use_add_slow {
                self.a.mov_ri32(Reg::Rax, pc);
                self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                self.a.mov_rm(Reg::Rsi, REGS, reg_off(a_reg));
                self.a.mov_rm(Reg::Rdx, REGS, reg_off(b_reg));
                let call_off = self.a.call_rel32();
                self.add_slow_patches.push(call_off);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            } else {
                self.emit_single_op(pc);
            }

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_smi_binary_bit_f64(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            emit_op: impl Fn(&mut X64Asm),
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            emit_op(&mut self.a);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            self.a.patch_rel32(s2, f64_pos);
            let mut f64_miss = Vec::new();
            self.emit_unbox_reg_xmm(Reg::Rax, Xmm::Xmm0, &mut f64_miss);
            self.emit_unbox_reg_xmm(Reg::Rcx, Xmm::Xmm1, &mut f64_miss);
            // 64-bit truncate keeps all finite `i32` and `u32` (`>= 2^31`) values exact.
            self.a.mov_ri64(Reg::R9, i64::MIN as u64);
            self.a.cvttsd2si_r64x(Reg::Rax, Xmm::Xmm0);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let j_ovf_a = self.a.jcc_rel32(Cond::E);
            self.a.cvttsd2si_r64x(Reg::Rcx, Xmm::Xmm1);
            self.a.cmp_rr(Reg::Rcx, Reg::R9);
            let j_ovf_b = self.a.jcc_rel32(Cond::E);
            emit_op(&mut self.a);
            self.emit_store_smi_rax(dst);
            let j_f64_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in f64_miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.patch_rel32(j_ovf_a, slow_pos);
            self.a.patch_rel32(j_ovf_b, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
        }

        fn emit_ushr(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            self.a.shr_cl32(Reg::Rax);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_smi_big = self.a.jcc_rel32(Cond::S);
            self.emit_store_smi_rax(dst);
            let j_smi_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            self.a.patch_rel32(s2, f64_pos);
            let mut f64_miss = Vec::new();
            self.emit_unbox_reg_xmm(Reg::Rax, Xmm::Xmm0, &mut f64_miss);
            self.emit_unbox_reg_xmm(Reg::Rcx, Xmm::Xmm1, &mut f64_miss);
            self.a.mov_ri64(Reg::R9, i64::MIN as u64);
            self.a.cvttsd2si_r64x(Reg::Rax, Xmm::Xmm0);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let j_ovf_a = self.a.jcc_rel32(Cond::E);
            self.a.cvttsd2si_r64x(Reg::Rcx, Xmm::Xmm1);
            self.a.cmp_rr(Reg::Rcx, Reg::R9);
            let j_ovf_b = self.a.jcc_rel32(Cond::E);
            self.a.shr_cl32(Reg::Rax);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_f64_big = self.a.jcc_rel32(Cond::S);
            self.emit_store_smi_rax(dst);
            let j_f64_done = self.a.jmp_rel32();

            let big_pos = self.a.pos();
            self.a.patch_rel32(j_smi_big, big_pos);
            self.a.patch_rel32(j_f64_big, big_pos);
            // `rax` is zero-extended u32 in `[2^31, 2^32 - 1]`; exact in f64.
            self.a.cvtsi2sd_xr64(Xmm::Xmm0, Reg::Rax);
            self.a.movq_rx(Reg::Rax, Xmm::Xmm0);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_big_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in f64_miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.patch_rel32(j_ovf_a, slow_pos);
            self.a.patch_rel32(j_ovf_b, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_smi_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
            self.a.patch_rel32(j_big_done, done_pos);
        }

        fn emit_bit_not(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            self.a.not_r32(Reg::Rax);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            let mut f64_miss = Vec::new();
            self.emit_unbox_reg_xmm(Reg::Rax, Xmm::Xmm0, &mut f64_miss);
            self.a.mov_ri64(Reg::R9, i64::MIN as u64);
            self.a.cvttsd2si_r64x(Reg::Rax, Xmm::Xmm0);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let j_ovf = self.a.jcc_rel32(Cond::E);
            self.a.not_r32(Reg::Rax);
            self.emit_store_smi_rax(dst);
            let j_f64_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in f64_miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.patch_rel32(j_ovf, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
        }

        fn emit_mod(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            // `a % 0` produces NaN -> slow path.
            self.a.test_rr32(Reg::Rcx, Reg::Rcx);
            let s_zero = self.a.jcc_rel32(Cond::E);
            // `i32::MIN % -1` traps on `idiv` (and yields `-0.0` in JS) -> slow path.
            self.a.cmp_ri32(Reg::Rax, i32::MIN);
            let not_min = self.a.jcc_rel32(Cond::Ne);
            self.a.cmp_ri32(Reg::Rcx, -1);
            let s_ovf = self.a.jcc_rel32(Cond::E);
            let do_div = self.a.pos();
            self.a.patch_rel32(not_min, do_div);
            // Save dividend in R8 to detect `-0.0` when `a < 0 && a % b == 0`.
            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.cdq();
            self.a.idiv_r32(Reg::Rcx);
            self.a.test_rr32(Reg::Rdx, Reg::Rdx);
            let rem_nonzero = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::R8, Reg::R8);
            let neg_zero = self.a.jcc_rel32(Cond::S);
            let store_pos = self.a.pos();
            self.a.patch_rel32(rem_nonzero, store_pos);
            self.a.mov_rr(Reg::Rax, Reg::Rdx);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(s_zero, slow_pos);
            self.a.patch_rel32(s_ovf, slow_pos);
            self.a.patch_rel32(neg_zero, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_prepare_index_key(&mut self, pc: u32, obj: u16, key: u16) {
            // Reject null/undefined `obj` so the slow path throws TypeError.
            self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let obj_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let obj_undef = self.a.jcc_rel32(Cond::E);

            // `key` needs no coercion when it is not a handle (f64/int/bool/null/undefined)
            // or is already a String, Symbol, or BigInt handle.
            self.a.mov_rm(Reg::Rax, REGS, reg_off(key));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);
            self.a.mov_ri64(Reg::Rdx, TAG_HANDLE);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_handle = self.a.jcc_rel32(Cond::Ne);

            self.a.shr_ri8(Reg::Rax, 32);
            self.a.mov_ri32(Reg::Rdx, STRING_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let is_str = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri32(Reg::Rdx, SYMBOL_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let is_sym = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri32(Reg::Rdx, BIGINT_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let is_bi = self.a.jcc_rel32(Cond::E);

            let slow_pos = self.a.pos();
            self.a.patch_rel32(obj_null, slow_pos);
            self.a.patch_rel32(obj_undef, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(not_handle, done_pos);
            self.a.patch_rel32(is_str, done_pos);
            self.a.patch_rel32(is_sym, done_pos);
            self.a.patch_rel32(is_bi, done_pos);
        }

        fn emit_instanceof(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            ic: Option<&crate::ic::InstanceofIc>,
        ) {
            if let Some(ic) = ic
                && let Some(entry) = ic.entries[0].as_ref()
            {
                let mut miss = Vec::new();

                // Guard receiver prototype and constructor validity cells.
                if let Some(guard) = entry.proto_cell.as_ref() {
                    self.a.mov_ri64(Reg::R9, guard.version_ptr() as u64);
                    self.a.mov_rm32(Reg::R9, Reg::R9, 0);
                    self.a.mov_ri32(Reg::R10, guard.version);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ne));
                    self.validity_cells.push(std::sync::Arc::clone(&guard.cell));
                }
                if let Some(guard) = entry.ctor_cell.as_ref() {
                    self.a.mov_ri64(Reg::R9, guard.version_ptr() as u64);
                    self.a.mov_rm32(Reg::R9, Reg::R9, 0);
                    self.a.mov_ri32(Reg::R10, guard.version);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ne));
                    self.validity_cells.push(std::sync::Arc::clone(&guard.cell));
                }

                // Guard constructor identity.
                self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
                self.a.mov_ri64(Reg::R10, entry.ctor_bits);
                self.a.cmp_rr(Reg::Rcx, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                // Guard receiver is a non-dict HeapKind::Object matching shape and direct proto.
                self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);
                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                self.a.and_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.mov_ri32(Reg::R10, entry.receiver_shape.0);
                self.a.cmp_rr32(Reg::Rcx, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                self.a.mov_ri32(Reg::R10, entry.receiver_proto_idx());
                self.a.cmp_rr32(Reg::Rcx, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                let res_bits = TAG_BOOL | u64::from(entry.result);
                self.a.mov_ri64(Reg::Rax, res_bits);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                let j_done = self.a.jmp_rel32();

                let slow_pos = self.a.pos();
                for p in miss {
                    self.a.patch_rel32(p, slow_pos);
                }
                self.a.mov_mr(CTX, OFF_FUEL, FUEL);
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_rm(Reg::Rsi, REGS, reg_off(a_reg));
                self.a.mov_rm(Reg::Rdx, REGS, reg_off(b_reg));
                self.a.mov_ri32(Reg::Rcx, pc);
                self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_INSTANCEOF);
                self.a.call_r(Reg::Rax);
                reload_cached_ptrs(&mut self.a);
                self.emit_check_has_error(pc);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

                let done_pos = self.a.pos();
                self.a.patch_rel32(j_done, done_pos);
                return;
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(b_reg));
            self.a.mov_ri32(Reg::Rcx, pc);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_INSTANCEOF);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_f64_div(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
            let mut miss = Vec::new();
            self.emit_load_number_xmm(a_reg, Xmm::Xmm0, &mut miss);
            self.emit_load_number_xmm(b_reg, Xmm::Xmm1, &mut miss);
            self.a.divsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_store_xmm_f64(dst, Xmm::Xmm0);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_smi_cmp_f64(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            smi_cond: Cond,
            _f64_cond: Cond,
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            self.a.cmp_rr32(Reg::Rax, Reg::Rcx);
            self.emit_store_bool(dst, smi_cond);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_branch_truthy(
            &mut self,
            cond_reg: u16,
            target: u32,
            jump_if_true: bool,
            is_backedge: bool,
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(cond_reg));
            let call_off = self.a.call_rel32();
            self.is_truthy_patches.push(call_off);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            if is_backedge {
                let skip = self
                    .a
                    .jcc_rel32(if jump_if_true { Cond::E } else { Cond::Ne });
                self.emit_stop_check(target);
                let j = self.a.jmp_rel32();
                self.pc_patches.push((j, target));
                let skip_pos = self.a.pos();
                self.a.patch_rel32(skip, skip_pos);
            } else {
                let j = self
                    .a
                    .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
                self.pc_patches.push((j, target));
            }
        }

        fn emit_branch_nullish(
            &mut self,
            val_reg: u16,
            target: u32,
            include_null: bool,
            is_backedge: bool,
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(val_reg));
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let j_undef = self.a.jcc_rel32(Cond::E);
            if !is_backedge {
                self.pc_patches.push((j_undef, target));
                if include_null {
                    self.a.mov_ri64(Reg::Rdx, TAG_NULL);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    let j_null = self.a.jcc_rel32(Cond::E);
                    self.pc_patches.push((j_null, target));
                    self.a.mov_ri64(Reg::Rdx, TAG_EMPTY);
                    self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                    let j_empty = self.a.jcc_rel32(Cond::E);
                    self.pc_patches.push((j_empty, target));
                }
                return;
            }
            let (j_null, j_empty) = if include_null {
                self.a.mov_ri64(Reg::Rdx, TAG_NULL);
                self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                let j_null = self.a.jcc_rel32(Cond::E);
                self.a.mov_ri64(Reg::Rdx, TAG_EMPTY);
                self.a.cmp_rr(Reg::Rax, Reg::Rdx);
                let j_empty = self.a.jcc_rel32(Cond::E);
                (Some(j_null), Some(j_empty))
            } else {
                (None, None)
            };
            let skip = self.a.jmp_rel32();
            let taken_pos = self.a.pos();
            self.a.patch_rel32(j_undef, taken_pos);
            if let Some(j_null) = j_null {
                self.a.patch_rel32(j_null, taken_pos);
            }
            if let Some(j_empty) = j_empty {
                self.a.patch_rel32(j_empty, taken_pos);
            }
            self.emit_stop_check(target);
            let j_target = self.a.jmp_rel32();
            self.pc_patches.push((j_target, target));
            let skip_pos = self.a.pos();
            self.a.patch_rel32(skip, skip_pos);
        }

        fn emit_loose_eq(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, invert: bool) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));

            // Equal raw bits: non-f64 values are always equal (covers int/bool/null/undef/handle).
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            let not_eq = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_ri64(Reg::R9, TAG_BASE_MASK);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let eq_non_f64 = self.a.jcc_rel32(Cond::Ae);
            let eq_f64_slow = self.a.jmp_rel32();

            // Unequal raw bits (`rax != rcx`).
            let not_eq_pos = self.a.pos();
            self.a.patch_rel32(not_eq, not_eq_pos);

            // `(a == null || a == undefined) && (b == null || b == undefined)` -> true.
            // If only `a` is nullish, fall back for `[[IsHTMLDDA]]`.
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.mov_ri64(Reg::R8, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let a_is_null = self.a.jcc_rel32(Cond::E);
            self.a.cmp_rr(Reg::Rax, Reg::R8);
            let a_not_nullish = self.a.jcc_rel32(Cond::Ne);
            let a_nullish_pos = self.a.pos();
            self.a.patch_rel32(a_is_null, a_nullish_pos);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let b_is_null = self.a.jcc_rel32(Cond::E);
            self.a.cmp_rr(Reg::Rcx, Reg::R8);
            let b_is_undef = self.a.jcc_rel32(Cond::E);
            let nullish_slow = self.a.jmp_rel32();

            // Both `TAG_INT` or both `TAG_BOOL` (already `rax != rcx`) -> false.
            let a_not_nullish_pos = self.a.pos();
            self.a.patch_rel32(a_not_nullish, a_not_nullish_pos);
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.mov_rr(Reg::R8, Reg::Rcx);
            self.a.and_rr(Reg::R8, Reg::R9);
            self.a.cmp_rr(Reg::Rdx, Reg::R8);
            let diff_tag = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let both_int = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::R10, TAG_BOOL);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let not_bool = self.a.jcc_rel32(Cond::Ne);

            let false_pos = self.a.pos();
            self.a.patch_rel32(both_int, false_pos);
            self.emit_load_bits(dst, JsValue::from_bool(invert).to_bits());
            let j_false_done = self.a.jmp_rel32();

            let true_pos = self.a.pos();
            self.a.patch_rel32(eq_non_f64, true_pos);
            self.a.patch_rel32(b_is_null, true_pos);
            self.a.patch_rel32(b_is_undef, true_pos);
            self.emit_load_bits(dst, JsValue::from_bool(!invert).to_bits());
            let j_true_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(eq_f64_slow, slow_pos);
            self.a.patch_rel32(nullish_slow, slow_pos);
            self.a.patch_rel32(diff_tag, slow_pos);
            self.a.patch_rel32(not_bool, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_false_done, done_pos);
            self.a.patch_rel32(j_true_done, done_pos);
        }

        fn emit_strict_eq(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16, invert: bool) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));

            // Equal raw NaN-boxed bits: always equal unless float NaN.
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            let not_eq = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_ri64(Reg::R9, TAG_BASE_MASK);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let eq_non_f64 = self.a.jcc_rel32(Cond::Ae);
            self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            let eq_nan = self.a.jcc_rel32(Cond::P);
            let true_pos = self.a.pos();
            self.a.patch_rel32(eq_non_f64, true_pos);
            self.emit_load_bits(dst, JsValue::from_bool(!invert).to_bits());
            let j_true_done = self.a.jmp_rel32();

            // Unequal raw bits (`rax != rcx`).
            let not_eq_pos = self.a.pos();
            self.a.patch_rel32(not_eq, not_eq_pos);
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.mov_rr(Reg::R8, Reg::Rcx);
            self.a.and_rr(Reg::R8, Reg::R9);
            self.a.mov_ri64(Reg::R10, TAG_HANDLE);

            let mut false_patches = Vec::new();
            let mut slow_patches = Vec::new();

            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let a_not_handle = self.a.jcc_rel32(Cond::Ne);
            // Both operands are handles iff `r8 == TAG_HANDLE`.
            self.a.cmp_rr(Reg::R8, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::Ne));

            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.shr_ri8(Reg::Rdx, 32);
            self.a.mov_rr(Reg::R8, Reg::Rcx);
            self.a.shr_ri8(Reg::R8, 32);

            // Both `String` handles -> `str_eq` helper.
            self.a.mov_ri32(Reg::R10, STRING_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            let not_str_a = self.a.jcc_rel32(Cond::Ne);
            self.a.cmp_rr(Reg::R8, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::Ne));
            // `str_eq` cannot allocate or throw: no fuel flush / pointer reload needed.
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_rr(Reg::Rdx, Reg::Rcx);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_STR_EQ);
            self.a.call_r(Reg::Rax);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            self.emit_store_bool(dst, if invert { Cond::E } else { Cond::Ne });
            let j_str_done = self.a.jmp_rel32();

            // Both `BigInt` handles -> slow path; all other distinct handle pairs are unequal.
            let not_str_pos = self.a.pos();
            self.a.patch_rel32(not_str_a, not_str_pos);
            self.a.mov_ri32(Reg::R10, BIGINT_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::Ne));
            self.a.cmp_rr(Reg::R8, Reg::R10);
            slow_patches.push(self.a.jcc_rel32(Cond::E));
            false_patches.push(self.a.jmp_rel32());

            // At least one operand is not a handle.
            let not_both_handle_pos = self.a.pos();
            self.a.patch_rel32(a_not_handle, not_both_handle_pos);
            // Non-handle vs handle is always unequal.
            self.a.cmp_rr(Reg::R8, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::E));
            // Bool/null/undefined vs any distinct non-handle is always unequal.
            self.a.mov_ri64(Reg::R10, TAG_BOOL);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::Ae));
            self.a.cmp_rr(Reg::R8, Reg::R10);
            false_patches.push(self.a.jcc_rel32(Cond::Ae));
            // Distinct `TAG_INT` pair is always unequal; remaining involves `f64`.
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.cmp_rr(Reg::Rdx, Reg::R10);
            slow_patches.push(self.a.jcc_rel32(Cond::Ne));
            self.a.cmp_rr(Reg::R8, Reg::R10);
            slow_patches.push(self.a.jcc_rel32(Cond::Ne));

            let false_pos = self.a.pos();
            self.a.patch_rel32(eq_nan, false_pos);
            for p in false_patches {
                self.a.patch_rel32(p, false_pos);
            }
            self.emit_load_bits(dst, JsValue::from_bool(invert).to_bits());
            let j_false_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in slow_patches {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_true_done, done_pos);
            self.a.patch_rel32(j_str_done, done_pos);
            self.a.patch_rel32(j_false_done, done_pos);
        }

        fn emit_new_object(&mut self, pc: u32, dst: u16) {
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            self.new_obj_patches.push(call_off);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_new_array(&mut self, pc: u32, dst: u16, start: u16, count: u16) {
            if count > 8 {
                self.emit_single_op(pc);
                return;
            }
            for i in 0..count {
                self.a
                    .mov_rm(Reg::Rax, REGS, reg_off(start.saturating_add(i)));
                self.a.mov_mr(Reg::Rsp, i32::from(i) * 8, Reg::Rax);
            }
            self.a.lea_rm(Reg::Rsi, Reg::Rsp, 0);
            self.a.mov_ri32(Reg::Rdx, u32::from(count));
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let call_off = self.a.call_rel32();
            self.new_arr_patches.push(call_off);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_new(&mut self, pc: u32, dst: u16, callee: u16, base: u16, argc: u16) {
            if argc > 8 {
                self.emit_single_op(pc);
                return;
            }
            for i in 0..argc {
                self.a
                    .mov_rm(Reg::Rax, REGS, reg_off(base.saturating_add(i)));
                self.a.mov_mr(Reg::Rsp, i32::from(i) * 8, Reg::Rax);
            }
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(callee));
            if argc > 0 {
                self.a.mov_rr(Reg::Rdx, Reg::Rsp);
            } else {
                self.a.xor_rr32(Reg::Rdx, Reg::Rdx);
            }
            if argc == 0 {
                self.a.xor_rr32(Reg::Rcx, Reg::Rcx);
            } else {
                self.a.mov_ri32(Reg::Rcx, u32::from(argc));
            }
            self.a.mov_ri32(Reg::Rax, pc);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            self.a.mov_rr(Reg::R8, Reg::Rax);
            let call_off = self.a.call_rel32();
            self.construct_patches.push(call_off);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
        }

        fn emit_typeof(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));

            // 0: "undefined"
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let is_undef = self.a.jcc_rel32(Cond::E);

            // 7: "object" (null)
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rax, Reg::Rdx);
            let is_null = self.a.jcc_rel32(Cond::E);

            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);

            // 1: "boolean"
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_bool = self.a.jcc_rel32(Cond::E);

            // 2: "number" (TAG_INT or f64 with tag < TAG_INT)
            self.a.mov_ri64(Reg::Rdx, TAG_INT);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_num = self.a.jcc_rel32(Cond::Be);

            // 3: "string"
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.shr_ri8(Reg::Rcx, 32);
            self.a.mov_ri32(Reg::R10, STRING_HANDLE_PREFIX as u32);
            self.a.cmp_rr(Reg::Rcx, Reg::R10);
            let is_str = self.a.jcc_rel32(Cond::E);

            // Slow path for objects, functions, symbols, bigints, etc.
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_TYPEOF_VAL);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_slow = self.a.jmp_rel32();

            let undef_pos = self.a.pos();
            self.a.patch_rel32(is_undef, undef_pos);
            self.a.mov_rm(Reg::Rax, CTX, OFF_TYPEOF_BITS);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_undef = self.a.jmp_rel32();

            let null_pos = self.a.pos();
            self.a.patch_rel32(is_null, null_pos);
            self.a.mov_rm(Reg::Rax, CTX, OFF_TYPEOF_BITS + 7 * 8);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_null = self.a.jmp_rel32();

            let bool_pos = self.a.pos();
            self.a.patch_rel32(is_bool, bool_pos);
            self.a.mov_rm(Reg::Rax, CTX, OFF_TYPEOF_BITS + 8);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_bool = self.a.jmp_rel32();

            let num_pos = self.a.pos();
            self.a.patch_rel32(is_num, num_pos);
            self.a.mov_rm(Reg::Rax, CTX, OFF_TYPEOF_BITS + 2 * 8);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_num = self.a.jmp_rel32();

            let str_pos = self.a.pos();
            self.a.patch_rel32(is_str, str_pos);
            self.a.mov_rm(Reg::Rax, CTX, OFF_TYPEOF_BITS + 3 * 8);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            let done_pos = self.a.pos();
            self.a.patch_rel32(done_slow, done_pos);
            self.a.patch_rel32(done_undef, done_pos);
            self.a.patch_rel32(done_null, done_pos);
            self.a.patch_rel32(done_bool, done_pos);
            self.a.patch_rel32(done_num, done_pos);
        }

        fn emit_not(&mut self, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);

            // TAG_BOOL -> flip bit 0.
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_bool = self.a.jcc_rel32(Cond::Ne);
            self.a.mov_ri32(Reg::Rcx, 1);
            self.a.xor_rr32(Reg::Rax, Reg::Rcx);
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.or_rr(Reg::Rax, Reg::Rdx);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let done_bool = self.a.jmp_rel32();

            let pos_not_bool = self.a.pos();
            self.a.patch_rel32(not_bool, pos_not_bool);
            // TAG_INT -> (eax == 0).
            self.a.mov_ri64(Reg::Rdx, TAG_INT);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_int = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            self.emit_store_bool(dst, Cond::E);
            let done_int = self.a.jmp_rel32();

            let pos_not_int = self.a.pos();
            self.a.patch_rel32(not_int, pos_not_int);
            // TAG_NULL / TAG_UNDEFINED -> true.
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_undef = self.a.jcc_rel32(Cond::E);

            let call_off = self.a.call_rel32();
            self.is_truthy_patches.push(call_off);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            self.emit_store_bool(dst, Cond::E);
            let done_slow = self.a.jmp_rel32();

            let nullish_pos = self.a.pos();
            self.a.patch_rel32(is_null, nullish_pos);
            self.a.patch_rel32(is_undef, nullish_pos);
            self.emit_load_bits(dst, TAG_BOOL | 1);

            let done_pos = self.a.pos();
            self.a.patch_rel32(done_bool, done_pos);
            self.a.patch_rel32(done_int, done_pos);
            self.a.patch_rel32(done_slow, done_pos);
        }

        fn emit_pos(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.mov_ri64(Reg::R9, TAG_INT);
            self.a.cmp_rr(Reg::Rdx, Reg::R9);
            let is_int = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::R9, TAG_BASE_MASK);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let is_f64 = self.a.jcc_rel32(Cond::B);
            self.emit_single_op(pc);
            let j_slow_done = self.a.jmp_rel32();

            let fast_pos = self.a.pos();
            self.a.patch_rel32(is_int, fast_pos);
            self.a.patch_rel32(is_f64, fast_pos);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_slow_done, done_pos);
        }

        fn emit_neg(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            let not_int = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            // `-0` must yield `-0.0` (f64) and `-i32::MIN` overflows i32.
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let s_zero = self.a.jcc_rel32(Cond::E);
            self.a.cmp_ri32(Reg::Rax, i32::MIN);
            let s_min = self.a.jcc_rel32(Cond::E);
            self.a.neg_r32(Reg::Rax);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(not_int, f64_pos);
            self.a.mov_ri64(Reg::R9, TAG_BASE_MASK);
            self.a.cmp_rr(Reg::Rax, Reg::R9);
            let not_f64 = self.a.jcc_rel32(Cond::Ae);
            // Canonicalize NaN rather than flipping its sign bit.
            self.a.movq_xr(Xmm::Xmm0, Reg::Rax);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm0);
            let is_nan = self.a.jcc_rel32(Cond::P);
            self.a.mov_ri64(Reg::R9, 1u64 << 63);
            self.a.xor_rr(Reg::Rax, Reg::R9);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_f64_done = self.a.jmp_rel32();

            let nan_pos = self.a.pos();
            self.a.patch_rel32(is_nan, nan_pos);
            self.emit_load_bits(dst, CANONICAL_NAN);
            let j_nan_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s_zero, slow_pos);
            self.a.patch_rel32(s_min, slow_pos);
            self.a.patch_rel32(not_f64, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
            self.a.patch_rel32(j_nan_done, done_pos);
        }

        fn emit_mul(&mut self, pc: u32, dst: u16, a_reg: u16, b_reg: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            // Save combined sign bits so `0 * -k` / `-k * 0` takes the slow path for `-0.0`.
            self.a.mov_rr(Reg::R8, Reg::Rax);
            self.a.or_rr32(Reg::R8, Reg::Rcx);
            self.a.imul_rr32(Reg::Rax, Reg::Rcx);
            let ovf = self.a.jcc_rel32(Cond::O);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let non_zero = self.a.jcc_rel32(Cond::Ne);
            self.a.cmp_ri32(Reg::R8, 0);
            let neg_zero = self.a.jcc_rel32(Cond::L);
            let store_pos = self.a.pos();
            self.a.patch_rel32(non_zero, store_pos);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            self.a.patch_rel32(s2, f64_pos);
            self.a.patch_rel32(ovf, f64_pos);
            self.a.patch_rel32(neg_zero, f64_pos);
            let mut f64_miss = Vec::new();
            self.emit_load_number_xmm(a_reg, Xmm::Xmm0, &mut f64_miss);
            self.emit_load_number_xmm(b_reg, Xmm::Xmm1, &mut f64_miss);
            self.a.mulsd(Xmm::Xmm0, Xmm::Xmm1);
            self.emit_store_xmm_f64(dst, Xmm::Xmm0);
            let j_f64_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in f64_miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
        }

        fn emit_inc_local(&mut self, pc: u32, dst: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(dst));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            self.a.add_ri32(Reg::Rax, 1);
            let ovf = self.a.jcc_rel32(Cond::O);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(ovf, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }
        fn emit_dec_local(&mut self, pc: u32, dst: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(dst));
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            self.a.sub_ri32(Reg::Rax, 1);
            let ovf = self.a.jcc_rel32(Cond::O);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(ovf, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_to_numeric(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rdx, Reg::Rax);
            self.a.and_rr(Reg::Rdx, Reg::R9);
            self.a.mov_ri64(Reg::R9, TAG_INT);
            self.a.cmp_rr(Reg::Rdx, Reg::R9);
            let slow = self.a.jcc_rel32(Cond::A);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(slow, slow_pos);
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
        }

        fn emit_stop_check(&mut self, target: u32) {
            self.a.mov_rm(Reg::Rax, CTX, OFF_STOP_WORD_PTR);
            self.a.mov_rm(Reg::Rax, Reg::Rax, 0);
            self.a.mov_ri32(Reg::Rcx, 1);
            self.a.test_rr32(Reg::Rax, Reg::Rcx);
            let stopped = self.a.jcc_rel32(Cond::Ne);
            let cont = self.a.jmp_rel32();

            let stop_pos = self.a.pos();
            self.a.patch_rel32(stopped, stop_pos);
            self.a.mov_ri32(Reg::Rax, target);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let j_fuel = self.a.jmp_rel32();
            self.exit_fuel_patches.push(j_fuel);

            let cont_pos = self.a.pos();
            self.a.patch_rel32(cont, cont_pos);
        }

        fn emit_loop_back(&mut self, target: u32) {
            self.emit_stop_check(target);
            // Skip decrement when fuel is unlimited (`u64::MAX`).
            self.a.mov_ri64(Reg::Rcx, u64::MAX);
            self.a.cmp_rr(FUEL, Reg::Rcx);
            let skip_dec = self.a.jcc_rel32(Cond::E);

            self.a.test_rr(FUEL, FUEL);
            let exhausted1 = self.a.jcc_rel32(Cond::E);
            self.a.sub_ri64(FUEL, 1);

            let osr_check_pos = self.a.pos();
            self.a.patch_rel32(skip_dec, osr_check_pos);

            // Check synthetic Baseline OSR tier-up budget (`u64::MAX` = unlimited).
            self.a.mov_rm(Reg::Rax, CTX, OFF_OSR_BUDGET);
            self.a.mov_ri64(Reg::Rcx, u64::MAX);
            self.a.cmp_rr(Reg::Rax, Reg::Rcx);
            let skip_osr_dec = self.a.jcc_rel32(Cond::E);

            self.a.test_rr(Reg::Rax, Reg::Rax);
            let exhausted2 = self.a.jcc_rel32(Cond::E);
            self.a.sub_ri64(Reg::Rax, 1);
            self.a.mov_mr(CTX, OFF_OSR_BUDGET, Reg::Rax);

            let do_jmp_pos = self.a.pos();
            self.a.patch_rel32(skip_osr_dec, do_jmp_pos);
            let j_target = self.a.jmp_rel32();
            self.pc_patches.push((j_target, target));

            let ex_pos = self.a.pos();
            self.a.patch_rel32(exhausted1, ex_pos);
            self.a.patch_rel32(exhausted2, ex_pos);
            self.a.mov_ri32(Reg::Rax, target);
            self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
            let j_fuel = self.a.jmp_rel32();
            self.exit_fuel_patches.push(j_fuel);
        }
    }

    /// Returns `true` when an `async` / `async function*` body does enough work
    /// between consecutive `Await`/`Yield` suspensions to amortize baseline JIT
    /// entry/exit overhead on every resume.
    fn async_body_has_enough_work(proto: &FunctionProto) -> bool {
        const MIN_OPS_BETWEEN_SUSPENSIONS: usize = 48;
        let code = &proto.code;
        let has_non_suspending_loop = code.iter().enumerate().any(|(pc, op)| {
            let OpCode::LoopBack { target } = *op else {
                return false;
            };
            let start = target as usize;
            start <= pc
                && !code[start..=pc]
                    .iter()
                    .any(|inner| matches!(inner, OpCode::Yield { .. } | OpCode::Await { .. }))
        });
        if has_non_suspending_loop {
            return true;
        }
        let mut run = 0usize;
        let mut max_run = 0usize;
        for op in code.iter() {
            if matches!(op, OpCode::Yield { .. } | OpCode::Await { .. }) {
                max_run = max_run.max(run);
                run = 0;
            } else {
                run += 1;
            }
        }
        max_run = max_run.max(run);
        max_run >= MIN_OPS_BETWEEN_SUSPENSIONS
    }

    pub(super) fn compile_baseline_x64(
        proto: &FunctionProto,
        proto_id: u32,
        extra_boxed: &[u16],
        arena: Option<&mut CodeArena>,
        osr_entry: Option<usize>,
    ) -> CompileOutcome<CompiledNativeFn> {
        if proto.has_rest
            || proto.arguments_reg.is_some()
            || (proto.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0
            || proto.code.len() < 3
            || proto.reg_count == 0
            || proto.code.len() > MAX_BASELINE_CODE_LEN
        {
            return CompileOutcome::Unsupported;
        }
        if proto.is_async && !async_body_has_enough_work(proto) {
            return CompileOutcome::Unsupported;
        }
        if let Some(epc) = osr_entry
            && epc >= proto.code.len()
        {
            return CompileOutcome::Unsupported;
        }
        if proto
            .code
            .iter()
            .any(|op| matches!(op, OpCode::HasWithProp { .. } | OpCode::Throw { .. }))
        {
            return CompileOutcome::Unsupported;
        }

        let Some(stubs) = SharedBaselineStubs::get() else {
            return CompileOutcome::Unsupported;
        };
        let boxed_regs = collect_boxed_regs(proto, extra_boxed);
        let mut e = BaselineEmitter::new(proto.code.len());
        e.emit_prologue(proto_id, proto.reg_count);
        e.emit_stop_check(osr_entry.unwrap_or(0) as u32);
        if let Some(epc) = osr_entry {
            let j_osr = e.a.jmp_rel32();
            e.pc_patches.push((j_osr, epc as u32));
        } else if proto.is_generator || proto.is_async {
            let resume_pcs: Vec<u32> = proto
                .code
                .iter()
                .enumerate()
                .filter_map(|(pc, op)| {
                    matches!(op, OpCode::Yield { .. } | OpCode::Await { .. })
                        .then_some((pc + 1) as u32)
                })
                .collect();
            if !resume_pcs.is_empty() {
                e.a.mov_rm32(Reg::Rax, CTX, OFF_RESUME_PC);
                e.a.test_rr32(Reg::Rax, Reg::Rax);
                let j_start = e.a.jcc_rel32(Cond::E);
                for rpc in resume_pcs {
                    e.a.cmp_ri32(Reg::Rax, rpc as i32);
                    let j = e.a.jcc_rel32(Cond::E);
                    e.pc_patches.push((j, rpc));
                }
                let j_bail = e.a.jmp_rel32();
                e.exit_bailout_patches.push(j_bail);
                let start_pos = e.a.pos();
                e.a.patch_rel32(j_start, start_pos);
            }
        }

        let mut slow_ops = 0usize;
        let mut pc_offsets = Vec::with_capacity(proto.code.len() + 1);
        for (pc_usize, &op) in proto.code.iter().enumerate() {
            pc_offsets.push(e.a.pos());
            let pc = pc_usize as u32;
            e.a.current_pc = pc;
            if matches!(op, OpCode::Yield { .. } | OpCode::Await { .. }) {
                e.a.mov_ri32(Reg::Rcx, pc);
                e.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rcx);
                let j_bail = e.a.jmp_rel32();
                e.exit_bailout_patches.push(j_bail);
                continue;
            }
            if super::touches_boxed(op, &boxed_regs) {
                slow_ops += 1;
                e.emit_single_op(pc);
                continue;
            }
            match op {
                OpCode::Nop => {}
                OpCode::LoadUndef { dst } => {
                    e.emit_load_bits(dst, JsValue::undefined().to_bits());
                }
                OpCode::LoadNull { dst } => {
                    e.emit_load_bits(dst, JsValue::null().to_bits());
                }
                OpCode::LoadBool { dst, val } => {
                    e.emit_load_bits(dst, JsValue::from_bool(val).to_bits());
                }
                OpCode::LoadSmi { dst, val } => {
                    e.emit_load_bits(dst, JsValue::from_int(val).to_bits());
                }
                OpCode::LoadConst { dst, idx } => match proto.constants.get(usize::from(idx)) {
                    Some(Constant::Number(n)) => {
                        e.emit_load_bits(dst, JsValue::from_f64(*n).to_bits());
                    }
                    Some(Constant::String(_) | Constant::Utf16String(_)) => {
                        if let Some(&bits) = proto
                            .const_str_bits
                            .get(usize::from(idx))
                            .filter(|&&b| b != 0)
                        {
                            e.emit_load_bits(dst, bits);
                        } else {
                            e.emit_load_const_str(pc, dst, idx)
                        }
                    }
                    _ => {
                        slow_ops += 1;
                        e.emit_single_op(pc);
                    }
                },
                OpCode::LoadThis { dst } => {
                    e.a.mov_rm(Reg::Rax, CTX, OFF_THIS_BITS);
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::Move { dst, src } => {
                    e.a.mov_rm(Reg::Rax, REGS, reg_off(src));
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::GetGlobal { dst, name_idx } => e.emit_get_global(proto, pc, dst, name_idx),
                OpCode::SetGlobal { name_idx, src } => e.emit_set_global(pc, name_idx, src),
                OpCode::GetPropIc {
                    dst,
                    obj,
                    name_idx,
                    ic_idx,
                } => e.emit_get_prop_ic(proto, pc, dst, obj, name_idx, ic_idx),
                OpCode::SetPropIc {
                    obj,
                    name_idx,
                    val,
                    ic_idx,
                } => e.emit_set_prop_ic(proto, pc, obj, name_idx, val, ic_idx, false),
                OpCode::DefineOwnPropIc {
                    obj,
                    name_idx,
                    val,
                    ic_idx,
                } => e.emit_set_prop_ic(proto, pc, obj, name_idx, val, ic_idx, true),
                OpCode::GetPrivate {
                    dst, obj, ic_idx, ..
                } => e.emit_get_private(proto, pc, dst, obj, ic_idx),
                OpCode::SetPrivate {
                    obj, val, ic_idx, ..
                } => e.emit_set_private(proto, pc, obj, val, ic_idx),
                OpCode::PrepareIndexKey { obj, key } => e.emit_prepare_index_key(pc, obj, key),
                OpCode::GetIndex { dst, obj, key } => e.emit_get_index(proto, pc, dst, obj, key),
                OpCode::SetIndex { obj, key, val } => e.emit_set_index(proto, pc, obj, key, val),
                OpCode::DefineOwnIndex { obj, key, val } => {
                    e.emit_define_own_index(pc, obj, key, val)
                }
                OpCode::Call {
                    dst,
                    callee,
                    base,
                    argc,
                    call_ic_idx,
                } => e.emit_call_op(proto, pc, dst, None, callee, base, argc, call_ic_idx),
                OpCode::CallMethod {
                    dst,
                    this_reg,
                    callee,
                    base,
                    argc,
                    call_ic_idx,
                } => {
                    e.emit_call_op(
                        proto,
                        pc,
                        dst,
                        Some(this_reg),
                        callee,
                        base,
                        argc,
                        call_ic_idx,
                    );
                }
                OpCode::LoadCtx { dst, depth, slot } => {
                    e.emit_load_ctx(pc, dst, depth, slot, false)
                }
                OpCode::LoadCtxChecked {
                    dst, depth, slot, ..
                } => e.emit_load_ctx(pc, dst, depth, slot, true),
                OpCode::StoreCtx { depth, slot, src } => {
                    e.emit_store_ctx(pc, depth, slot, src, false);
                }
                OpCode::StoreCtxChecked {
                    depth, slot, src, ..
                } => e.emit_store_ctx(pc, depth, slot, src, true),
                OpCode::Jump { target } => {
                    if target <= pc {
                        e.emit_loop_back(target);
                    } else {
                        let j = e.a.jmp_rel32();
                        e.pc_patches.push((j, target));
                    }
                }
                OpCode::JumpIfFalse { cond, target } => {
                    e.emit_branch_truthy(cond, target, false, target <= pc);
                }
                OpCode::JumpIfTrue { cond, target } => {
                    e.emit_branch_truthy(cond, target, true, target <= pc);
                }
                OpCode::JumpIfUndef { val, target } => {
                    e.emit_branch_nullish(val, target, false, target <= pc);
                }
                OpCode::JumpIfNullish { val, target } => {
                    e.emit_branch_nullish(val, target, true, target <= pc);
                }
                OpCode::LoopBack { target } => {
                    e.emit_loop_back(target);
                }
                OpCode::Return { src } => {
                    e.a.mov_rm(Reg::Rax, REGS, reg_off(src));
                    let j = e.a.jmp_rel32();
                    e.exit_ok_patches.push(j);
                }
                OpCode::IncLocal { dst } => e.emit_inc_local(pc, dst),
                OpCode::DecLocal { dst } => e.emit_dec_local(pc, dst),
                OpCode::ToNumeric { dst, src } => e.emit_to_numeric(pc, dst, src),
                OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                    e.emit_smi_binary_f64(
                        pc,
                        dst,
                        a,
                        b,
                        true,
                        |asm| {
                            asm.add_rr32(Reg::Rax, Reg::Rcx);
                            Some(asm.jcc_rel32(Cond::O))
                        },
                        |asm| asm.addsd(Xmm::Xmm0, Xmm::Xmm1),
                    );
                }
                OpCode::Sub { dst, a, b } => {
                    e.emit_smi_binary_f64(
                        pc,
                        dst,
                        a,
                        b,
                        false,
                        |asm| {
                            asm.sub_rr32(Reg::Rax, Reg::Rcx);
                            Some(asm.jcc_rel32(Cond::O))
                        },
                        |asm| asm.subsd(Xmm::Xmm0, Xmm::Xmm1),
                    );
                }
                OpCode::Mul { dst, a, b } => e.emit_mul(pc, dst, a, b),
                OpCode::Div { dst, a, b } => e.emit_f64_div(pc, dst, a, b),
                OpCode::Mod { dst, a, b } => e.emit_mod(pc, dst, a, b),
                OpCode::BitOr { dst, a, b } => {
                    e.emit_smi_binary_bit_f64(pc, dst, a, b, |asm| {
                        asm.or_rr32(Reg::Rax, Reg::Rcx);
                    });
                }
                OpCode::BitAnd { dst, a, b } => {
                    e.emit_smi_binary_bit_f64(pc, dst, a, b, |asm| {
                        asm.and_rr32(Reg::Rax, Reg::Rcx);
                    });
                }
                OpCode::BitXor { dst, a, b } => {
                    e.emit_smi_binary_bit_f64(pc, dst, a, b, |asm| {
                        asm.xor_rr32(Reg::Rax, Reg::Rcx);
                    });
                }
                OpCode::Shl { dst, a, b } => {
                    e.emit_smi_binary_bit_f64(pc, dst, a, b, |asm| {
                        asm.shl_cl32(Reg::Rax);
                    });
                }
                OpCode::Shr { dst, a, b } => {
                    e.emit_smi_binary_bit_f64(pc, dst, a, b, |asm| {
                        asm.sar_cl32(Reg::Rax);
                    });
                }
                OpCode::UShr { dst, a, b } => e.emit_ushr(pc, dst, a, b),
                OpCode::BitNot { dst, src } => e.emit_bit_not(pc, dst, src),
                OpCode::Instanceof { dst, a, b } => {
                    e.emit_instanceof(pc, dst, a, b, proto.instanceof_ic(pc));
                }
                OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                    e.emit_smi_cmp_f64(pc, dst, a, b, Cond::L, Cond::B);
                }
                OpCode::LtEq { dst, a, b } => {
                    e.emit_smi_cmp_f64(pc, dst, a, b, Cond::Le, Cond::Be);
                }
                OpCode::Gt { dst, a, b } => {
                    e.emit_smi_cmp_f64(pc, dst, a, b, Cond::G, Cond::A);
                }
                OpCode::GtEq { dst, a, b } => {
                    e.emit_smi_cmp_f64(pc, dst, a, b, Cond::Ge, Cond::Ae);
                }
                OpCode::EqEq { dst, a, b } => e.emit_loose_eq(pc, dst, a, b, false),
                OpCode::BangEq { dst, a, b } => e.emit_loose_eq(pc, dst, a, b, true),
                OpCode::StrictEq { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, false),
                OpCode::StrictNe { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, true),
                OpCode::Not { dst, src } => e.emit_not(dst, src),
                OpCode::Pos { dst, src } => e.emit_pos(pc, dst, src),
                OpCode::Neg { dst, src } => e.emit_neg(pc, dst, src),
                OpCode::NewObject { dst } => e.emit_new_object(pc, dst),
                OpCode::NewArray { dst, start, count } => e.emit_new_array(pc, dst, start, count),
                OpCode::New {
                    dst,
                    callee,
                    base,
                    argc,
                } => e.emit_new(pc, dst, callee, base, argc),
                OpCode::ObjectSpread { dst, src } => {
                    e.a.mov_ri32(Reg::Rax, pc);
                    e.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                    e.a.mov_ri32(Reg::Rsi, RuntimeOp::ObjectSpread as u32);
                    e.a.xor_rr32(Reg::Rdx, Reg::Rdx);
                    e.a.mov_rm(Reg::Rcx, REGS, reg_off(dst));
                    e.a.mov_rm(Reg::R8, REGS, reg_off(src));
                    e.a.mov_rr(Reg::R9, Reg::Rax);
                    let call_off = e.a.call_rel32();
                    e.runtime_op_patches.push(call_off);
                }
                OpCode::ObjectKeys { dst, obj, snap } => {
                    e.a.mov_ri32(Reg::Rax, pc);
                    e.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                    e.a.mov_ri32(Reg::Rsi, RuntimeOp::ObjectKeys as u32);
                    e.a.mov_ri32(Reg::Rdx, u32::from(snap));
                    e.a.mov_rm(Reg::Rcx, REGS, reg_off(obj));
                    e.a.xor_rr32(Reg::R8, Reg::R8);
                    e.a.mov_rr(Reg::R9, Reg::Rax);
                    let call_off = e.a.call_rel32();
                    e.runtime_op_patches.push(call_off);
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::Typeof { dst, src } => e.emit_typeof(pc, dst, src),
                OpCode::MakeClosure { dst, proto_id } => {
                    e.a.mov_ri32(Reg::Rax, pc);
                    e.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                    e.a.mov_ri32(Reg::Rsi, proto_id);
                    let call_off = e.a.call_rel32();
                    e.make_closure_patches.push(call_off);
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::PushContext { slots } => {
                    e.a.mov_ri32(Reg::Rax, pc);
                    e.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                    e.a.mov_ri32(Reg::Rsi, CONTEXT_OP_PUSH);
                    e.a.mov_ri32(Reg::Rdx, u32::from(slots));
                    let call_off = e.a.call_rel32();
                    e.push_context_patches.push(call_off);
                }
                OpCode::PopContext => {
                    e.a.mov_ri32(Reg::Rsi, CONTEXT_OP_POP);
                    e.a.xor_rr32(Reg::Rdx, Reg::Rdx);
                    let call_off = e.a.call_rel32();
                    e.pop_context_patches.push(call_off);
                }
                OpCode::ForInHasKey { dst, obj, key, .. } => {
                    e.a.mov_ri32(Reg::Rsi, RuntimeOp::ForInHasKey as u32);
                    e.a.xor_rr32(Reg::Rdx, Reg::Rdx);
                    e.a.mov_rm(Reg::Rcx, REGS, reg_off(obj));
                    e.a.mov_rm(Reg::R8, REGS, reg_off(key));
                    e.a.xor_rr32(Reg::R9, Reg::R9);
                    let call_off = e.a.call_rel32();
                    e.for_in_has_key_patches.push(call_off);
                    e.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                }
                OpCode::PushTry {
                    catch_target,
                    catch_reg,
                    finally_target,
                } => {
                    e.a.mov_ri32(Reg::Rsi, catch_target);
                    e.a.mov_ri32(Reg::Rdx, u32::from(catch_reg));
                    e.a.mov_ri32(Reg::Rcx, finally_target);
                    let call_off = e.a.call_rel32();
                    e.push_try_patches.push(call_off);
                }
                OpCode::PopTry => {
                    let call_off = e.a.call_rel32();
                    e.pop_try_patches.push(call_off);
                }
                _ => {
                    slow_ops += 1;
                    e.emit_single_op(pc);
                }
            }
        }
        e.a.current_pc = u32::MAX;
        // Reject functions dominated by `slow_single_op` fallbacks where the
        // C-ABI trampoline per opcode is slower than the bytecode interpreter.
        if slow_ops.saturating_mul(2) > proto.code.len() {
            return CompileOutcome::Unsupported;
        }
        // Implicit fallthrough return `undefined`.
        pc_offsets.push(e.a.pos());
        e.a.mov_ri64(Reg::Rax, JsValue::undefined().to_bits());
        let j_fall = e.a.jmp_rel32();
        e.exit_ok_patches.push(j_fall);

        // Resolve all bytecode PC jump targets in O(jumps).
        let Some(&end_fallback) = pc_offsets.get(proto.code.len()) else {
            return CompileOutcome::Unsupported;
        };
        for (patch_off, target_pc) in e.pc_patches.drain(..) {
            let target_off = pc_offsets
                .get(target_pc as usize)
                .copied()
                .unwrap_or(end_fallback);
            e.a.patch_rel32(patch_off, target_off);
        }

        e.emit_exit_stubs(stubs);
        CompiledNativeFn::from_bytes_checked(
            &e.a.code,
            usize::from(proto.param_count),
            boxed_regs,
            arena,
        )
        .map(|f| {
            f.with_proto_id(proto_id)
                .with_call_sites(e.a.call_sites, Vec::new())
                .with_embedded_proto_ids(e.embedded_proto_ids)
                .with_validity_cells(e.validity_cells)
        })
    }
}
