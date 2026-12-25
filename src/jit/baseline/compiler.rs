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

/// Compiles `proto` with the baseline emitter, recording `proto_id` in its prologue
/// so direct calls can rely on the callee to populate `ctx.proto_id`.
pub fn compile_baseline_for_proto_checked(
    proto: &FunctionProto,
    proto_id: u32,
    extra_boxed: &[u16],
    arena: Option<&mut CodeArena>,
) -> CompileOutcome<CompiledNativeFn> {
    #[cfg(target_arch = "x86_64")]
    {
        x86_64_impl::compile_baseline_x64(proto, proto_id, extra_boxed, arena, None)
    }
    #[cfg(target_arch = "aarch64")]
    {
        let Some(bytes) = super::arm64::compile_baseline_arm64_bytes(proto, proto_id, extra_boxed)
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
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (proto, proto_id, extra_boxed, arena);
        CompileOutcome::Unsupported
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
    #[cfg(target_arch = "x86_64")]
    {
        x86_64_impl::compile_baseline_x64(proto, u32::MAX, extra_boxed, arena, Some(entry_pc))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (proto, entry_pc, extra_boxed, arena);
        CompileOutcome::Unsupported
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
        | OpCode::JumpIfTrue { cond: dst, .. } => has(dst),
        OpCode::Move { dst, src }
        | OpCode::ToNumeric { dst, src }
        | OpCode::Not { dst, src }
        | OpCode::Neg { dst, src }
        | OpCode::Typeof { dst, src }
        | OpCode::GetPropIc { dst, obj: src, .. }
        | OpCode::GetSuperBase { dst, home: src }
        | OpCode::SetPropIc {
            obj: dst, val: src, ..
        }
        | OpCode::DefineOwnPropIc {
            obj: dst, val: src, ..
        } => has(dst) || has(src),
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

    use crate::bytecode::{Constant, FunctionProto, OpCode};
    use crate::heap::{
        FAST_META_ARRAY, FAST_META_NO_PROTO, FAST_META_TA_F32, FAST_META_TA_I32,
        FN_BOUND_NEW_TARGET_OFFSET, FN_BOUND_THIS_OFFSET, FN_FLAG_DIRECT, FN_STATE_ARROW_MASK,
        FN_STATE_BOUND_THIS, FN_STATE_OFFSET, FN_STATE_REALM_SHIFT, INLINE_PROP_SLOTS,
    };
    use crate::ic::GlobalIcSlot;
    use crate::ic::{BuiltinId, CallTarget, IcState, LiveProtoIc};
    use crate::jit::CodeArena;
    use crate::jit::baseline::x64::{Cond, Reg, X64Asm, Xmm};
    use crate::jit::cranelift::{
        CompileOutcome, CompiledNativeFn, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR,
        JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT, JIT_STATUS_OK_UNDEF, collect_boxed_regs,
    };
    use crate::jit::runtime::{
        DirectCallTarget, JitContext, JitFrame, JitHelpers, SINGLE_OP_BAILOUT, SINGLE_OP_OK,
        SINGLE_OP_RETURN,
    };
    use crate::value::{Handle, HeapKind, JsValue};
    use crate::vm::GlobalIcEntry;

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
    const REGEXP_HANDLE_PREFIX: u64 = 0xfffd_000b;
    const BIGINT_HANDLE_PREFIX: u64 = 0xfffd_0012;

    // Fixed callee-saved register assignments matching the System V ABI contract.
    const CTX: Reg = Reg::Rbx;
    const REGS: Reg = Reg::R12;
    const FAST_META: Reg = Reg::R13;
    const INLINE_SLOTS: Reg = Reg::R14;
    const FUEL: Reg = Reg::R15;

    const OFF_FRAME_IDX: i32 = offset_of!(JitContext, frame_idx) as i32;
    const OFF_HAS_ERROR: i32 = offset_of!(JitContext, has_error) as i32;
    const OFF_REGS_PTR: i32 = offset_of!(JitContext, regs_ptr) as i32;
    const OFF_FAST_META_PTR: i32 = offset_of!(JitContext, fast_meta_ptr) as i32;
    const OFF_INLINE_SLOTS_PTR: i32 = offset_of!(JitContext, inline_slots_ptr) as i32;
    const OFF_GLOBAL_EPOCH_PTR: i32 = offset_of!(JitContext, global_epoch_ptr) as i32;
    const OFF_ARRAY_PROPS_LEN_PTR: i32 = offset_of!(JitContext, array_props_len_ptr) as i32;
    const OFF_STRING_PROTO_IDX: i32 = offset_of!(JitContext, string_proto_idx) as i32;
    const OFF_TYPEOF_BITS: i32 = offset_of!(JitContext, typeof_bits) as i32;
    const OFF_GLOBAL_ICS_PTR: i32 = offset_of!(JitContext, global_ics_ptr) as i32;
    const OFF_GLOBAL_ICS_LEN: i32 = offset_of!(JitContext, global_ics_len) as i32;
    const OFF_THIS_BITS: i32 = offset_of!(JitContext, this_bits) as i32;
    const OFF_FUEL: i32 = offset_of!(JitContext, fuel) as i32;
    const OFF_STOP_WORD_PTR: i32 = offset_of!(JitContext, stop_word_ptr) as i32;
    const OFF_OSR_BUDGET: i32 = offset_of!(JitContext, baseline_osr_budget) as i32;
    const OFF_IC_HITS: i32 = offset_of!(JitContext, ic_hits) as i32;
    const OFF_OUT_BITS: i32 = offset_of!(JitContext, out_bits) as i32;
    const OFF_RESUME_PC: i32 = offset_of!(JitContext, resume_pc) as i32;
    const OFF_HELPERS: i32 = offset_of!(JitContext, helpers) as i32;
    const OFF_FAST_STATUS: i32 = offset_of!(JitContext, fast_status) as i32;
    const OFF_PROTO_ID: i32 = offset_of!(JitContext, proto_id) as i32;
    const OFF_CONTEXT_BITS: i32 = offset_of!(JitContext, context_bits) as i32;
    const OFF_REG_BASE: i32 = offset_of!(JitContext, reg_base) as i32;
    const OFF_REG_COUNT: i32 = offset_of!(JitContext, reg_count) as i32;
    const OFF_REG_STACK_BASE_PTR: i32 = offset_of!(JitContext, reg_stack_base_ptr) as i32;
    const OFF_REG_STACK_CAP: i32 = offset_of!(JitContext, reg_stack_cap) as i32;
    const OFF_REG_TOP_PTR: i32 = offset_of!(JitContext, reg_top_ptr) as i32;
    const OFF_DIRECT_TARGETS_PTR: i32 = offset_of!(JitContext, direct_targets_ptr) as i32;
    const OFF_DIRECT_TARGETS_LEN: i32 = offset_of!(JitContext, direct_targets_len) as i32;
    const OFF_FRAME_STACK: i32 = offset_of!(JitContext, frame_stack) as i32;
    const OFF_FS_PTR: i32 = offset_of!(crate::vm::FrameStackRaw, ptr) as i32;
    const OFF_FS_LEN: i32 = offset_of!(crate::vm::FrameStackRaw, len) as i32;
    const OFF_FS_CAP: i32 = offset_of!(crate::vm::FrameStackRaw, cap) as i32;
    const OFF_GLOBAL_THIS_BITS: i32 = offset_of!(JitContext, global_this_bits) as i32;
    const OFF_ARENA_BASE: i32 = offset_of!(JitContext, arena_base) as i32;
    const OFF_ARENA_MASK: i32 = offset_of!(JitContext, arena_mask) as i32;

    const ARENA_HDR_SHAPE: i32 = 0;
    const ARENA_HDR_STATE: i32 = 5;
    const ARENA_HDR_FLAGS: i32 = 7;
    /// Function cells keep the captured context index in the `word1` storage half.
    const ARENA_HDR_CONTEXT: i32 = 12;
    const ARENA_HDR_PROTO: i32 = 8;
    const ARENA_HDR_STORAGE: i32 = 12;
    const ARENA_OBJ_INLINE_SLOTS: i32 = 16;
    const ARENA_OBJ_SLOT_LEN: i32 = 16 + (INLINE_PROP_SLOTS as i32) * 8;
    const ARENA_OVF_LEN: i32 = 16;
    const ARENA_OVF_DATA: i32 = 24;
    const ARENA_HDR_DATA_PTR: i32 = 24;
    const ARENA_CTX_SLOTS: i32 = 16;
    const ARENA_CELL_STATE_OLD: i32 = 2;
    const ARENA_FLAG_FROZEN: u32 = 1 << 1;
    const ARENA_FLAG_IS_PROTOTYPE: u32 = 1 << 2;
    const ARENA_FLAG_DICT_MODE: u32 = 1 << 3;

    const OFF_DT_FN_PTR: i32 = offset_of!(DirectCallTarget, fn_ptr) as i32;
    const OFF_DT_REG_COUNT: i32 = offset_of!(DirectCallTarget, reg_count) as i32;
    const OFF_DT_IS_STRICT: i32 = offset_of!(DirectCallTarget, is_strict) as i32;
    const OFF_DT_HAS_REST: i32 = offset_of!(DirectCallTarget, has_rest) as i32;
    const OFF_DT_GLOBAL_ICS_PTR: i32 = offset_of!(DirectCallTarget, global_ics_ptr) as i32;
    const OFF_DT_GLOBAL_ICS_LEN: i32 = offset_of!(DirectCallTarget, global_ics_len) as i32;
    const SIZE_DIRECT_TARGET: usize = std::mem::size_of::<DirectCallTarget>();

    const OFF_JF_PROTO_ID: i32 = offset_of!(JitFrame, proto_id) as i32;
    // One 32-bit store at this offset writes `flags` (low half) and `argc` (high half).
    const OFF_JF_FLAGS_ARGC: i32 = offset_of!(JitFrame, flags) as i32;
    const OFF_JF_IP: i32 = offset_of!(JitFrame, ip) as i32;
    const OFF_JF_REG_BASE: i32 = offset_of!(JitFrame, reg_base) as i32;
    const OFF_JF_REG_COUNT: i32 = offset_of!(JitFrame, reg_count) as i32;
    const OFF_JF_THIS_VAL: i32 = offset_of!(JitFrame, this_val) as i32;
    const OFF_JF_CALLEE: i32 = offset_of!(JitFrame, callee) as i32;
    // One 64-bit store at this offset writes `extras` (low half) and `context` (high half).
    const OFF_JF_EXTRAS: i32 = offset_of!(JitFrame, extras) as i32;
    const OFF_JF_EXTRAS_CONTEXT: i32 = offset_of!(JitFrame, extras) as i32;
    const SIZE_JIT_FRAME: usize = std::mem::size_of::<JitFrame>();

    const OFF_MATH_FLOOR: i32 = offset_of!(JitHelpers, math_floor) as i32;
    const OFF_MATH_SIN: i32 = offset_of!(JitHelpers, math_sin) as i32;
    const OFF_MATH_COS: i32 = offset_of!(JitHelpers, math_cos) as i32;
    const OFF_EXEC_SINGLE_OP: i32 = offset_of!(JitHelpers, exec_single_op) as i32;
    const OFF_IS_TRUTHY: i32 = offset_of!(JitHelpers, is_truthy) as i32;
    const OFF_LOAD_CTX: i32 = offset_of!(JitHelpers, load_ctx) as i32;
    const OFF_STORE_CTX: i32 = offset_of!(JitHelpers, store_ctx) as i32;
    const OFF_LOAD_CONST_STR: i32 = offset_of!(JitHelpers, load_const_str) as i32;
    const OFF_GET_GLOBAL: i32 = offset_of!(JitHelpers, get_global) as i32;
    const OFF_SET_GLOBAL: i32 = offset_of!(JitHelpers, set_global) as i32;
    const OFF_GET_PROP: i32 = offset_of!(JitHelpers, get_prop) as i32;
    const OFF_SET_PROP: i32 = offset_of!(JitHelpers, set_prop) as i32;
    const OFF_DEFINE_OWN_PROP: i32 = offset_of!(JitHelpers, define_own_prop) as i32;
    const OFF_GET_INDEX: i32 = offset_of!(JitHelpers, get_index) as i32;
    const OFF_SET_INDEX: i32 = offset_of!(JitHelpers, set_index) as i32;
    const OFF_DEFINE_OWN_INDEX: i32 = offset_of!(JitHelpers, define_own_index) as i32;
    const OFF_CALL: i32 = offset_of!(JitHelpers, call) as i32;
    const OFF_CALL_HOST_METHOD: i32 = offset_of!(JitHelpers, call_host_method) as i32;
    const OFF_CALL_FAST_HOST: i32 = offset_of!(JitHelpers, call_fast_host) as i32;
    const OFF_CALL_FAST_GETTER: i32 = offset_of!(JitHelpers, call_fast_getter) as i32;
    const OFF_RESUME_CHILD_IN_PLACE: i32 = offset_of!(JitHelpers, resume_child_in_place) as i32;
    const OFF_RELEASE_FRAME_EXTRAS: i32 = offset_of!(JitHelpers, release_frame_extras) as i32;
    const OFF_TYPEOF_VAL: i32 = offset_of!(JitHelpers, typeof_val) as i32;
    const OFF_NEW_OBJECT: i32 = offset_of!(JitHelpers, new_object) as i32;
    const OFF_NEW_ARRAY: i32 = offset_of!(JitHelpers, new_array) as i32;
    const OFF_STR_EQ: i32 = offset_of!(JitHelpers, str_eq) as i32;
    const OFF_BARRIER_CELL: i32 = offset_of!(JitHelpers, barrier_cell) as i32;
    const OFF_INSTANCEOF: i32 = offset_of!(JitHelpers, instanceof) as i32;

    const OFF_LP_CELL_PTR: i32 = offset_of!(LiveProtoIc, cell_ptr) as i32;
    const OFF_LP_EXP_VER: i32 = offset_of!(LiveProtoIc, expected_version) as i32;
    const OFF_LP_EXPECTED_PROTO: i32 = offset_of!(LiveProtoIc, expected_proto_idx) as i32;
    const OFF_LP_HOLDER_IDX: i32 = offset_of!(LiveProtoIc, holder_idx) as i32;
    const OFF_LP_HOLDER_SLOT: i32 = offset_of!(LiveProtoIc, holder_slot) as i32;
    const OFF_LP_GETTER_PROTO_ID: i32 = offset_of!(LiveProtoIc, getter_proto_id) as i32;
    const OFF_LP_FAST_GETTER_ID: i32 = offset_of!(LiveProtoIc, fast_getter_id) as i32;
    const OFF_LP_RECV_SHAPE: i32 = offset_of!(LiveProtoIc, receiver_shape) as i32;

    const OFF_GIC_E0_EPOCH: i32 =
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, epoch)) as i32;
    const OFF_GIC_E0_VALUE: i32 =
        (offset_of!(GlobalIcSlot, e0) + offset_of!(GlobalIcEntry, value)) as i32;
    const OFF_GIC_E1_EPOCH: i32 =
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, epoch)) as i32;
    const OFF_GIC_E1_VALUE: i32 =
        (offset_of!(GlobalIcSlot, e1) + offset_of!(GlobalIcEntry, value)) as i32;
    const SIZE_GLOBAL_IC: usize = std::mem::size_of::<GlobalIcSlot>();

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

    struct BaselineEmitter {
        a: X64Asm,
        exit_ok_patches: Vec<usize>,
        exit_bailout_patches: Vec<usize>,
        exit_error_patches: Vec<usize>,
        exit_fuel_patches: Vec<usize>,
        single_op_patches: Vec<usize>,
        pc_patches: Vec<(usize, u32)>,
        embedded_proto_ids: Vec<u32>,
        validity_cells: Vec<std::sync::Arc<crate::vm::ValidityCell>>,
    }

    impl BaselineEmitter {
        fn new(code_len: usize) -> Self {
            Self {
                a: X64Asm::with_capacity(code_len.saturating_mul(24).max(256)),
                exit_ok_patches: Vec::new(),
                exit_bailout_patches: Vec::new(),
                exit_error_patches: Vec::new(),
                exit_fuel_patches: Vec::new(),
                single_op_patches: Vec::new(),
                pc_patches: Vec::new(),
                embedded_proto_ids: Vec::new(),
                validity_cells: Vec::new(),
            }
        }

        fn emit_prologue(&mut self, proto_id: u32, reg_count: u16) {
            self.a.push(Reg::Rbp);
            self.a.push(Reg::Rbx);
            self.a.push(Reg::R12);
            self.a.push(Reg::R13);
            self.a.push(Reg::R14);
            self.a.push(Reg::R15);
            // Entry RSP % 16 == 8; 6 pushes = 48 bytes; sub 88 aligns RSP % 16 == 0
            // and reserves `[rsp + 0..64]` as an inline `args: [u64; 8]` call buffer.
            self.a.sub_ri64(Reg::Rsp, 88);
            self.a.mov_rr(CTX, Reg::Rdi);
            if proto_id != u32::MAX {
                self.a.mov_ri32(Reg::Rax, proto_id);
                self.a.mov_mr32(CTX, OFF_PROTO_ID, Reg::Rax);
            }
            self.a.mov_ri64(Reg::Rax, u64::from(reg_count));
            self.a.mov_mr(CTX, OFF_REG_COUNT, Reg::Rax);
            reload_cached_ptrs(&mut self.a);
        }

        fn emit_epilogue_restore_ret(&mut self) {
            self.a.add_ri64(Reg::Rsp, 88);
            self.a.pop(Reg::R15);
            self.a.pop(Reg::R14);
            self.a.pop(Reg::R13);
            self.a.pop(Reg::R12);
            self.a.pop(Reg::Rbx);
            self.a.pop(Reg::Rbp);
            self.a.ret();
        }

        fn emit_exit_stubs(&mut self) {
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

            // Shared `slow_single_op` helper stub invoked with `esi = pc`.
            // Entry RSP % 16 == 8 (call pushed return address); sub 8 aligns RSP % 16 == 0.
            let stub_pos = self.a.pos();
            for p in self.single_op_patches.drain(..) {
                self.a.patch_rel32(p, stub_pos);
            }
            self.a.sub_ri64(Reg::Rsp, 8);
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_EXEC_SINGLE_OP);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.cmp_ri32(Reg::Rax, SINGLE_OP_OK);
            let ok_ret = self.a.jcc_rel32(Cond::E);
            self.a.cmp_ri32(Reg::Rax, SINGLE_OP_BAILOUT);
            let bail_exit = self.a.jcc_rel32(Cond::E);
            self.a.cmp_ri32(Reg::Rax, SINGLE_OP_RETURN);
            let ret_exit = self.a.jcc_rel32(Cond::E);
            // Discard alignment slot (8) + return address (8) to restore frame RSP.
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
            self.a.mov_rr(Reg::R9, Reg::Rax);
            self.a.shr_ri8(Reg::R9, 32);
            self.a.mov_ri32(Reg::R10, prefix as u32);
            self.a.cmp_rr(Reg::R9, Reg::R10);
            miss.push(self.a.jcc_rel32(Cond::Ne));
        }

        /// Given `Rax = handle_bits` (already checked for the expected handle prefix),
        /// checks `arena_base != 0` and `(u32)Rax != 0`, then leaves zero-extended
        /// `cell_off` in `Rcx` and `hdr_ptr = arena_base + ((cell_off & arena_mask) << 3)` in `Rdx`.
        /// Clobbers `R9`, `R10`.
        fn emit_arena_hdr(&mut self, miss: &mut Vec<usize>) {
            self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
            self.a.test_rr(Reg::Rdx, Reg::Rdx);
            miss.push(self.a.jcc_rel32(Cond::E));

            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.mov_ri32(Reg::R10, u32::MAX);
            self.a.and_rr(Reg::Rcx, Reg::R10);
            self.a.test_rr32(Reg::Rcx, Reg::Rcx);
            miss.push(self.a.jcc_rel32(Cond::E));

            self.a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
            self.a.and_rr32(Reg::R9, Reg::Rcx);
            self.a.shl_ri8(Reg::R9, 3);
            self.a.add_rr(Reg::Rdx, Reg::R9);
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

            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rr(Reg::Rsi, cell_off_reg);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_BARRIER_CELL);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);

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

        fn emit_get_global(&mut self, proto: &FunctionProto, pc: u32, dst: u16, name_idx: u16) {
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_LEN);
            self.a.mov_ri32(Reg::Rcx, u32::from(name_idx));
            self.a.cmp_rr(Reg::Rcx, Reg::Rax);
            let s1 = self.a.jcc_rel32(Cond::Ae);

            self.a.mov_rm(Reg::Rdx, CTX, OFF_GLOBAL_EPOCH_PTR);
            self.a.mov_rm(Reg::Rdx, Reg::Rdx, 0);
            self.a.test_rr(Reg::Rdx, Reg::Rdx);
            let s2 = self.a.jcc_rel32(Cond::E);

            let byte_off = (usize::from(name_idx) * SIZE_GLOBAL_IC) as i32;
            self.a.mov_rm(Reg::Rax, CTX, OFF_GLOBAL_ICS_PTR);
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
            let j_done1 = self.a.jmp_rel32();

            let hit0_pos = self.a.pos();
            self.a.patch_rel32(j_hit0, hit0_pos);
            self.a
                .mov_rm(Reg::Rax, Reg::Rax, byte_off + OFF_GIC_E0_VALUE);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
            let j_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            self.a.patch_rel32(s1, slow_pos);
            self.a.patch_rel32(s2, slow_pos);
            self.a.patch_rel32(s3, slow_pos);
            let allow_missing_for_typeof = matches!(
                proto.code.get((pc + 1) as usize),
                Some(OpCode::Typeof { src, .. }) if *src == dst
            );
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
        }

        fn emit_set_global(&mut self, pc: u32, name_idx: u16, src: u16) {
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(src));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rsi, u32::from(name_idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_SET_GLOBAL);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);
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
            let mut j_done = Vec::new();
            let mut miss = Vec::new();
            if let Some(entries) = proto
                .ic_slot(usize::from(ic_idx))
                .filter(|ic| ic.state() != IcState::Megamorphic && !ic.entries().is_empty())
                .map(|ic| ic.entries())
                .filter(|entries| {
                    entries.iter().all(|e| {
                        e.slot
                            .checked_mul(8)
                            .and_then(|v| v.checked_add(ARENA_OVF_DATA as u32))
                            .and_then(|v| i32::try_from(v).ok())
                            .is_some()
                    })
                })
            {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                // Guard !DICT_MODE (`byte[hdr + 7] & 8 == 0`).
                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                self.a.and_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);

                for (i, entry) in entries.iter().enumerate() {
                    self.a.cmp_ri32(Reg::Rcx, entry.shape.0 as i32);
                    let j_next = self.a.jcc_rel32(Cond::Ne);

                    self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                    self.a.cmp_ri32(Reg::R9, entry.slot as i32);
                    miss.push(self.a.jcc_rel32(Cond::Be));

                    if (entry.slot as usize) < INLINE_PROP_SLOTS {
                        let off = ARENA_OBJ_INLINE_SLOTS + (entry.slot as i32) * 8;
                        self.a.mov_rm(Reg::Rax, Reg::Rdx, off);
                    } else {
                        self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_STORAGE);
                        self.a.test_rr32(Reg::R9, Reg::R9);
                        miss.push(self.a.jcc_rel32(Cond::E));
                        self.a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
                        self.a.and_rr32(Reg::R9, Reg::R10);
                        self.a.shl_ri8(Reg::R9, 3);
                        self.a.mov_rm(Reg::R10, CTX, OFF_ARENA_BASE);
                        self.a.add_rr(Reg::R10, Reg::R9);
                        let ov_idx = (entry.slot - INLINE_PROP_SLOTS as u32) as i32;
                        self.a.mov_rm32(Reg::R9, Reg::R10, ARENA_OVF_LEN);
                        self.a.cmp_ri32(Reg::R9, ov_idx);
                        miss.push(self.a.jcc_rel32(Cond::Be));
                        self.a
                            .mov_rm(Reg::Rax, Reg::R10, ARENA_OVF_DATA + ov_idx * 8);
                    }
                    self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                    self.a.mov_rm(Reg::R9, CTX, OFF_IC_HITS);
                    self.a.add_ri64(Reg::R9, 1);
                    self.a.mov_mr(CTX, OFF_IC_HITS, Reg::R9);
                    j_done.push(self.a.jmp_rel32());

                    if i + 1 < entries.len() {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(j_next, next_pos);
                    } else {
                        miss.push(j_next);
                    }
                }
            } else if let Some(entry) = proto
                .ic_slot(usize::from(ic_idx))
                .and_then(|ic| ic.proto_entry())
            {
                let is_fast_getter = entry.getter.is_some() && entry.fast_getter_id.is_some();
                let is_data_slot = entry.getter.is_none();
                if is_fast_getter || is_data_slot {
                    let live_ic_addr = (entry.receiver_kind == HeapKind::Object)
                        .then(|| {
                            proto
                                .live_proto_ics
                                .get(usize::from(ic_idx))
                                .map(|p| p as *const LiveProtoIc as u64)
                        })
                        .flatten();

                    let kind_supported = matches!(
                        entry.receiver_kind,
                        HeapKind::Object | HeapKind::Array | HeapKind::String | HeapKind::RegExp
                    );
                    if kind_supported
                        && (live_ic_addr.is_some()
                            || entry.fast_getter_id.is_some()
                            || entry
                                .holder_slot
                                .checked_mul(8)
                                .and_then(|v| i32::try_from(v).ok())
                                .is_some())
                    {
                        self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                        if let Some(lp) = live_ic_addr {
                            self.a.mov_ri64(Reg::R11, lp);
                        }

                        // Guard receiver kind / shape / expected proto.
                        match entry.receiver_kind {
                            HeapKind::Object => {
                                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                                self.emit_arena_hdr(&mut miss);

                                // Guard !DICT_MODE (`byte[hdr + 7] & 8 == 0`).
                                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                                self.a.mov_ri32(Reg::R10, ARENA_FLAG_DICT_MODE);
                                self.a.and_rr32(Reg::R9, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));

                                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                                if live_ic_addr.is_some() {
                                    self.a.mov_rm32(Reg::R10, Reg::R11, OFF_LP_RECV_SHAPE);
                                } else {
                                    self.a.mov_ri32(Reg::R10, entry.receiver_shape.0);
                                }
                                self.a.cmp_rr32(Reg::Rcx, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));

                                // LiveProtoIc uses FAST_META_NO_PROTO for null; arena hdr uses 0.
                                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                                if live_ic_addr.is_some() {
                                    self.a.mov_rm32(Reg::R10, Reg::R11, OFF_LP_EXPECTED_PROTO);
                                    self.a.cmp_ri32(Reg::R10, FAST_META_NO_PROTO as i32);
                                    let j_proto_ok = self.a.jcc_rel32(Cond::Ne);
                                    self.a.xor_rr32(Reg::R10, Reg::R10);
                                    let proto_ok_pos = self.a.pos();
                                    self.a.patch_rel32(j_proto_ok, proto_ok_pos);
                                } else {
                                    let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                                    self.a.mov_ri32(Reg::R10, want_proto);
                                }
                                self.a.cmp_rr32(Reg::Rcx, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                            HeapKind::Array => {
                                self.emit_guard_handle_prefix(ARRAY_HANDLE_PREFIX, &mut miss);
                                self.emit_arena_hdr(&mut miss);
                                let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                                self.a.cmp_ri32(Reg::Rcx, want_proto as i32);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                                self.a.mov_rm(Reg::R9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
                                self.a.mov_rm(Reg::R9, Reg::R9, 0);
                                self.a.test_rr(Reg::R9, Reg::R9);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                            HeapKind::String => {
                                self.a.mov_rr(Reg::R9, Reg::Rax);
                                self.a.shr_ri8(Reg::R9, 32);
                                self.a.mov_ri32(Reg::R10, STRING_HANDLE_PREFIX as u32);
                                self.a.cmp_rr(Reg::R9, Reg::R10);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                                let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                                self.a.mov_rm32(Reg::Rcx, CTX, OFF_STRING_PROTO_IDX);
                                self.a.cmp_ri32(Reg::Rcx, want_proto as i32);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                            HeapKind::RegExp => {
                                self.emit_guard_handle_prefix(REGEXP_HANDLE_PREFIX, &mut miss);
                                self.emit_arena_hdr(&mut miss);
                                let want_proto = entry.expected_proto.map_or(0, |h| h.index());
                                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_PROTO);
                                self.a.cmp_ri32(Reg::Rcx, want_proto as i32);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                                self.a.mov_rm(Reg::R9, CTX, OFF_ARRAY_PROPS_LEN_PTR);
                                self.a.mov_rm(Reg::R9, Reg::R9, 0);
                                self.a.test_rr(Reg::R9, Reg::R9);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                            _ => {}
                        }

                        // Guard per-prototype validity cell version matches entry / live IC.
                        if live_ic_addr.is_some() {
                            self.a.mov_rm(Reg::R9, Reg::R11, OFF_LP_CELL_PTR);
                            self.a.mov_rm32(Reg::R9, Reg::R9, 0);
                            self.a.mov_rm32(Reg::R10, Reg::R11, OFF_LP_EXP_VER);
                            self.a.cmp_rr32(Reg::R9, Reg::R10);
                            miss.push(self.a.jcc_rel32(Cond::Ne));
                        } else if let Some(guard) = entry.cell.as_ref() {
                            self.a.mov_ri64(Reg::R9, guard.version_ptr() as u64);
                            self.a.mov_rm32(Reg::R9, Reg::R9, 0);
                            self.a.mov_ri32(Reg::R10, guard.version);
                            self.a.cmp_rr32(Reg::R9, Reg::R10);
                            miss.push(self.a.jcc_rel32(Cond::Ne));
                            self.validity_cells.push(std::sync::Arc::clone(&guard.cell));
                        }

                        if let Some(fg_id) = entry.fast_getter_id
                            && entry.getter.is_some()
                        {
                            if live_ic_addr.is_some() {
                                self.a.mov_rm32(Reg::Rcx, Reg::R11, OFF_LP_FAST_GETTER_ID);
                                self.a.cmp_ri32(Reg::Rcx, fg_id as i32);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                            }
                            // Fast host getter: cannot GC/throw on hit (no fuel flush/reload).
                            self.a.mov_rr(Reg::Rdi, CTX);
                            self.a.mov_ri32(Reg::Rsi, fg_id);
                            self.a.mov_rm(Reg::Rdx, REGS, reg_off(obj));
                            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
                            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_CALL_FAST_GETTER);
                            self.a.call_r(Reg::Rax);
                            self.a.mov_rm32(Reg::Rcx, CTX, OFF_FAST_STATUS);
                            self.a.test_rr32(Reg::Rcx, Reg::Rcx);
                            miss.push(self.a.jcc_rel32(Cond::Ne));
                            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                            j_done.push(self.a.jmp_rel32());
                        } else {
                            // Plain prototype data/method slot load from holder object.
                            if live_ic_addr.is_some() {
                                self.a.mov_rm32(Reg::Rcx, Reg::R11, OFF_LP_GETTER_PROTO_ID);
                                self.a.cmp_ri32(Reg::Rcx, -1);
                                miss.push(self.a.jcc_rel32(Cond::Ne));
                                self.a.mov_rm32(Reg::R8, Reg::R11, OFF_LP_HOLDER_IDX);
                                self.a.mov_rm32(Reg::R9, Reg::R11, OFF_LP_HOLDER_SLOT);
                            } else {
                                self.a.mov_ri32(Reg::R8, entry.holder_handle.index());
                                self.a.mov_ri32(Reg::R9, entry.holder_slot);
                            }

                            // Guard arena_base != 0 and holder_cell != 0.
                            self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
                            self.a.test_rr(Reg::Rdx, Reg::Rdx);
                            miss.push(self.a.jcc_rel32(Cond::E));
                            self.a.test_rr32(Reg::R8, Reg::R8);
                            miss.push(self.a.jcc_rel32(Cond::E));

                            // Rdx = holder_hdr = arena_base + ((holder_cell & arena_mask) << 3).
                            self.a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
                            self.a.and_rr32(Reg::R8, Reg::R10);
                            self.a.shl_ri8(Reg::R8, 3);
                            self.a.add_rr(Reg::Rdx, Reg::R8);

                            // Guard !DICT_MODE on holder.
                            self.a.movzx_rm8(Reg::R10, Reg::Rdx, ARENA_HDR_FLAGS);
                            self.a.mov_ri32(Reg::Rcx, ARENA_FLAG_DICT_MODE);
                            self.a.and_rr32(Reg::R10, Reg::Rcx);
                            miss.push(self.a.jcc_rel32(Cond::Ne));

                            // Guard holder_slot < slot_len.
                            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                            self.a.cmp_rr32(Reg::Rcx, Reg::R9);
                            miss.push(self.a.jcc_rel32(Cond::Be));

                            self.a.cmp_ri32(Reg::R9, INLINE_PROP_SLOTS as i32);
                            let j_ovf = self.a.jcc_rel32(Cond::Ae);

                            self.a.shl_ri8(Reg::R9, 3);
                            self.a.add_rr(Reg::Rdx, Reg::R9);
                            self.a.mov_rm(Reg::Rax, Reg::Rdx, ARENA_OBJ_INLINE_SLOTS);
                            let j_store = self.a.jmp_rel32();

                            let ovf_pos = self.a.pos();
                            self.a.patch_rel32(j_ovf, ovf_pos);
                            self.a.mov_rm32(Reg::R8, Reg::Rdx, ARENA_HDR_STORAGE);
                            self.a.test_rr32(Reg::R8, Reg::R8);
                            miss.push(self.a.jcc_rel32(Cond::E));
                            self.a.mov_rm32(Reg::R10, CTX, OFF_ARENA_MASK);
                            self.a.and_rr32(Reg::R8, Reg::R10);
                            self.a.shl_ri8(Reg::R8, 3);
                            self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
                            self.a.add_rr(Reg::Rdx, Reg::R8);
                            self.a.sub_ri32(Reg::R9, INLINE_PROP_SLOTS as i32);
                            self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_OVF_LEN);
                            self.a.cmp_rr32(Reg::Rcx, Reg::R9);
                            miss.push(self.a.jcc_rel32(Cond::Be));
                            self.a.shl_ri8(Reg::R9, 3);
                            self.a.add_rr(Reg::Rdx, Reg::R9);
                            self.a.mov_rm(Reg::Rax, Reg::Rdx, ARENA_OVF_DATA);

                            let store_pos = self.a.pos();
                            self.a.patch_rel32(j_store, store_pos);
                            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                            j_done.push(self.a.jmp_rel32());
                        }
                    }
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rdx, u32::from(name_idx));
            self.a.mov_ri32(Reg::Rcx, u32::from(ic_idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_GET_PROP);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            if !j_done.is_empty() {
                let done_pos = self.a.pos();
                for j in j_done {
                    self.a.patch_rel32(j, done_pos);
                }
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
            let mut j_done = Vec::new();
            let mut miss = Vec::new();
            if let Some(entries) = proto
                .ic_slot(usize::from(ic_idx))
                .filter(|ic| ic.state() != IcState::Megamorphic && !ic.entries().is_empty())
                .map(|ic| ic.entries())
                .filter(|entries| {
                    entries.iter().all(|e| {
                        e.slot
                            .checked_mul(8)
                            .and_then(|v| v.checked_add(ARENA_OVF_DATA as u32))
                            .and_then(|v| i32::try_from(v).ok())
                            .is_some()
                    })
                })
            {
                self.a.mov_rm(Reg::Rax, REGS, reg_off(obj));
                self.emit_guard_handle_prefix(OBJECT_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);

                // Reject frozen, prototype, and dict-mode objects.
                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(
                    Reg::R10,
                    ARENA_FLAG_FROZEN | ARENA_FLAG_IS_PROTOTYPE | ARENA_FLAG_DICT_MODE,
                );
                self.a.and_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                self.a.mov_rr(Reg::R8, Reg::Rcx);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);

                for (i, entry) in entries.iter().enumerate() {
                    self.a.cmp_ri32(Reg::Rcx, entry.shape.0 as i32);
                    let j_next = self.a.jcc_rel32(Cond::Ne);

                    self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OBJ_SLOT_LEN);
                    self.a.cmp_ri32(Reg::R9, entry.slot as i32);
                    miss.push(self.a.jcc_rel32(Cond::Be));

                    self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
                    if (entry.slot as usize) < INLINE_PROP_SLOTS {
                        let off = ARENA_OBJ_INLINE_SLOTS + (entry.slot as i32) * 8;
                        self.a.mov_mr(Reg::Rdx, off, Reg::Rcx);
                        self.emit_arena_write_barrier(Reg::R8, Reg::Rdx, Reg::Rcx);
                    } else {
                        self.a.mov_rm32(Reg::R8, Reg::Rdx, ARENA_HDR_STORAGE);
                        self.a.test_rr32(Reg::R8, Reg::R8);
                        miss.push(self.a.jcc_rel32(Cond::E));
                        self.a.mov_rm32(Reg::R9, CTX, OFF_ARENA_MASK);
                        self.a.and_rr32(Reg::R9, Reg::R8);
                        self.a.shl_ri8(Reg::R9, 3);
                        self.a.mov_rm(Reg::Rdx, CTX, OFF_ARENA_BASE);
                        self.a.add_rr(Reg::Rdx, Reg::R9);
                        let ov_idx = (entry.slot - INLINE_PROP_SLOTS as u32) as i32;
                        self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_OVF_LEN);
                        self.a.cmp_ri32(Reg::R9, ov_idx);
                        miss.push(self.a.jcc_rel32(Cond::Be));
                        self.a
                            .mov_mr(Reg::Rdx, ARENA_OVF_DATA + ov_idx * 8, Reg::Rcx);
                        self.emit_arena_write_barrier(Reg::R8, Reg::Rdx, Reg::Rcx);
                    }
                    self.a.mov_rm(Reg::R9, CTX, OFF_IC_HITS);
                    self.a.add_ri64(Reg::R9, 1);
                    self.a.mov_mr(CTX, OFF_IC_HITS, Reg::R9);
                    j_done.push(self.a.jmp_rel32());

                    if i + 1 < entries.len() {
                        let next_pos = self.a.pos();
                        self.a.patch_rel32(j_next, next_pos);
                    } else {
                        miss.push(j_next);
                    }
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_ri32(Reg::Rdx, u32::from(name_idx));
            self.a.mov_ri32(Reg::R8, u32::from(ic_idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(
                Reg::Rax,
                Reg::Rax,
                if define_own {
                    OFF_DEFINE_OWN_PROP
                } else {
                    OFF_SET_PROP
                },
            );
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);

            if !j_done.is_empty() {
                let done_pos = self.a.pos();
                for j in j_done {
                    self.a.patch_rel32(j, done_pos);
                }
            }
        }

        fn emit_get_index(&mut self, proto: &FunctionProto, pc: u32, dst: u16, obj: u16, key: u16) {
            let fb = proto.index_feedback.get(pc as usize).copied().unwrap_or(0);
            let emit_arr = fb == 0 || (fb & crate::bytecode::IDX_FB_ARRAY) != 0;
            let emit_f32 = fb == 0 || (fb & crate::bytecode::IDX_FB_TA_F32) != 0;
            let emit_i32 = fb == 0 || (fb & crate::bytecode::IDX_FB_TA_I32) != 0;
            let emit_ta = emit_f32 || emit_i32;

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
                self.a.mov_ri64(Reg::R9, TAG_MASK);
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

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                self.a.mov_ri64(Reg::R9, TAG_MASK);
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_SHAPE);

                if emit_f32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_F32 as i32);
                    let j_not_f32 = self.a.jcc_rel32(Cond::Ne);
                    if !emit_i32 {
                        miss.push(j_not_f32);
                    }

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.mov_ri32(Reg::R10, u32::MAX);
                    self.a.and_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ae));

                    self.a.mov_rm(Reg::Rdx, Reg::Rdx, ARENA_HDR_DATA_PTR);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    miss.push(self.a.jcc_rel32(Cond::E));

                    self.a.shl_ri8(Reg::R9, 2);
                    self.a.add_rr(Reg::Rdx, Reg::R9);
                    self.a.movss_xm(Xmm::Xmm0, Reg::Rdx, 0);
                    self.a.cvtss2sd(Xmm::Xmm0, Xmm::Xmm0);
                    self.emit_store_xmm_f64(dst, Xmm::Xmm0);
                    done_jumps.push(self.a.jmp_rel32());

                    if emit_i32 {
                        let i32_pos = self.a.pos();
                        self.a.patch_rel32(j_not_f32, i32_pos);
                    }
                }

                if emit_i32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_I32 as i32);
                    miss.push(self.a.jcc_rel32(Cond::Ne));

                    self.a.mov_rr(Reg::R9, Reg::Rcx);
                    self.a.mov_ri32(Reg::R10, u32::MAX);
                    self.a.and_rr(Reg::R9, Reg::R10);
                    self.a.mov_rm32(Reg::R10, Reg::Rdx, ARENA_HDR_STORAGE);
                    self.a.cmp_rr32(Reg::R9, Reg::R10);
                    miss.push(self.a.jcc_rel32(Cond::Ae));

                    self.a.mov_rm(Reg::Rdx, Reg::Rdx, ARENA_HDR_DATA_PTR);
                    self.a.test_rr(Reg::Rdx, Reg::Rdx);
                    miss.push(self.a.jcc_rel32(Cond::E));

                    self.a.shl_ri8(Reg::R9, 2);
                    self.a.add_rr(Reg::Rdx, Reg::R9);
                    self.a.mov_rm32(Reg::Rax, Reg::Rdx, 0);
                    self.emit_store_smi_rax(dst);
                    done_jumps.push(self.a.jmp_rel32());
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(key));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_GET_INDEX);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
            self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

            let done_pos = self.a.pos();
            for j in done_jumps {
                self.a.patch_rel32(j, done_pos);
            }
        }

        fn emit_set_index(&mut self, proto: &FunctionProto, pc: u32, obj: u16, key: u16, val: u16) {
            let fb = proto.index_feedback.get(pc as usize).copied().unwrap_or(0);
            let emit_arr = fb == 0 || (fb & crate::bytecode::IDX_FB_ARRAY) != 0;
            let emit_f32 = fb == 0 || (fb & crate::bytecode::IDX_FB_TA_F32) != 0;
            let emit_i32 = fb == 0 || (fb & crate::bytecode::IDX_FB_TA_I32) != 0;
            let emit_ta = emit_f32 || emit_i32;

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

                self.a.mov_rm(Reg::Rcx, REGS, reg_off(key));
                self.a.mov_ri64(Reg::R9, TAG_MASK);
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
                self.a.mov_ri64(Reg::R9, TAG_MASK);
                miss.push(self.emit_guard_smi(Reg::Rcx, Reg::R11, Reg::R9));

                self.a.mov_rm32(Reg::R9, Reg::Rdx, ARENA_HDR_SHAPE);

                if emit_f32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_F32 as i32);
                    let j_not_f32 = self.a.jcc_rel32(Cond::Ne);
                    if !emit_i32 {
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

                    if emit_i32 {
                        let i32_pos = self.a.pos();
                        self.a.patch_rel32(j_not_f32, i32_pos);
                    }
                }

                if emit_i32 {
                    self.a.cmp_ri32(Reg::R9, FAST_META_TA_I32 as i32);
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
                    self.a.mov_ri64(Reg::R9, TAG_MASK);
                    miss.push(self.emit_guard_smi(Reg::Rax, Reg::Rcx, Reg::R9));
                    self.a.mov_mr32(Reg::R11, 0, Reg::Rax);
                    done_jumps.push(self.a.jmp_rel32());
                }
            }

            let slow_pos = self.a.pos();
            for p in miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(obj));
            self.a.mov_rm(Reg::Rdx, REGS, reg_off(key));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(val));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_SET_INDEX);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_i32_error(pc);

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
            } else if let Some(CallTarget::JsProto {
                proto_id: target_proto_id,
            }) = call_target
            {
                crate::jit::record_embedded_proto_id(&mut self.embedded_proto_ids, target_proto_id);
                // 1. Guard callee is a plain Function handle matching `target_proto_id`.
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.emit_guard_handle_prefix(FUNCTION_HANDLE_PREFIX, &mut miss);
                self.emit_arena_hdr(&mut miss);
                // Cross-realm guard: `(fn_state >> 16) == ctx.realm_index`.
                self.a.mov_rm32(Reg::R9, Reg::Rdx, FN_STATE_OFFSET);
                self.a.shr_ri8(Reg::R9, FN_STATE_REALM_SHIFT as u8);
                self.a
                    .mov_rm32(Reg::R10, CTX, offset_of!(JitContext, realm_index) as i32);
                self.a.cmp_rr32(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                self.a.movzx_rm8(Reg::R9, Reg::Rdx, ARENA_HDR_FLAGS);
                self.a.mov_ri32(Reg::R10, u32::from(FN_FLAG_DIRECT.bits()));
                self.a.and_rr32(Reg::R9, Reg::R10);
                let j_direct = self.a.jcc_rel32(Cond::Ne);
                // An arrow with a bound `this` is direct too: no `with` stack, and a bound
                // `new.target` of `undefined`, which a frame without extras reports.
                self.a.mov_rm32(Reg::R9, Reg::Rdx, FN_STATE_OFFSET);
                self.a.mov_ri32(Reg::R10, FN_STATE_ARROW_MASK);
                self.a.and_rr32(Reg::R9, Reg::R10);
                self.a.cmp_ri32(Reg::R9, FN_STATE_BOUND_THIS as i32);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                self.a.mov_rm(Reg::R9, Reg::Rdx, FN_BOUND_NEW_TARGET_OFFSET);
                self.a.test_rr(Reg::R9, Reg::R9);
                let j_no_new_target = self.a.jcc_rel32(Cond::E);
                self.a.mov_ri64(Reg::R10, TAG_UNDEFINED);
                self.a.cmp_rr(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ne));
                let direct_pos = self.a.pos();
                self.a.patch_rel32(j_direct, direct_pos);
                self.a.patch_rel32(j_no_new_target, direct_pos);
                self.a.mov_rm32(Reg::Rcx, Reg::Rdx, ARENA_HDR_SHAPE);
                self.a.cmp_ri32(Reg::Rcx, target_proto_id as i32);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                // 2. Guard `target_proto_id < direct_targets_len` and `target.fn_ptr != 0`.
                self.a.mov_rm(Reg::R9, CTX, OFF_DIRECT_TARGETS_LEN);
                self.a.mov_ri64(Reg::R10, u64::from(target_proto_id));
                self.a.cmp_rr(Reg::R10, Reg::R9);
                miss.push(self.a.jcc_rel32(Cond::Ae));

                self.a.mov_rm(Reg::Rsi, CTX, OFF_DIRECT_TARGETS_PTR);
                let dt_off = (target_proto_id as usize * SIZE_DIRECT_TARGET) as i32;
                self.a.lea_rm(Reg::Rsi, Reg::Rsi, dt_off);
                self.a.mov_rm(Reg::Rdi, Reg::Rsi, OFF_DT_FN_PTR);
                self.a.test_rr(Reg::Rdi, Reg::Rdi);
                miss.push(self.a.jcc_rel32(Cond::E));

                // Baseline direct calls do not build rest arrays; take slow path.
                self.a.mov_rm32(Reg::R8, Reg::Rsi, OFF_DT_HAS_REST);
                self.a.test_rr32(Reg::R8, Reg::R8);
                miss.push(self.a.jcc_rel32(Cond::Ne));

                // An empty fuel budget takes the slow path, which reports exhaustion.
                self.a.test_rr(FUEL, FUEL);
                miss.push(self.a.jcc_rel32(Cond::E));

                // A sloppy callee boxes a primitive receiver, which only the slow path does.
                if let Some(tr) = this_reg {
                    let mut this_ok = Vec::new();
                    self.a.mov_rm32(Reg::R8, Reg::Rsi, OFF_DT_IS_STRICT);
                    self.a.test_rr32(Reg::R8, Reg::R8);
                    this_ok.push(self.a.jcc_rel32(Cond::Ne));
                    self.a.mov_rm(Reg::Rax, REGS, reg_off(tr));
                    for bits in [TAG_NULL, TAG_UNDEFINED] {
                        self.a.mov_ri64(Reg::R8, bits);
                        self.a.cmp_rr(Reg::Rax, Reg::R8);
                        this_ok.push(self.a.jcc_rel32(Cond::E));
                    }
                    self.a.shr_ri8(Reg::Rax, 32);
                    for kind in [HeapKind::Object, HeapKind::Function, HeapKind::Array] {
                        let tag = JsValue::from_handle(Handle::new(kind, 0)).to_bits() >> 32;
                        self.a.mov_ri64(Reg::R8, tag);
                        self.a.cmp_rr(Reg::Rax, Reg::R8);
                        this_ok.push(self.a.jcc_rel32(Cond::E));
                    }
                    miss.push(self.a.jmp_rel32());
                    let ok_pos = self.a.pos();
                    for j in this_ok {
                        self.a.patch_rel32(j, ok_pos);
                    }
                }

                // 3. Guard `frames.len < frames.cap`, `caller_top + reg_count <= reg_stack_cap`,
                //    and `argc <= reg_count`.
                self.a.mov_rm(Reg::R8, CTX, OFF_FRAME_STACK);
                self.a.mov_rm(Reg::R10, Reg::R8, OFF_FS_CAP);
                self.a.lea_rm(Reg::R8, Reg::R8, OFF_FS_LEN); // &frames.len
                self.a.mov_rm(Reg::R9, Reg::R8, 0); // old_jf_len
                self.a.cmp_rr(Reg::R9, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::Ae));

                self.a.mov_rm32(Reg::Rcx, Reg::Rsi, OFF_DT_REG_COUNT); // target_reg_count (zero-ext)
                self.a.cmp_ri32(Reg::Rcx, i32::from(argc));
                miss.push(self.a.jcc_rel32(Cond::B));

                self.a.mov_rm(Reg::R10, CTX, OFF_REG_TOP_PTR);
                self.a.mov_rm(Reg::R11, Reg::R10, 0); // caller_top
                self.a.mov_rr(Reg::Rax, Reg::R11);
                self.a.add_rr(Reg::Rax, Reg::Rcx); // new_top
                self.a.cmp_rr(Reg::Rax, Reg::R11);
                miss.push(self.a.jcc_rel32(Cond::B)); // wrap guard
                self.a.mov_rm(Reg::R10, CTX, OFF_REG_STACK_CAP);
                self.a.cmp_rr(Reg::Rax, Reg::R10);
                miss.push(self.a.jcc_rel32(Cond::A));

                // Fast path: all guards passed.
                // Registers currently live:
                //   Rdx = &fast_meta[callee_idx]
                //   Rsi = &direct_targets[target_proto_id]
                //   Rdi = target_fn_ptr
                //   Rcx = target_reg_count (u32 zero-ext)
                //   R8  = &frames.len
                //   R9  = old_jf_len
                //   R11 = caller_top
                //   Rax = new_top
                // Charge one fuel unit for the call (`u64::MAX` = unlimited).
                self.a.mov_ri64(Reg::R10, u64::MAX);
                self.a.cmp_rr(FUEL, Reg::R10);
                let skip_fuel = self.a.jcc_rel32(Cond::E);
                self.a.sub_ri64(FUEL, 1);
                let fuel_done = self.a.pos();
                self.a.patch_rel32(skip_fuel, fuel_done);

                self.a.sub_ri64(Reg::Rsp, 128);
                self.a.mov_mr(Reg::Rsp, 72, Reg::R8); // &frames.len
                self.a.mov_mr(Reg::Rsp, 80, Reg::R9); // old_jf_len
                self.a.mov_mr(Reg::Rsp, 96, Reg::R11); // caller_top

                // Save caller's JitContext fields.
                self.a.mov_rm32(Reg::R10, CTX, OFF_PROTO_ID);
                self.a.mov_mr(Reg::Rsp, 0, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_CONTEXT_BITS);
                self.a.mov_mr(Reg::Rsp, 8, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_REG_BASE);
                self.a.mov_mr(Reg::Rsp, 24, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_FRAME_IDX);
                self.a.mov_mr(Reg::Rsp, 32, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_REG_COUNT);
                self.a.mov_mr(Reg::Rsp, 40, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_THIS_BITS);
                self.a.mov_mr(Reg::Rsp, 48, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_GLOBAL_ICS_PTR);
                self.a.mov_mr(Reg::Rsp, 56, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_GLOBAL_ICS_LEN);
                self.a.mov_mr(Reg::Rsp, 64, Reg::R10);
                self.a.mov_rm(Reg::R10, CTX, OFF_REG_TOP_PTR);
                self.a.mov_mr(Reg::Rsp, 88, Reg::R10);
                // Update reg_top = new_top.
                self.a.mov_mr(Reg::R10, 0, Reg::Rax);
                self.a.mov_rm(Reg::R10, CTX, OFF_OSR_BUDGET);
                self.a.mov_mr(Reg::Rsp, 104, Reg::R10);

                // Compute callee_regs_ptr = reg_stack_base_ptr + caller_top * 8.
                self.a.mov_rm(Reg::R10, CTX, OFF_REG_STACK_BASE_PTR);
                self.a.mov_rr(Reg::Rax, Reg::R11);
                self.a.shl_ri8(Reg::Rax, 3);
                self.a.add_rr(Reg::R10, Reg::Rax); // callee_regs_ptr

                // Copy `argc` arguments from caller regs to callee regs.
                for i in 0..argc {
                    self.a.mov_rm(Reg::Rax, REGS, reg_off(base + i));
                    self.a.mov_mr(Reg::R10, i32::from(i) * 8, Reg::Rax);
                }

                // Fill `argc..target_reg_count` with `TAG_UNDEFINED`.
                self.a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
                self.a.mov_ri32(Reg::R11, u32::from(argc));
                self.a.lea_rm(Reg::R8, Reg::R10, i32::from(argc) * 8);
                let fill_hdr = self.a.pos();
                self.a.cmp_rr(Reg::R11, Reg::Rcx);
                let j_fill_done = self.a.jcc_rel32(Cond::Ae);
                self.a.mov_mr(Reg::R8, 0, Reg::Rax);
                self.a.add_ri64(Reg::R8, 8);
                self.a.add_ri32(Reg::R11, 1);
                let j_fill_back = self.a.jmp_rel32();
                self.a.patch_rel32(j_fill_back, fill_hdr);
                let fill_done = self.a.pos();
                self.a.patch_rel32(j_fill_done, fill_done);

                // Push a `Frame` with `FRAME_JIT` on the shared stack. Every field the
                // runtime reads is written, because stack slots are reused.
                self.a.mov_rm(Reg::R11, Reg::Rsp, 72); // &frames.len
                self.a.mov_rm(Reg::R11, Reg::R11, OFF_FS_PTR - OFF_FS_LEN); // frames.ptr
                self.a.mov_rr(Reg::R8, Reg::R9); // old_jf_len
                self.a.mov_ri32(Reg::Rax, SIZE_JIT_FRAME as u32);
                self.a.imul_rr32(Reg::R8, Reg::Rax);
                self.a.add_rr(Reg::R11, Reg::R8); // jf_entry

                self.a.mov_ri32(Reg::Rax, target_proto_id);
                self.a.mov_mr32(Reg::R11, OFF_JF_PROTO_ID, Reg::Rax);
                self.a.mov_ri32(
                    Reg::Rax,
                    u32::from(crate::vm::FRAME_JIT) | (u32::from(argc) << 16),
                );
                self.a.mov_mr32(Reg::R11, OFF_JF_FLAGS_ARGC, Reg::Rax);
                self.a.mov_ri32(Reg::Rax, 0);
                self.a.mov_mr(Reg::R11, OFF_JF_IP, Reg::Rax);
                self.a.mov_rm(Reg::Rax, Reg::Rsp, 96); // caller_top
                self.a.mov_mr(Reg::R11, OFF_JF_REG_BASE, Reg::Rax);
                self.a.mov_mr(Reg::R11, OFF_JF_REG_COUNT, Reg::Rcx);
                self.a.mov_rm(Reg::Rax, REGS, reg_off(callee));
                self.a.mov_mr(Reg::R11, OFF_JF_CALLEE, Reg::Rax);
                // `extras` is empty. `context` is the closure's captured context, read from
                // the header `word1` storage half (`0` when none). Rdx is the callee header.
                self.a.mov_ri32(Reg::Rax, u32::MAX);
                self.a.mov_mr32(Reg::R11, OFF_JF_EXTRAS_CONTEXT, Reg::Rax);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, ARENA_HDR_CONTEXT);
                self.a.test_rr32(Reg::Rax, Reg::Rax);
                let j_has_context = self.a.jcc_rel32(Cond::Ne);
                self.a.mov_ri32(Reg::Rax, u32::MAX);
                let context_ready = self.a.pos();
                self.a.patch_rel32(j_has_context, context_ready);
                self.a
                    .mov_mr32(Reg::R11, OFF_JF_EXTRAS_CONTEXT + 4, Reg::Rax);

                // Compute effective `this` for sloppy vs strict mode.
                if let Some(tr) = this_reg {
                    self.a.mov_rm(Reg::Rax, REGS, reg_off(tr));
                } else {
                    self.a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
                }
                // A bound arrow ignores the receiver. Arrows publish `is_strict`, so the
                // bound value is stored without coercion.
                self.a.mov_rm32(Reg::R8, Reg::Rdx, FN_STATE_OFFSET);
                self.a.mov_ri32(Reg::R9, FN_STATE_BOUND_THIS);
                self.a.and_rr32(Reg::R8, Reg::R9);
                let j_unbound = self.a.jcc_rel32(Cond::E);
                self.a.mov_rm(Reg::Rax, Reg::Rdx, FN_BOUND_THIS_OFFSET);
                let receiver_ready = self.a.pos();
                self.a.patch_rel32(j_unbound, receiver_ready);
                self.a.mov_rm32(Reg::R8, Reg::Rsi, OFF_DT_IS_STRICT);
                self.a.test_rr32(Reg::R8, Reg::R8);
                let j_this_ready_strict = self.a.jcc_rel32(Cond::Ne);
                self.a.mov_ri64(Reg::R8, TAG_NULL);
                self.a.cmp_rr(Reg::Rax, Reg::R8);
                let j_is_nullish = self.a.jcc_rel32(Cond::E);
                self.a.mov_ri64(Reg::R8, TAG_UNDEFINED);
                self.a.cmp_rr(Reg::Rax, Reg::R8);
                let j_this_ready_non_null = self.a.jcc_rel32(Cond::Ne);
                let nullish_pos = self.a.pos();
                self.a.patch_rel32(j_is_nullish, nullish_pos);
                self.a.mov_rm(Reg::R8, CTX, OFF_GLOBAL_THIS_BITS);
                self.a.mov_ri64(Reg::R9, TAG_UNDEFINED);
                self.a.cmp_rr(Reg::R8, Reg::R9);
                let j_this_ready_gt_undef = self.a.jcc_rel32(Cond::E);
                self.a.mov_rr(Reg::Rax, Reg::R8);
                let this_ready = self.a.pos();
                self.a.patch_rel32(j_this_ready_strict, this_ready);
                self.a.patch_rel32(j_this_ready_non_null, this_ready);
                self.a.patch_rel32(j_this_ready_gt_undef, this_ready);
                self.a.mov_mr(Reg::R11, OFF_JF_THIS_VAL, Reg::Rax);
                self.a.mov_mr(CTX, OFF_THIS_BITS, Reg::Rax);

                // Bump frames.len = old_jf_len + 1.
                self.a.mov_rm(Reg::R8, Reg::Rsp, 72); // &frames.len
                self.a.mov_rm(Reg::R9, Reg::Rsp, 80); // old_jf_len
                self.a.add_ri64(Reg::R9, 1);
                self.a.mov_mr(Reg::R8, 0, Reg::R9);

                // Populate callee's dynamic JitContext fields.
                // Direct-called callees run on a `FRAME_JIT` record. `frame_idx` MUST be
                // `usize::MAX` so callee trampolines treat it as a shadow context.
                self.a.mov_ri64(Reg::Rax, u64::MAX);
                self.a.mov_mr(CTX, OFF_FRAME_IDX, Reg::Rax);
                self.a.mov_mr(CTX, OFF_OSR_BUDGET, Reg::Rax);
                self.a.mov_ri32(Reg::Rax, target_proto_id);
                self.a.mov_mr32(CTX, OFF_PROTO_ID, Reg::Rax);
                self.a.mov_rm32(Reg::Rax, Reg::Rdx, ARENA_HDR_CONTEXT);
                self.a.test_rr32(Reg::Rax, Reg::Rax);
                let j_no_context = self.a.jcc_rel32(Cond::E);
                self.a.mov_ri64(
                    Reg::R8,
                    JsValue::from_handle(Handle::new(HeapKind::Context, 0)).to_bits(),
                );
                self.a.or_rr(Reg::Rax, Reg::R8);
                let context_bits_ready = self.a.pos();
                self.a.patch_rel32(j_no_context, context_bits_ready);
                self.a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::Rax);
                self.a.mov_rm(Reg::Rax, Reg::Rsp, 96); // caller_top
                self.a.mov_mr(CTX, OFF_REG_BASE, Reg::Rax);
                self.a.mov_mr(CTX, OFF_REGS_PTR, Reg::R10);
                self.a.mov_mr(CTX, OFF_REG_COUNT, Reg::Rcx);
                self.a.mov_rm(Reg::Rax, Reg::Rsi, OFF_DT_GLOBAL_ICS_PTR);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::Rax);
                self.a.mov_rm(Reg::Rax, Reg::Rsi, OFF_DT_GLOBAL_ICS_LEN);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::Rax);
                self.a.mov_mr(CTX, OFF_FUEL, FUEL);
                self.a.mov_ri32(Reg::Rax, 0);
                self.a.mov_mr32(CTX, OFF_HAS_ERROR, Reg::Rax);
                self.a.mov_mr32(CTX, OFF_RESUME_PC, Reg::Rax);
                self.a.mov_ri64(Reg::Rax, TAG_UNDEFINED);
                self.a.mov_mr(CTX, OFF_OUT_BITS, Reg::Rax);

                // Call target_fn_ptr(ctx, 0).
                self.a.mov_rr(Reg::Rax, Reg::Rdi);
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_ri32(Reg::Rsi, 0);
                self.a.call_r(Reg::Rax);

                // Check status BEFORE overwriting child fields on `CTX`.
                self.a.cmp_ri32(Reg::Rax, JIT_STATUS_OK_UNDEF);
                let j_non_ok = self.a.jcc_rel32(Cond::A);

                // Fast path: release any pooled FrameExtras attached by a `try` callee,
                // then restore frames.len, reg_top, and caller JitContext fields.
                self.a.mov_rm(Reg::R8, Reg::Rsp, 72);
                self.a.mov_rm(Reg::R9, Reg::Rsp, 80);
                self.a.mov_rm(Reg::R11, Reg::R8, OFF_FS_PTR - OFF_FS_LEN);
                self.a.mov_rr(Reg::R10, Reg::R9);
                self.a.mov_ri32(Reg::Rax, SIZE_JIT_FRAME as u32);
                self.a.imul_rr32(Reg::R10, Reg::Rax);
                self.a.add_rr(Reg::R11, Reg::R10);
                self.a.mov_rm32(Reg::R10, Reg::R11, OFF_JF_EXTRAS);
                self.a.cmp_ri32(Reg::R10, -1);
                let j_no_extras = self.a.jcc_rel32(Cond::E);
                self.a.mov_rr(Reg::Rdi, CTX);
                self.a.mov_rr(Reg::Rsi, Reg::R9);
                self.a.mov_rm(Reg::R10, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::R10, Reg::R10, OFF_RELEASE_FRAME_EXTRAS);
                self.a.call_r(Reg::R10);
                self.a.mov_rm(Reg::R8, Reg::Rsp, 72);
                self.a.mov_rm(Reg::R9, Reg::Rsp, 80);
                let no_extras_pos = self.a.pos();
                self.a.patch_rel32(j_no_extras, no_extras_pos);
                self.a.mov_mr(Reg::R8, 0, Reg::R9);
                self.a.mov_rm(Reg::R8, Reg::Rsp, 88);
                self.a.mov_rm(Reg::R9, Reg::Rsp, 96);
                self.a.mov_mr(Reg::R8, 0, Reg::R9);

                self.a.mov_rm(Reg::R10, Reg::Rsp, 0);
                self.a.mov_mr32(CTX, OFF_PROTO_ID, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 8);
                self.a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 24); // caller reg_base
                self.a.mov_mr(CTX, OFF_REG_BASE, Reg::R10);
                // Recompute caller's `regs_ptr = reg_stack_base_ptr + reg_base * 8`
                // in case the callee reallocated `vm.reg_stack`.
                self.a.shl_ri8(Reg::R10, 3);
                self.a.mov_rm(Reg::R11, CTX, OFF_REG_STACK_BASE_PTR);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_mr(CTX, OFF_REGS_PTR, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 32);
                self.a.mov_mr(CTX, OFF_FRAME_IDX, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 40);
                self.a.mov_mr(CTX, OFF_REG_COUNT, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 48);
                self.a.mov_mr(CTX, OFF_THIS_BITS, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 56);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 64);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 104);
                self.a.mov_mr(CTX, OFF_OSR_BUDGET, Reg::R10);
                self.a.add_ri64(Reg::Rsp, 128);

                reload_cached_ptrs(&mut self.a);
                self.a.mov_rm(Reg::Rax, CTX, OFF_OUT_BITS);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);
                let j_ok_done = self.a.jmp_rel32();

                // Slow path: child returned non-OK (bailout / error / fuel exhausted).
                // Keep `frames.len` and `reg_top` elevated while `jit_resume_child_in_place`
                // finishes the child, so `resume_direct_child_bailout` finds the child's
                // `FRAME_JIT` record (including its captured context) on top of the stack.
                let non_ok_pos = self.a.pos();
                self.a.patch_rel32(j_non_ok, non_ok_pos);

                // Save child status + callee identity in SysV arg regs before restoring caller CTX.
                self.a.mov_rr(Reg::Rsi, Reg::Rax);
                self.a.mov_rm32(Reg::Rdx, CTX, OFF_PROTO_ID);
                self.a.mov_rm(Reg::Rcx, CTX, OFF_REG_BASE);
                self.a.mov_rm32(Reg::R8, CTX, OFF_REG_COUNT);
                self.a.mov_rm(Reg::R9, CTX, OFF_THIS_BITS);
                self.a.mov_rr(Reg::Rdi, CTX);

                // Restore caller JitContext fields using R10/R11 only.
                self.a.mov_rm(Reg::R10, Reg::Rsp, 0);
                self.a.mov_mr32(CTX, OFF_PROTO_ID, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 8);
                self.a.mov_mr(CTX, OFF_CONTEXT_BITS, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 24);
                self.a.mov_mr(CTX, OFF_REG_BASE, Reg::R10);
                self.a.shl_ri8(Reg::R10, 3);
                self.a.mov_rm(Reg::R11, CTX, OFF_REG_STACK_BASE_PTR);
                self.a.add_rr(Reg::R10, Reg::R11);
                self.a.mov_mr(CTX, OFF_REGS_PTR, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 32);
                self.a.mov_mr(CTX, OFF_FRAME_IDX, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 40);
                self.a.mov_mr(CTX, OFF_REG_COUNT, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 48);
                self.a.mov_mr(CTX, OFF_THIS_BITS, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 56);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_PTR, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 64);
                self.a.mov_mr(CTX, OFF_GLOBAL_ICS_LEN, Reg::R10);
                self.a.mov_rm(Reg::R10, Reg::Rsp, 104);
                self.a.mov_mr(CTX, OFF_OSR_BUDGET, Reg::R10);

                // Call jit_resume_child_in_place(ctx, status, child_proto_id, child_reg_base,
                //                                child_reg_count, child_this_bits).
                self.a.mov_rm(Reg::R10, CTX, OFF_HELPERS);
                self.a.mov_rm(Reg::R10, Reg::R10, OFF_RESUME_CHILD_IN_PLACE);
                self.a.call_r(Reg::R10);

                // Restore caller frames.len and reg_top now that child bailout has completed.
                self.a.mov_rm(Reg::R8, Reg::Rsp, 72);
                self.a.mov_rm(Reg::R9, Reg::Rsp, 80);
                self.a.mov_mr(Reg::R8, 0, Reg::R9);
                self.a.mov_rm(Reg::R8, Reg::Rsp, 88);
                self.a.mov_rm(Reg::R9, Reg::Rsp, 96);
                self.a.mov_mr(Reg::R8, 0, Reg::R9);
                self.a.add_ri64(Reg::Rsp, 128);

                reload_cached_ptrs(&mut self.a);
                self.emit_check_has_error(pc);
                self.a.mov_mr(REGS, reg_off(dst), Reg::Rax);

                let ok_done_pos = self.a.pos();
                self.a.patch_rel32(j_ok_done, ok_done_pos);
                j_after_fast_host = Some(self.a.jmp_rel32());
            }

            let generic_pos = self.a.pos();
            for jm in miss {
                self.a.patch_rel32(jm, generic_pos);
            }
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            if let Some(tr) = this_reg {
                self.a.mov_rm(Reg::Rdx, REGS, reg_off(tr));
            } else {
                self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            }
            self.a.mov_rm(Reg::Rsi, REGS, reg_off(callee));
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.lea_rm(Reg::Rcx, Reg::Rsp, 0);
            self.a.mov_ri32(Reg::R8, u32::from(argc));
            self.a.mov_ri32(Reg::R9, u32::from(call_ic_idx));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_CALL);
            self.a.call_r(Reg::Rax);

            let after_pos = self.a.pos();
            if let Some(ja) = j_after_host {
                self.a.patch_rel32(ja, after_pos);
            }
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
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

        /// Checks `(reg & TAG_MASK) == TAG_INT`; jumps to returned patch offset if not.
        fn emit_guard_smi(&mut self, val: Reg, scratch: Reg, mask_reg: Reg) -> usize {
            // R10 holds the expected tag, so a clash would make the guard always pass.
            debug_assert!(![val, scratch, mask_reg].contains(&Reg::R10));
            self.a.mov_rr(scratch, val);
            self.a.and_rr(scratch, mask_reg);
            self.a.mov_ri64(Reg::R10, TAG_INT);
            self.a.cmp_rr(scratch, Reg::R10);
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

        fn emit_smi_binary_f64(
            &mut self,
            pc: u32,
            dst: u16,
            a_reg: u16,
            b_reg: u16,
            emit_smi: impl FnOnce(&mut X64Asm) -> Option<usize>,
            emit_f64: impl FnOnce(&mut X64Asm),
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            let ovf = emit_smi(&mut self.a);
            self.emit_store_smi_rax(dst);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            self.a.patch_rel32(s2, f64_pos);
            if let Some(o) = ovf {
                let j_have_regs = self.a.jmp_rel32();
                let ovf_pos = self.a.pos();
                self.a.patch_rel32(o, ovf_pos);
                self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
                self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
                let have_pos = self.a.pos();
                self.a.patch_rel32(j_have_regs, have_pos);
            }
            let mut f64_miss = Vec::new();
            self.emit_unbox_reg_xmm(Reg::Rax, Xmm::Xmm0, &mut f64_miss);
            self.emit_unbox_reg_xmm(Reg::Rcx, Xmm::Xmm1, &mut f64_miss);
            emit_f64(&mut self.a);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            f64_cond: Cond,
        ) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(a_reg));
            self.a.mov_rm(Reg::Rcx, REGS, reg_off(b_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            let s1 = self.emit_guard_smi(Reg::Rax, Reg::Rdx, Reg::R9);
            let s2 = self.emit_guard_smi(Reg::Rcx, Reg::Rdx, Reg::R9);
            self.a.cmp_rr32(Reg::Rax, Reg::Rcx);
            self.emit_store_bool(dst, smi_cond);
            let j_done = self.a.jmp_rel32();

            let f64_pos = self.a.pos();
            self.a.patch_rel32(s1, f64_pos);
            self.a.patch_rel32(s2, f64_pos);
            let mut f64_miss = Vec::new();
            self.emit_load_number_xmm(a_reg, Xmm::Xmm0, &mut f64_miss);
            self.emit_load_number_xmm(b_reg, Xmm::Xmm1, &mut f64_miss);
            self.a.ucomisd(Xmm::Xmm0, Xmm::Xmm1);
            let j_nan = self.a.jcc_rel32(Cond::P);
            self.emit_store_bool(dst, f64_cond);
            let j_f64_done = self.a.jmp_rel32();

            let nan_pos = self.a.pos();
            self.a.patch_rel32(j_nan, nan_pos);
            self.emit_load_bits(dst, TAG_BOOL);
            let j_nan_done = self.a.jmp_rel32();

            let slow_pos = self.a.pos();
            for p in f64_miss {
                self.a.patch_rel32(p, slow_pos);
            }
            self.emit_single_op(pc);

            let done_pos = self.a.pos();
            self.a.patch_rel32(j_done, done_pos);
            self.a.patch_rel32(j_f64_done, done_pos);
            self.a.patch_rel32(j_nan_done, done_pos);
        }

        fn emit_branch_truthy(&mut self, cond_reg: u16, target: u32, jump_if_true: bool) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(cond_reg));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
            self.a.mov_rr(Reg::Rcx, Reg::Rax);
            self.a.and_rr(Reg::Rcx, Reg::R9);

            // Fast path: TAG_INT (non-zero is truthy).
            self.a.mov_ri64(Reg::Rdx, TAG_INT);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_int = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_int = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_int, target));
            let done_int = self.a.jmp_rel32();

            let pos_not_int = self.a.pos();
            self.a.patch_rel32(not_int, pos_not_int);
            // Fast path: TAG_BOOL (1 is truthy, 0 is falsy).
            self.a.mov_ri64(Reg::Rdx, TAG_BOOL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let not_bool = self.a.jcc_rel32(Cond::Ne);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_bool = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_bool, target));
            let done_bool = self.a.jmp_rel32();

            let pos_not_bool = self.a.pos();
            self.a.patch_rel32(not_bool, pos_not_bool);
            // Fast path: TAG_NULL and TAG_UNDEFINED are always falsy.
            self.a.mov_ri64(Reg::Rdx, TAG_NULL);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_null = self.a.jcc_rel32(Cond::E);
            self.a.mov_ri64(Reg::Rdx, TAG_UNDEFINED);
            self.a.cmp_rr(Reg::Rcx, Reg::Rdx);
            let is_undef = self.a.jcc_rel32(Cond::E);

            // Slow path: call helpers.is_truthy(ctx, val).
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rsi, Reg::Rax);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_IS_TRUTHY);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.a.test_rr32(Reg::Rax, Reg::Rax);
            let j_slow = self
                .a
                .jcc_rel32(if jump_if_true { Cond::Ne } else { Cond::E });
            self.pc_patches.push((j_slow, target));
            let done_slow = self.a.jmp_rel32();

            let nullish_pos = self.a.pos();
            self.a.patch_rel32(is_null, nullish_pos);
            self.a.patch_rel32(is_undef, nullish_pos);
            if !jump_if_true {
                let j_null = self.a.jmp_rel32();
                self.pc_patches.push((j_null, target));
            }

            let done_pos = self.a.pos();
            self.a.patch_rel32(done_int, done_pos);
            self.a.patch_rel32(done_bool, done_pos);
            self.a.patch_rel32(done_slow, done_pos);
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
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_NEW_OBJECT);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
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
            self.a.mov_mr(CTX, OFF_FUEL, FUEL);
            self.a.mov_rr(Reg::Rdi, CTX);
            self.a.mov_rr(Reg::Rsi, Reg::Rsp);
            self.a.mov_ri32(Reg::Rdx, u32::from(count));
            self.a.mov_rm(Reg::Rax, CTX, OFF_HELPERS);
            self.a.mov_rm(Reg::Rax, Reg::Rax, OFF_NEW_ARRAY);
            self.a.call_r(Reg::Rax);
            reload_cached_ptrs(&mut self.a);
            self.emit_check_has_error(pc);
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

        fn emit_not(&mut self, pc: u32, dst: u16, src: u16) {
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

            self.emit_single_op(pc);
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

        fn emit_neg(&mut self, pc: u32, dst: u16, src: u16) {
            self.a.mov_rm(Reg::Rax, REGS, reg_off(src));
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
            self.a.mov_ri64(Reg::R9, TAG_MASK);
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
                        e.emit_load_const_str(pc, dst, idx)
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
                    let j = e.a.jmp_rel32();
                    e.pc_patches.push((j, target));
                }
                OpCode::JumpIfFalse { cond, target } => {
                    e.emit_branch_truthy(cond, target, false);
                }
                OpCode::JumpIfTrue { cond, target } => {
                    e.emit_branch_truthy(cond, target, true);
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
                OpCode::StrictEq { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, false),
                OpCode::StrictNe { dst, a, b } => e.emit_strict_eq(pc, dst, a, b, true),
                OpCode::Not { dst, src } => e.emit_not(pc, dst, src),
                OpCode::Neg { dst, src } => e.emit_neg(pc, dst, src),
                OpCode::NewObject { dst } => e.emit_new_object(pc, dst),
                OpCode::NewArray { dst, start, count } => e.emit_new_array(pc, dst, start, count),
                OpCode::Typeof { dst, src } => e.emit_typeof(pc, dst, src),
                _ => {
                    slow_ops += 1;
                    e.emit_single_op(pc);
                }
            }
        }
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

        e.emit_exit_stubs();
        CompiledNativeFn::from_bytes_checked(
            &e.a.code,
            usize::from(proto.param_count),
            boxed_regs,
            arena,
        )
        .map(|f| {
            f.with_embedded_proto_ids(e.embedded_proto_ids)
                .with_validity_cells(e.validity_cells)
        })
    }
}
