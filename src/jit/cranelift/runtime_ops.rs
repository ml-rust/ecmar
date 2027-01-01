//! Lowering for allocation, private members and the typed runtime helpers.
//!
//! Every helper call that can collect goes through [`call_helper`]: live
//! registers are flushed to the frame (the GC root set), scalar-replaced values
//! are rooted, fuel is handed over and back, and a pending error leaves the
//! function or replays the window. Inline fast paths cannot collect and flush
//! nothing.

use std::mem::offset_of;

use cranelift_codegen::ir::{
    Block, BlockArg, InstBuilder, MemFlagsData, SigRef, StackSlotData, StackSlotKind, Value,
    condcodes::IntCC, types,
};
use cranelift_frontend::FunctionBuilder;

use super::{
    ARRAY_HANDLE_PREFIX, FUNCTION_HANDLE_PREFIX, FastIterSlot, INLINE_PROP_SLOTS, IrState,
    MAP_HANDLE_PREFIX, OBJECT_HANDLE_PREFIX, SET_HANDLE_PREFIX, STRING_HANDLE_PREFIX, TAG_BOOL,
    TAG_EMPTY, TAG_INT, TAG_PREFIX_MASK, TAG_UNDEFINED, emit_arena_kind_hdr, emit_arena_object_hdr,
    emit_arena_slot_addr, emit_arena_write_barrier, emit_array_tag_and_data_ptr,
    emit_cond_branch_with_loop_edges, emit_direct_call_sequence,
};
use crate::bytecode::OpCode;
use crate::gc::header::{CellFlags, CellState, encode_word0};
use crate::gc::size_class::SizeClass;
use crate::heap::{
    ARRAY_FLAG_INLINE, FAST_ARRAY_ITER_SLOTS, FAST_META_INLINE_ARRAY, FAST_META_SLOW,
    FN_CELL_WORDS, FN_FLAG_DIRECT, FN_STATE_HAS_EVAL_ID, FN_STATE_LAZY_PROTO, FN_STATE_OFFSET,
    FN_STATE_REALM_SHIFT, FastArrayIter, inline_array_cell_words,
};
use crate::jit::ir::{ObjectLiteralInitAction, VirtualAllocKind};
use crate::jit::runtime::{
    FAST_ITER_ARRAY, FAST_ITER_MAP, FAST_ITER_SET, ITER_STEP_DONE, ITER_STEP_OBJECT, JitAllocState,
    JitContext, JitHelpers, SPREAD_CALL, SPREAD_DIRECT_EVAL, SPREAD_NEW,
};
use crate::value::HeapKind;
use crate::vm::{RuntimeOp, Vm};

/// Values of scalar-replaced objects live across `pc`. They exist only in SSA
/// values or the literal slot, so the GC cannot see them.
fn window_values(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
) -> Option<Vec<Value>> {
    let at = pc as usize;
    let mut out = Vec::new();
    for alloc in &state.virtual_allocs.allocs {
        if alloc.alloc_pc < at && at <= alloc.last_use_pc {
            let count = match alloc.kind {
                VirtualAllocKind::Object { key_count, .. } => key_count,
                VirtualAllocKind::Array { count, .. } => count,
            };
            for k in 0..usize::from(count) {
                let var = *state
                    .virtual_slot_vars
                    .get(usize::from(alloc.slot_base) + k)?;
                out.push(builder.use_var(var));
            }
        }
    }
    let literal = &state.object_literal_inits;
    if let Some(start) = literal.deopt_rewind_pc.get(at).copied().flatten() {
        let ptr = builder
            .ins()
            .stack_addr(state.ptr_ty, state.lit_vals_slot?, 0);
        for p in start as usize..at {
            if let Some(Some(ObjectLiteralInitAction::CaptureSlot { slot_idx, .. })) =
                literal.action_at.get(p)
            {
                let off = i32::from(*slot_idx) * 8;
                out.push(
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), ptr, off),
                );
            }
        }
    }
    Some(out)
}

/// The one call sequence for every helper that can collect or run user code.
///
/// Flushes live registers, hands over fuel and checks for an error. Inside a
/// scalar-replacement window it also roots the window values for the duration
/// of the call, and turns an error into a replay of the window.
pub(super) fn call_helper(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    helper: usize,
    sig: SigRef,
    args: &[Value],
) -> Option<Value> {
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    state.store_resume_pc_imm(builder, pc);
    let mark = if state.current_deopt_rewind_pc.get().is_some() {
        let vals = window_values(builder, state, pc)?;
        let ptr = if vals.is_empty() {
            builder.ins().iconst(state.ptr_ty, 0)
        } else {
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                (vals.len() * 8) as u32,
                3,
            ));
            let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
            for (i, &v) in vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), v, ptr, (i * 8) as i32);
            }
            ptr
        };
        let count = imm32(builder, vals.len() as u32);
        let enter = state.load_helper_fn(builder, offset_of!(JitHelpers, window_enter));
        let inst = builder.ins().call_indirect(
            state.sigs.window_enter,
            enter,
            &[state.ctx_ptr, ptr, count],
        );
        Some(builder.inst_results(inst).first().copied()?)
    } else {
        None
    };
    let fn_ptr = state.load_helper_fn(builder, helper);
    let inst = builder.ins().call_indirect(sig, fn_ptr, args);
    let res = builder.inst_results(inst).first().copied()?;
    state.reload_fuel(builder);
    if let Some(mark) = mark {
        let exit = state.load_helper_fn(builder, offset_of!(JitHelpers, window_exit));
        let inst =
            builder
                .ins()
                .call_indirect(state.sigs.window_exit, exit, &[state.ctx_ptr, mark]);
        let failed = builder.inst_results(inst).first().copied()?;
        let replay = builder.create_block();
        let ok = builder.create_block();
        builder.ins().brif(failed, replay, &[], ok, &[]);
        builder.switch_to_block(replay);
        state.jump_deopt(builder, pc);
        builder.switch_to_block(ok);
    } else {
        state.check_helper_error_flushed(builder, pc + 1);
    }
    // Empties cached typed-array views on this edge: user code can detach or
    // resize their buffers.
    state.reload_fast_meta(builder);
    Some(res)
}

/// Inside a scalar-replacement window, deopts before a coercion can run user
/// code. A replay of the window then stays unobservable.
pub(super) fn guard_window_operands(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    operands: &[Value],
) {
    if state.current_deopt_rewind_pc.get().is_none() {
        return;
    }
    for &v in operands {
        let is_handle = state.is_handle(builder, v);
        let kind = state.handle_kind(builder, v);
        let mut object = is_handle;
        for primitive in [HeapKind::String, HeapKind::Symbol, HeapKind::BigInt] {
            let other = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, kind, primitive as i64);
            object = builder.ins().band(object, other);
        }
        let deopt = builder.create_block();
        builder.set_cold_block(deopt);
        let ok = builder.create_block();
        builder.ins().brif(object, deopt, &[], ok, &[]);
        builder.switch_to_block(deopt);
        state.jump_deopt(builder, pc);
        builder.switch_to_block(ok);
    }
}

/// Lowers `OpCode::PushTry` and `OpCode::PopTry` on a frame that owns a record.
pub(super) fn emit_try_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    op: OpCode,
) -> Option<bool> {
    if state.omit_try_ops {
        return Some(false);
    }
    if let OpCode::PushTry {
        catch_target,
        catch_reg,
        finally_target,
    } = op
    {
        let catch_v = imm32(builder, catch_target);
        let reg_v = imm32(builder, u32::from(catch_reg));
        let finally_v = imm32(builder, finally_target);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, push_try));
        builder.ins().call_indirect(
            state.sigs.push_try,
            fn_ptr,
            &[state.ctx_ptr, catch_v, reg_v, finally_v],
        );
    } else {
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, pop_try));
        builder
            .ins()
            .call_indirect(state.sigs.pop_try, fn_ptr, &[state.ctx_ptr]);
    }
    Some(false)
}

/// Lowers the four spread calls.
#[allow(clippy::too_many_arguments)]
fn emit_call_spread(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    kind: u32,
    dst: u16,
    callee: u16,
    this_reg: Option<u16>,
    args_arr: u16,
) -> Option<bool> {
    let callee_v = state.read_reg(builder, callee, pc)?;
    let this_v = match this_reg {
        Some(r) => state.read_reg(builder, r, pc)?,
        None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
    };
    let args_v = state.read_reg(builder, args_arr, pc)?;
    if kind == SPREAD_CALL {
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let (slot_ptr, len_i32) =
            super::emit_load_dense_array_args(builder, state, args_v, true, slow_blk);
        super::emit_direct_call_sequence_ext(
            builder,
            state,
            pc,
            callee_v,
            this_v,
            &[],
            Some((slot_ptr, len_i32)),
            None,
            false,
            false,
            false,
            slow_blk,
            done_blk,
        )?;

        builder.switch_to_block(slow_blk);
        let kind_v = imm32(builder, kind);
        let pc_v = imm32(builder, pc);
        let slow_res = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, call_spread),
            state.sigs.call_spread,
            &[state.ctx_ptr, kind_v, callee_v, this_v, args_v, pc_v],
        )?;
        builder.def_var(state.tmp_i64, slow_res);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let final_res = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_res, pc + 1)?;
        return Some(false);
    }
    let kind_v = imm32(builder, kind);
    let pc_v = imm32(builder, pc);
    let res = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, call_spread),
        state.sigs.call_spread,
        &[state.ctx_ptr, kind_v, callee_v, this_v, args_v, pc_v],
    )?;
    state.write_reg(builder, dst, res, pc + 1)?;
    Some(false)
}

fn imm32(builder: &mut FunctionBuilder<'_>, v: u32) -> Value {
    builder.ins().iconst(types::I32, i64::from(v))
}

fn load_ctx_word(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    ty: types::Type,
    offset: usize,
) -> Value {
    builder
        .ins()
        .load(ty, MemFlagsData::trusted(), state.ctx_ptr, offset as i32)
}

/// Emits a bump allocation of a plain extensible object inheriting from
/// `Object.prototype`, with `vals` as its inline slots.
///
/// Branches to `slow` when the runtime helper must run: exhausted window,
/// collection or budget due, or GC stress. Returns the boxed handle.
fn emit_inline_object(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    shape: u32,
    vals: &[Value],
    slow: Block,
) -> Option<Value> {
    emit_inline_object_with_proto(builder, state, shape, None, vals, slow)
}

/// Emits a bump allocation of a plain extensible object with an explicit
/// prototype word (`proto_override`) or `Object.prototype` when `None`.
fn emit_inline_object_with_proto(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    shape: u32,
    proto_override: Option<Value>,
    vals: &[Value],
    slow: Block,
) -> Option<Value> {
    let class = SizeClass::for_words(crate::heap::OBJ_CELL_WORDS)?;
    let words = class.words();
    let bytes = i64::from(words) * 8;
    let flags = MemFlagsData::trusted();
    let base = offset_of!(JitContext, alloc);
    let ptr_ty = state.ptr_ty;

    let cursors = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, cursors),
    );
    let enabled = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
    let ready = builder.create_block();
    builder.ins().brif(enabled, ready, &[], slow, &[]);
    builder.switch_to_block(ready);

    let window_off = i32::from(class.index()) * 8;
    let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
    let end = builder
        .ins()
        .load(types::I32, flags, cursors, window_off + 4);
    let room = builder.ins().isub(end, cursor);
    let room_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, room, i64::from(words));

    let allocated_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, allocated_since_gc),
    );
    let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
    let nursery = load_ctx_word(
        builder,
        state,
        types::I64,
        base + offset_of!(JitAllocState, nursery_budget),
    );
    let nursery_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, allocated, nursery);

    let live_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, live_bytes),
    );
    let live = builder.ins().load(types::I64, flags, live_ptr, 0);
    let side_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, side_bytes),
    );
    let side = builder.ins().load(types::I64, flags, side_ptr, 0);
    let trigger_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, next_full_trigger),
    );
    let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
    let total = builder.ins().iadd(live, side);
    let total = builder.ins().iadd_imm_s(total, bytes);
    let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

    let proto = match proto_override {
        Some(p) => p,
        None => load_ctx_word(
            builder,
            state,
            types::I64,
            base + offset_of!(JitAllocState, object_proto),
        ),
    };
    let proto_ok = if proto_override.is_some() {
        None
    } else {
        Some(builder.ins().icmp_imm_s(IntCC::NotEqual, proto, 0))
    };
    let stress_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, gc_stress),
    );
    let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
    let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

    let ok = builder.ins().band(room_ok, nursery_ok);
    let ok = builder.ins().band(ok, budget_ok);
    let ok = match proto_ok {
        Some(p_ok) => builder.ins().band(ok, p_ok),
        None => ok,
    };
    let ok = builder.ins().band(ok, stress_off);
    let fast = builder.create_block();
    builder.ins().brif(ok, fast, &[], slow, &[]);
    builder.switch_to_block(fast);

    let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
    builder.ins().store(flags, next, cursors, window_off);
    let live_next = builder.ins().iadd_imm_s(live, bytes);
    builder.ins().store(flags, live_next, live_ptr, 0);
    let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
    builder.ins().store(flags, allocated_next, allocated_ptr, 0);

    let cell = builder.ins().uextend(types::I64, cursor);
    let byte_off = builder.ins().ishl_imm_s(cell, 3);
    let hdr = builder.ins().iadd(state.arena_base, byte_off);
    let word0 = encode_word0(
        shape,
        HeapKind::Object as u8,
        CellState::New,
        class.index(),
        CellFlags::EXTENSIBLE,
    );
    let word0 = builder.ins().iconst(types::I64, word0 as i64);
    builder.ins().store(flags, word0, hdr, 0);
    // Word 1 holds the proto in the low half and no out-of-line storage.
    builder.ins().store(flags, proto, hdr, 8);
    let zero = builder.ins().iconst(types::I64, 0);
    let slot_len = builder.ins().iconst(types::I64, vals.len() as i64);
    for i in 0..(words as usize - 2) {
        let word = if let Some(&v) = vals.get(i) {
            v
        } else if i == INLINE_PROP_SLOTS {
            slot_len
        } else {
            zero
        };
        builder.ins().store(flags, word, hdr, (16 + i * 8) as i32);
    }

    let tag = builder
        .ins()
        .iconst(types::I64, ((OBJECT_HANDLE_PREFIX as u64) << 32) as i64);
    Some(builder.ins().bor(tag, cell))
}

/// Lowers `OpCode::MakeClosure` with an inline nursery bump allocation for
/// non-async, non-generator closures that do not capture lexical `this`/`new.target`
/// and whose enclosing frame has no attached extras (no `with` stack).
pub(super) fn emit_make_closure(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    child_id: u32,
) -> Option<bool> {
    let can_inline = (state.lookup_callee)(child_id).and_then(|child| {
        let p = child.proto;
        if !p.is_async && !p.is_generator && !(p.is_arrow && p.observes_lexical_this) {
            Some(!p.is_arrow)
        } else {
            None
        }
    });

    if let Some(has_lazy_proto) = can_inline
        && let Some(class) = SizeClass::for_words(FN_CELL_WORDS)
    {
        let words = class.words();
        let bytes = i64::from(words) * 8;
        let flags = MemFlagsData::trusted();
        let base = offset_of!(JitContext, alloc);
        let ptr_ty = state.ptr_ty;

        let slow = builder.create_block();
        builder.set_cold_block(slow);
        let done = builder.create_block();
        let ready = builder.create_block();
        let ctx_ok_blk = builder.create_block();
        let eval_id_ok_blk = builder.create_block();
        let fast = builder.create_block();

        let cursors = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, cursors),
        );
        let frame_stack =
            load_ctx_word(builder, state, ptr_ty, offset_of!(JitContext, frame_stack));
        let cursors_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
        let fs_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, frame_stack, 0);
        let realm_idx = load_ctx_word(
            builder,
            state,
            types::I32,
            offset_of!(JitContext, realm_index),
        );
        let is_root_realm = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
        let enabled = builder.ins().band(cursors_ok, fs_ok);
        let enabled = builder.ins().band(enabled, is_root_realm);
        builder.ins().brif(enabled, ready, &[], slow, &[]);

        builder.switch_to_block(ready);
        let frame_idx_v = load_ctx_word(builder, state, ptr_ty, offset_of!(JitContext, frame_idx));
        let is_shadow = builder.ins().icmp_imm_s(IntCC::Equal, frame_idx_v, -1);
        let jf_len = builder.ins().load(
            ptr_ty,
            flags,
            frame_stack,
            offset_of!(crate::vm::FrameStackRaw, len) as i32,
        );
        let top_idx = builder.ins().iadd_imm_s(jf_len, -1);
        let active_idx = builder.ins().select(is_shadow, top_idx, frame_idx_v);
        let jf_ptr = builder.ins().load(
            ptr_ty,
            flags,
            frame_stack,
            offset_of!(crate::vm::FrameStackRaw, ptr) as i32,
        );
        let jf_stride = builder.ins().iconst(
            ptr_ty,
            std::mem::size_of::<crate::jit::runtime::JitFrame>() as i64,
        );
        let jf_off = builder.ins().imul(active_idx, jf_stride);
        let jf_entry = builder.ins().iadd(jf_ptr, jf_off);
        let extras = builder.ins().load(
            types::I32,
            flags,
            jf_entry,
            offset_of!(crate::jit::runtime::JitFrame, extras) as i32,
        );
        let no_extras =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, extras, i64::from(crate::vm::NO_EXTRAS));
        builder.ins().brif(no_extras, ctx_ok_blk, &[], slow, &[]);

        builder.switch_to_block(ctx_ok_blk);
        let callee_v = builder.ins().load(
            types::I64,
            flags,
            jf_entry,
            offset_of!(crate::jit::runtime::JitFrame, callee) as i32,
        );
        let (_callee_cell, callee_hdr) = emit_arena_kind_hdr(
            builder,
            state,
            callee_v,
            FUNCTION_HANDLE_PREFIX,
            eval_id_ok_blk,
        );
        let callee_state = builder
            .ins()
            .load(types::I32, flags, callee_hdr, FN_STATE_OFFSET);
        let has_eval_id = builder
            .ins()
            .band_imm_u(callee_state, i64::from(FN_STATE_HAS_EVAL_ID));
        let no_eval_id = builder.ins().icmp_imm_s(IntCC::Equal, has_eval_id, 0);
        builder
            .ins()
            .brif(no_eval_id, eval_id_ok_blk, &[], slow, &[]);

        builder.switch_to_block(eval_id_ok_blk);
        let raw_ctx = builder.ins().load(
            types::I32,
            flags,
            jf_entry,
            offset_of!(crate::jit::runtime::JitFrame, context) as i32,
        );
        let no_ctx =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, raw_ctx, i64::from(crate::vm::NO_CONTEXT));
        let zero_i32 = builder.ins().iconst(types::I32, 0);
        let ctx_idx = builder.ins().select(no_ctx, zero_i32, raw_ctx);

        let window_off = i32::from(class.index()) * 8;
        let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
        let end = builder
            .ins()
            .load(types::I32, flags, cursors, window_off + 4);
        let room = builder.ins().isub(end, cursor);
        let room_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, room, i64::from(words));

        let allocated_ptr = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, allocated_since_gc),
        );
        let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
        let nursery = load_ctx_word(
            builder,
            state,
            types::I64,
            base + offset_of!(JitAllocState, nursery_budget),
        );
        let nursery_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, allocated, nursery);

        let live_ptr = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, live_bytes),
        );
        let live = builder.ins().load(types::I64, flags, live_ptr, 0);
        let side_ptr = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, side_bytes),
        );
        let side = builder.ins().load(types::I64, flags, side_ptr, 0);
        let trigger_ptr = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, next_full_trigger),
        );
        let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
        let total = builder.ins().iadd(live, side);
        let total = builder.ins().iadd_imm_s(total, bytes);
        let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

        let stress_ptr = load_ctx_word(
            builder,
            state,
            ptr_ty,
            base + offset_of!(JitAllocState, gc_stress),
        );
        let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
        let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

        let ok = builder.ins().band(room_ok, nursery_ok);
        let ok = builder.ins().band(ok, budget_ok);
        let ok = builder.ins().band(ok, stress_off);
        builder.ins().brif(ok, fast, &[], slow, &[]);

        builder.switch_to_block(fast);
        let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
        builder.ins().store(flags, next, cursors, window_off);
        let live_next = builder.ins().iadd_imm_s(live, bytes);
        builder.ins().store(flags, live_next, live_ptr, 0);
        let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
        builder.ins().store(flags, allocated_next, allocated_ptr, 0);

        let cell = builder.ins().uextend(types::I64, cursor);
        let byte_off = builder.ins().ishl_imm_s(cell, 3);
        let hdr = builder.ins().iadd(state.arena_base, byte_off);
        let word0 = encode_word0(
            child_id,
            HeapKind::Function as u8,
            CellState::New,
            class.index(),
            FN_FLAG_DIRECT,
        );
        let word0 = builder.ins().iconst(types::I64, word0 as i64);
        builder.ins().store(flags, word0, hdr, 0);
        let ctx_u64 = builder.ins().uextend(types::I64, ctx_idx);
        let word1 = builder.ins().ishl_imm_s(ctx_u64, 32);
        builder.ins().store(flags, word1, hdr, 8);
        let zero = builder.ins().iconst(types::I64, 0);
        builder.ins().store(flags, zero, hdr, 16);
        let state_bits = if has_lazy_proto {
            u64::from(FN_STATE_LAZY_PROTO) << 32
        } else {
            0
        };
        let word3 = builder.ins().iconst(types::I64, state_bits as i64);
        builder.ins().store(flags, word3, hdr, 24);
        builder.ins().store(flags, zero, hdr, 32);
        builder.ins().store(flags, zero, hdr, 40);

        let tag = builder
            .ins()
            .iconst(types::I64, ((FUNCTION_HANDLE_PREFIX as u64) << 32) as i64);
        let fast_val = builder.ins().bor(tag, cell);
        builder.def_var(state.tmp_i64, fast_val);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(slow);
        state.emit_flush_regs(builder, state.live_mask(pc));
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, make_closure));
        let child_v = builder.ins().iconst(types::I32, i64::from(child_id));
        let inst =
            builder
                .ins()
                .call_indirect(state.sigs.make_closure, fn_ptr, &[state.ctx_ptr, child_v]);
        let slow_val = *builder.inst_results(inst).first()?;
        state.check_helper_error(builder, pc + 1);
        state.reload_fast_meta(builder);
        builder.def_var(state.tmp_i64, slow_val);
        builder.ins().jump(done, &[]);

        builder.switch_to_block(done);
        let final_val = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, final_val, pc + 1)?;
        return Some(false);
    }

    state.emit_flush_regs(builder, state.live_mask(pc));
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, make_closure));
    let child_v = builder.ins().iconst(types::I32, i64::from(child_id));
    let inst =
        builder
            .ins()
            .call_indirect(state.sigs.make_closure, fn_ptr, &[state.ctx_ptr, child_v]);
    let res = *builder.inst_results(inst).first()?;
    state.check_helper_error(builder, pc + 1);
    state.reload_fast_meta(builder);
    state.write_reg(builder, dst, res, pc + 1)?;
    Some(false)
}
/// Lowers `OpCode::NewObject`.
pub(super) fn emit_new_object(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    let slow = builder.create_block();
    builder.set_cold_block(slow);
    let done = builder.create_block();
    let val = emit_inline_object(builder, state, crate::shape::ShapeId::ROOT.0, &[], slow)?;
    builder.def_var(state.tmp_i64, val);
    builder.ins().jump(done, &[]);

    builder.switch_to_block(slow);
    let val = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, new_object),
        state.sigs.new_object,
        &[state.ctx_ptr],
    )?;
    builder.def_var(state.tmp_i64, val);
    builder.ins().jump(done, &[]);

    builder.switch_to_block(done);
    let val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

/// Emits an inline bump-allocated `HeapKind::Array` cell with `vals.len() <= INLINE_ARRAY_CAP`.
///
/// Branches to `slow` when the runtime helper must run: exhausted window,
/// collection or budget due, or GC stress. Returns the boxed handle.
pub(super) fn emit_inline_array(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    vals: &[Value],
    slow: Block,
) -> Option<Value> {
    let class = SizeClass::for_words(inline_array_cell_words(vals.len() as u32))?;
    let words = class.words();
    let bytes = i64::from(words) * 8;
    let flags = MemFlagsData::trusted();
    let base = offset_of!(JitContext, alloc);
    let ptr_ty = state.ptr_ty;

    let cursors = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, cursors),
    );
    let cursors_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
    let realm_idx = load_ctx_word(
        builder,
        state,
        types::I32,
        offset_of!(JitContext, realm_index),
    );
    let is_root_realm = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
    let enabled = builder.ins().band(cursors_ok, is_root_realm);
    let ready = builder.create_block();
    builder.ins().brif(enabled, ready, &[], slow, &[]);
    builder.switch_to_block(ready);

    let window_off = i32::from(class.index()) * 8;
    let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
    let end = builder
        .ins()
        .load(types::I32, flags, cursors, window_off + 4);
    let room = builder.ins().isub(end, cursor);
    let room_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, room, i64::from(words));

    let allocated_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, allocated_since_gc),
    );
    let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
    let nursery = load_ctx_word(
        builder,
        state,
        types::I64,
        base + offset_of!(JitAllocState, nursery_budget),
    );
    let nursery_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, allocated, nursery);

    let live_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, live_bytes),
    );
    let live = builder.ins().load(types::I64, flags, live_ptr, 0);
    let side_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, side_bytes),
    );
    let side = builder.ins().load(types::I64, flags, side_ptr, 0);
    let trigger_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, next_full_trigger),
    );
    let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
    let total = builder.ins().iadd(live, side);
    let total = builder.ins().iadd_imm_s(total, bytes);
    let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

    let stress_ptr = load_ctx_word(
        builder,
        state,
        ptr_ty,
        base + offset_of!(JitAllocState, gc_stress),
    );
    let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
    let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

    let ok = builder.ins().band(room_ok, nursery_ok);
    let ok = builder.ins().band(ok, budget_ok);
    let ok = builder.ins().band(ok, stress_off);
    let fast = builder.create_block();
    builder.ins().brif(ok, fast, &[], slow, &[]);
    builder.switch_to_block(fast);

    let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
    builder.ins().store(flags, next, cursors, window_off);
    let live_next = builder.ins().iadd_imm_s(live, bytes);
    builder.ins().store(flags, live_next, live_ptr, 0);
    let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
    builder.ins().store(flags, allocated_next, allocated_ptr, 0);

    let cell = builder.ins().uextend(types::I64, cursor);
    let byte_off = builder.ins().ishl_imm_s(cell, 3);
    let hdr = builder.ins().iadd(state.arena_base, byte_off);
    let word0 = encode_word0(
        FAST_META_INLINE_ARRAY,
        HeapKind::Array as u8,
        CellState::New,
        class.index(),
        CellFlags::EXTENSIBLE.with(ARRAY_FLAG_INLINE),
    );
    let word0 = builder.ins().iconst(types::I64, word0 as i64);
    builder.ins().store(flags, word0, hdr, 0);
    let arr_proto_64 = builder.ins().load(
        types::I64,
        flags,
        state.ctx_ptr,
        offset_of!(JitContext, alloc) as i32 + offset_of!(JitAllocState, array_proto) as i32,
    );
    let arr_proto_32 = builder.ins().ireduce(types::I32, arr_proto_64);
    let arr_len_32 = builder.ins().iconst(types::I32, vals.len() as i64);
    builder.ins().store(flags, arr_proto_32, hdr, 8);
    builder.ins().store(flags, arr_len_32, hdr, 12);
    let zero = builder.ins().iconst(types::I64, 0);
    for i in 0..(words as usize - 2) {
        let word = vals.get(i).copied().unwrap_or(zero);
        builder.ins().store(flags, word, hdr, (16 + i * 8) as i32);
    }

    let tag = builder
        .ins()
        .iconst(types::I64, ((ARRAY_HANDLE_PREFIX as u64) << 32) as i64);
    Some(builder.ins().bor(tag, cell))
}

/// Allocates the object of a literal whose `count` values sit in the literal slot.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_object_literal(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    final_shape: u32,
    count: u8,
    new_pc: u32,
) -> Option<bool> {
    let is_inline = usize::from(count) <= INLINE_PROP_SLOTS;
    if !is_inline && !state.object_proto_clean {
        state.current_deopt_rewind_pc.set(Some(new_pc));
        state.jump_deopt(builder, new_pc);
        return Some(true);
    }
    let slot = state.lit_vals_slot?;
    let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
    let slow = builder.create_block();
    if state.object_proto_clean {
        builder.set_cold_block(slow);
    }
    let done = builder.create_block();
    if state.object_proto_clean {
        // A setter installed on `Object.prototype` or `Array.prototype` bumps `scalar_repl_cell`.
        let ver_ptr = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, scalar_repl_ver_ptr),
        );
        let want_ver_ptr = builder.ins().iconst(
            state.ptr_ty,
            state.scalar_repl_guard.version_ptr() as usize as i64,
        );
        let ptr_ok = builder.ins().icmp(IntCC::Equal, ver_ptr, want_ver_ptr);
        let ver = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
        let ver_eq =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, ver, state.scalar_repl_guard.version as i64);
        let same = builder.ins().band(ptr_ok, ver_eq);
        state.record_validity_cell(state.scalar_repl_guard);
        let guarded = builder.create_block();
        builder.ins().brif(same, guarded, &[], slow, &[]);
        builder.switch_to_block(guarded);
        if is_inline {
            let vals: Vec<Value> = (0..usize::from(count))
                .map(|i| {
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), ptr, (i * 8) as i32)
                })
                .collect();
            let val = emit_inline_object(builder, state, final_shape, &vals, slow)?;
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done, &[]);
        } else {
            let shape_v = imm32(builder, final_shape);
            let count_v = imm32(builder, u32::from(count));
            let val = call_helper(
                builder,
                state,
                pc,
                offset_of!(JitHelpers, new_object_with_shape_vals),
                state.sigs.new_object_with_shape_vals,
                &[state.ctx_ptr, shape_v, ptr, count_v],
            )?;
            let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_EMPTY);
            let bail = builder.create_block();
            builder.set_cold_block(bail);
            let ok = builder.create_block();
            builder.ins().brif(is_empty, bail, &[], ok, &[]);
            builder.switch_to_block(bail);
            state.current_deopt_rewind_pc.set(Some(new_pc));
            state.jump_deopt(builder, new_pc);
            builder.switch_to_block(ok);
            builder.def_var(state.tmp_i64, val);
            builder.ins().jump(done, &[]);
        }
    } else {
        builder.ins().jump(slow, &[]);
    }

    // The helper roots the slot values before it can collect.
    builder.switch_to_block(slow);
    if is_inline {
        let shape_v = imm32(builder, final_shape);
        let count_v = imm32(builder, u32::from(count));
        let val = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, new_object_with_shape_inline),
            state.sigs.new_object_with_shape_inline,
            &[state.ctx_ptr, shape_v, ptr, count_v],
        )?;
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_EMPTY);
        let bail = builder.create_block();
        builder.set_cold_block(bail);
        let ok = builder.create_block();
        builder.ins().brif(is_empty, bail, &[], ok, &[]);
        builder.switch_to_block(bail);
        state.current_deopt_rewind_pc.set(Some(new_pc));
        state.jump_deopt(builder, new_pc);
        builder.switch_to_block(ok);
        builder.def_var(state.tmp_i64, val);
        builder.ins().jump(done, &[]);
    } else {
        state.current_deopt_rewind_pc.set(Some(new_pc));
        state.jump_deopt(builder, new_pc);
    }

    builder.switch_to_block(done);
    let val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

/// Private member access kind with its operand registers.
enum Private {
    Get { dst: u16 },
    Set { val: u16 },
    Has { dst: u16 },
}

/// Lowers `GetPrivate`, `SetPrivate` and `HasPrivate` with a shape inline cache.
///
/// Accessors, private methods on write, dictionary objects, class constructors
/// and brand-check failures miss the cache and reach the helper.
#[allow(clippy::too_many_arguments)]
fn emit_private(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    obj: u16,
    name_idx: u16,
    ic_idx: u16,
    access: Private,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let val_v = match access {
        Private::Set { val } => Some(state.read_reg(builder, val, pc)?),
        _ => None,
    };
    let ic_slot = state.proto.ic_slot(ic_idx as usize);
    let entries = ic_slot.map(|ic| ic.entries()).unwrap_or(&[]);
    let mut priv_getter_entries: Vec<crate::ic::ProtoIcEntry> = Vec::new();
    let mut priv_setter_entries: Vec<crate::ic::ProtoSetterIcEntry> = Vec::new();
    if let Some(full) = ic_slot.and_then(|s| s.as_full()) {
        match access {
            Private::Get { .. } => {
                for slot in &full.proto_entries()[..full.proto_count()] {
                    if let Some(e) = slot.as_ref()
                        && e.expected_proto.is_none()
                        && e.getter_proto_id.is_some()
                    {
                        priv_getter_entries.push(e.clone());
                    }
                }
            }
            Private::Set { .. } => {
                for slot in &full.setter_entries()[..full.setter_count()] {
                    if let Some(e) = slot.as_ref()
                        && e.expected_proto.is_none()
                        && e.setter_proto_id.is_some()
                    {
                        priv_setter_entries.push(e.clone());
                    }
                }
            }
            Private::Has { .. } => {}
        }
    }
    let has_priv_accessors = !priv_getter_entries.is_empty() || !priv_setter_entries.is_empty();
    let slow = builder.create_block();
    if !entries.is_empty() || has_priv_accessors {
        builder.set_cold_block(slow);
    }
    let done = builder.create_block();

    if !entries.is_empty()
        && let Some(fact) = state.get_shape_fact(obj_v)
        && let Some(entry) = entries.iter().find(|e| e.shape == fact.shape)
    {
        if let Private::Has { dst } = access {
            let present = builder.ins().iconst(
                types::I64,
                crate::value::JsValue::from_bool(entry.slot != u32::MAX).to_bits() as i64,
            );
            state.bump_ic_hit(builder);
            state.write_reg(builder, dst, present, pc + 1)?;
            return Some(false);
        } else if (entry.slot as usize) < INLINE_PROP_SLOTS {
            let off = (16 + entry.slot * 8) as i32;
            if let Some(v) = val_v {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), v, fact.hdr_ptr, off);
                emit_arena_write_barrier(builder, state, fact.cell_idx, fact.hdr_ptr, v);
                state.bump_ic_hit(builder);
                return Some(false);
            } else if let Private::Get { dst } = access {
                let v = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), fact.hdr_ptr, off);
                state.bump_ic_hit(builder);
                state.write_reg(builder, dst, v, pc + 1)?;
                return Some(false);
            }
        }
    }

    if entries.is_empty() && !has_priv_accessors {
        builder.ins().jump(slow, &[]);
    } else {
        let (cell_off, hdr, shape) =
            emit_arena_object_hdr(builder, state, obj_v, slow, CellFlags::DICT_MODE.bits());
        let slot_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr,
            (16 + INLINE_PROP_SLOTS * 8) as i32,
        );
        for entry in entries {
            let shape_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, shape, i64::from(entry.shape.0 as i32));
            let hit_block = builder.create_block();
            let next_check = builder.create_block();
            if let Private::Has { .. } = access {
                builder
                    .ins()
                    .brif(shape_ok, hit_block, &[], next_check, &[]);
                builder.switch_to_block(hit_block);
                let present = builder.ins().iconst(
                    types::I64,
                    crate::value::JsValue::from_bool(entry.slot != u32::MAX).to_bits() as i64,
                );
                builder.def_var(state.tmp_i64, present);
            } else {
                let in_range = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    slot_len,
                    i64::from(entry.slot),
                );
                let hit = builder.ins().band(shape_ok, in_range);
                builder.ins().brif(hit, hit_block, &[], next_check, &[]);
                builder.switch_to_block(hit_block);
                let slot = emit_arena_slot_addr(builder, state, cell_off, hdr, entry.slot, slow);
                if let Some(v) = val_v {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), v, slot.hdr, slot.off);
                    emit_arena_write_barrier(builder, state, slot.cell, slot.hdr, v);
                } else {
                    let v =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                    builder.def_var(state.tmp_i64, v);
                }
            }
            state.bump_ic_hit(builder);
            builder.ins().jump(done, &[]);
            builder.switch_to_block(next_check);
        }
        for entry in &priv_getter_entries {
            if let Some(g_pid) = entry.getter_proto_id {
                let shape_ok = builder.ins().icmp_imm_s(
                    IntCC::Equal,
                    shape,
                    i64::from(entry.receiver_shape.0 as i32),
                );
                let in_range = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    slot_len,
                    i64::from(entry.holder_slot),
                );
                let hit = builder.ins().band(shape_ok, in_range);
                let hit_block = builder.create_block();
                let next_check = builder.create_block();
                builder.ins().brif(hit, hit_block, &[], next_check, &[]);
                builder.switch_to_block(hit_block);
                let slot =
                    emit_arena_slot_addr(builder, state, cell_off, hdr, entry.holder_slot, slow);
                let slot_val =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                let is_undef = builder.ins().icmp_imm_s(
                    IntCC::Equal,
                    slot_val,
                    crate::value::JsValue::undefined().to_bits() as i64,
                );
                let load_slow = builder.create_block();
                let call_blk = builder.create_block();
                builder.append_block_param(call_blk, types::I64);
                builder.ins().brif(
                    is_undef,
                    load_slow,
                    &[],
                    call_blk,
                    &[BlockArg::Value(slot_val)],
                );
                builder.switch_to_block(load_slow);
                let fn_ptr =
                    state.load_helper_fn(builder, offset_of!(JitHelpers, load_private_accessor));
                let slot_idx_v = imm32(builder, entry.holder_slot);
                let is_setter_v = imm32(builder, 0);
                let inst = builder.ins().call_indirect(
                    state.sigs.load_private_accessor,
                    fn_ptr,
                    &[state.ctx_ptr, obj_v, slot_idx_v, is_setter_v],
                );
                let loaded = *builder.inst_results(inst).first()?;
                builder.ins().jump(call_blk, &[BlockArg::Value(loaded)]);
                builder.switch_to_block(call_blk);
                let callee_v = builder.block_params(call_blk)[0];
                emit_direct_call_sequence(
                    builder,
                    state,
                    pc,
                    callee_v,
                    obj_v,
                    &[],
                    Some(g_pid),
                    true,
                    slow,
                    done,
                )?;
                builder.switch_to_block(next_check);
            }
        }
        if let Some(v) = val_v {
            for entry in &priv_setter_entries {
                if let Some(s_pid) = entry.setter_proto_id {
                    let shape_ok = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        shape,
                        i64::from(entry.receiver_shape.0 as i32),
                    );
                    let in_range = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThan,
                        slot_len,
                        i64::from(entry.holder_slot),
                    );
                    let hit = builder.ins().band(shape_ok, in_range);
                    let hit_block = builder.create_block();
                    let next_check = builder.create_block();
                    builder.ins().brif(hit, hit_block, &[], next_check, &[]);
                    builder.switch_to_block(hit_block);
                    let slot = emit_arena_slot_addr(
                        builder,
                        state,
                        cell_off,
                        hdr,
                        entry.holder_slot,
                        slow,
                    );
                    let slot_val =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot.hdr, slot.off);
                    let is_undef = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        slot_val,
                        crate::value::JsValue::undefined().to_bits() as i64,
                    );
                    let load_slow = builder.create_block();
                    let call_blk = builder.create_block();
                    builder.append_block_param(call_blk, types::I64);
                    builder.ins().brif(
                        is_undef,
                        load_slow,
                        &[],
                        call_blk,
                        &[BlockArg::Value(slot_val)],
                    );
                    builder.switch_to_block(load_slow);
                    let fn_ptr = state
                        .load_helper_fn(builder, offset_of!(JitHelpers, load_private_accessor));
                    let slot_idx_v = imm32(builder, entry.holder_slot);
                    let is_setter_v = imm32(builder, 1);
                    let inst = builder.ins().call_indirect(
                        state.sigs.load_private_accessor,
                        fn_ptr,
                        &[state.ctx_ptr, obj_v, slot_idx_v, is_setter_v],
                    );
                    let loaded = *builder.inst_results(inst).first()?;
                    builder.ins().jump(call_blk, &[BlockArg::Value(loaded)]);
                    builder.switch_to_block(call_blk);
                    let callee_v = builder.block_params(call_blk)[0];
                    emit_direct_call_sequence(
                        builder,
                        state,
                        pc,
                        callee_v,
                        obj_v,
                        &[v],
                        Some(s_pid),
                        true,
                        slow,
                        done,
                    )?;
                    builder.switch_to_block(next_check);
                }
            }
        }
        builder.ins().jump(slow, &[]);
    }

    builder.switch_to_block(slow);
    let name_v = imm32(builder, u32::from(name_idx));
    let ic_v = imm32(builder, u32::from(ic_idx));
    let pc_v = imm32(builder, pc);
    let res = match access {
        Private::Get { .. } => call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, get_private),
            state.sigs.get_private,
            &[state.ctx_ptr, obj_v, name_v, ic_v, pc_v],
        )?,
        Private::Has { .. } => call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, has_private),
            state.sigs.has_private,
            &[state.ctx_ptr, obj_v, name_v, ic_v, pc_v],
        )?,
        Private::Set { .. } => call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, set_private),
            state.sigs.set_private,
            &[state.ctx_ptr, obj_v, name_v, val_v?, ic_v, pc_v],
        )?,
    };
    if !matches!(access, Private::Set { .. }) {
        builder.def_var(state.tmp_i64, res);
    }
    builder.ins().jump(done, &[]);

    builder.switch_to_block(done);
    if let Private::Get { dst } | Private::Has { dst } = access {
        let val = builder.use_var(state.tmp_i64);
        state.write_reg(builder, dst, val, pc + 1)?;
    }
    Some(false)
}

/// Calls `jit_runtime_op` and returns its result value.
fn call_runtime_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: RuntimeOp,
    imm: u32,
    a: Value,
    b: Value,
) -> Option<Value> {
    let op_v = imm32(builder, op as u32);
    let imm_v = imm32(builder, imm);
    let pc_v = imm32(builder, pc);
    call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, runtime_op),
        state.sigs.runtime_op,
        &[state.ctx_ptr, op_v, imm_v, a, b, pc_v],
    )
}

/// Lowers one `RuntimeOp` with operand registers `a`, `b` and result register `dst`.
#[allow(clippy::too_many_arguments)]
fn emit_runtime_op(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: RuntimeOp,
    imm: u32,
    a: Option<u16>,
    b: Option<u16>,
    dst: Option<u16>,
) -> Option<bool> {
    let a_v = match a {
        Some(r) => state.read_reg(builder, r, pc)?,
        None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
    };
    let b_v = match b {
        Some(r) => state.read_reg(builder, r, pc)?,
        None => builder.ins().iconst(types::I64, TAG_UNDEFINED),
    };
    let res = call_runtime_op(builder, state, pc, op, imm, a_v, b_v)?;
    if let Some(dst) = dst {
        state.write_reg(builder, dst, res, pc + 1)?;
    }
    Some(false)
}

const FOR_IN_MAX_PROTO_IDX: u32 = 0x00FF_FFFE;
const FOR_IN_NO_PROTO: u64 = 0x00FF_FFFF;
const FOR_IN_MAX_VER: u32 = 0x0FFF_FFFF;

/// Lowers `OpCode::ObjectKeys` and records `(shape, (proto_idx << 28) | for_in_proto_ver)`
/// into `regs[snap..=snap+1]`.
fn emit_object_keys(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    snap: u16,
) -> Option<bool> {
    let obj_v = state.read_reg(builder, obj, pc)?;
    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);

    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let merge_blk = builder.create_block();
    builder.append_block_param(merge_blk, types::I64);

    // Inline fast path: when `Object.prototype` has no enumerable keys on its chain and
    // `obj` is a plain non-dict arena object with `Object.prototype`, read the cached
    // key-array handle directly from `ctx.shape_enum_arrays_ptr[shape]`.
    let proto_clean = load_ctx_word(
        builder,
        state,
        types::I32,
        offset_of!(JitContext, for_in_proto_clean),
    );
    let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
    let obj_blk = builder.create_block();
    builder.ins().brif(clean_ok, obj_blk, &[], slow_blk, &[]);

    builder.switch_to_block(obj_blk);
    let forbidden = CellFlags::DICT_MODE.bits()
        | crate::heap::arena_store::OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
    let (_off, hdr_fast, shape_fast) =
        emit_arena_object_hdr(builder, state, obj_v, slow_blk, forbidden);
    let obj_proto_idx = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr_fast, 8);
    let want_proto_idx = load_ctx_word(
        builder,
        state,
        types::I32,
        offset_of!(JitContext, object_proto_idx),
    );
    let proto_eq = builder
        .ins()
        .icmp(IntCC::Equal, obj_proto_idx, want_proto_idx);
    let bounds_blk = builder.create_block();
    builder.ins().brif(proto_eq, bounds_blk, &[], slow_blk, &[]);

    builder.switch_to_block(bounds_blk);
    let shape_idx = builder.ins().uextend(state.ptr_ty, shape_fast);
    let table_len = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, shape_enum_arrays_len),
    );
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, shape_idx, table_len);
    let tbl_blk = builder.create_block();
    builder.ins().brif(in_bounds, tbl_blk, &[], slow_blk, &[]);

    builder.switch_to_block(tbl_blk);
    let table_ptr = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, shape_enum_arrays_ptr),
    );
    let byte_off = builder.ins().ishl_imm_u(shape_idx, 3);
    let elem_ptr = builder.ins().iadd(table_ptr, byte_off);
    let arr_bits = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
    let has_arr = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_bits, 0);
    builder.ins().brif(
        has_arr,
        merge_blk,
        &[BlockArg::Value(arr_bits)],
        slow_blk,
        &[],
    );

    builder.switch_to_block(slow_blk);
    let slow_res = call_runtime_op(builder, state, pc, RuntimeOp::ObjectKeys, 0, obj_v, undef_v)?;
    builder.ins().jump(merge_blk, &[BlockArg::Value(slow_res)]);

    builder.switch_to_block(merge_blk);
    let res = builder.block_params(merge_blk)[0];
    state.write_reg(builder, dst, res, pc + 1)?;
    if snap == u16::MAX {
        return Some(false);
    }

    let miss_blk = builder.create_block();
    builder.set_cold_block(miss_blk);
    let null_proto_blk = builder.create_block();
    let non_null_proto_blk = builder.create_block();
    let hit_blk = builder.create_block();
    builder.append_block_param(hit_blk, types::I64);
    let done_blk = builder.create_block();
    builder.append_block_param(done_blk, types::I64);
    builder.append_block_param(done_blk, types::I64);

    let (_off, hdr, shape_i32) =
        emit_arena_object_hdr(builder, state, obj_v, miss_blk, CellFlags::DICT_MODE.bits());
    let proto_idx = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, proto_idx, 0);
    builder
        .ins()
        .brif(is_null, null_proto_blk, &[], non_null_proto_blk, &[]);

    builder.switch_to_block(null_proto_blk);
    let null_packed = builder
        .ins()
        .iconst(types::I64, (FOR_IN_NO_PROTO << 28) as i64);
    builder.ins().jump(hit_blk, &[BlockArg::Value(null_packed)]);

    builder.switch_to_block(non_null_proto_blk);
    let max_proto = builder
        .ins()
        .iconst(types::I32, FOR_IN_MAX_PROTO_IDX as i64);
    let proto_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, proto_idx, max_proto);
    let ver_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, for_in_ver_ptr) as i32,
    );
    let ver_u32 = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
    let max_ver = builder.ins().iconst(types::I32, FOR_IN_MAX_VER as i64);
    let ver_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, ver_u32, max_ver);
    let both_ok = builder.ins().band(proto_ok, ver_ok);
    let proto_u64 = builder.ins().uextend(types::I64, proto_idx);
    let shifted = builder.ins().ishl_imm_u(proto_u64, 28);
    let ver_u64 = builder.ins().uextend(types::I64, ver_u32);
    let packed = builder.ins().bor(shifted, ver_u64);
    let ok_blk = builder.create_block();
    builder.ins().brif(both_ok, ok_blk, &[], miss_blk, &[]);
    builder.switch_to_block(ok_blk);
    builder.ins().jump(hit_blk, &[BlockArg::Value(packed)]);

    builder.switch_to_block(hit_blk);
    let packed_v = builder.block_params(hit_blk)[0];
    let shape_u64 = builder.ins().uextend(types::I64, shape_i32);
    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
    let shape_smi = builder.ins().bor(shape_u64, tag_int);
    let packed_f64 = builder.ins().fcvt_from_uint(types::F64, packed_v);
    let packed_bits = builder
        .ins()
        .bitcast(types::I64, MemFlagsData::new(), packed_f64);
    builder.ins().jump(
        done_blk,
        &[BlockArg::Value(shape_smi), BlockArg::Value(packed_bits)],
    );

    builder.switch_to_block(miss_blk);
    let undef_s = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let undef_e = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    builder.ins().jump(
        done_blk,
        &[BlockArg::Value(undef_s), BlockArg::Value(undef_e)],
    );

    builder.switch_to_block(done_blk);
    let snap_shape = builder.block_params(done_blk)[0];
    let snap_epoch = builder.block_params(done_blk)[1];
    state.write_reg(builder, snap, snap_shape, pc + 1)?;
    state.write_reg(builder, snap + 1, snap_epoch, pc + 1)?;
    Some(false)
}

/// Lowers `OpCode::ForInHasKey` with an inline shape + direct prototype + `for_in_proto_ver` guard.
fn emit_for_in_has_key(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    snap: u16,
    key: u16,
) -> Option<bool> {
    if snap == u16::MAX {
        return emit_runtime_op(
            builder,
            state,
            pc,
            RuntimeOp::ForInHasKey,
            0,
            Some(obj),
            Some(key),
            Some(dst),
        );
    }

    let obj_v = state.read_reg(builder, obj, pc)?;
    let snap_shape_v = state.read_reg(builder, snap, pc)?;
    let snap_packed_v = state.read_reg(builder, snap + 1, pc)?;

    let check_obj_blk = builder.create_block();
    let check_proto_blk = builder.create_block();
    let null_proto_blk = builder.create_block();
    let non_null_proto_blk = builder.create_block();
    let cmp_packed_blk = builder.create_block();
    builder.append_block_param(cmp_packed_blk, types::I64);
    let hit_blk = builder.create_block();
    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();
    builder.append_block_param(done_blk, types::I64);

    let prefix_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
    let masked = builder.ins().band(snap_shape_v, prefix_mask);
    let has_int_tag = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
    builder
        .ins()
        .brif(has_int_tag, check_obj_blk, &[], slow_blk, &[]);

    builder.switch_to_block(check_obj_blk);
    let (_off, hdr, cur_shape_i32) =
        emit_arena_object_hdr(builder, state, obj_v, slow_blk, CellFlags::DICT_MODE.bits());
    let snap_shape_i32 = builder.ins().ireduce(types::I32, snap_shape_v);
    let shape_ok = builder
        .ins()
        .icmp(IntCC::Equal, cur_shape_i32, snap_shape_i32);
    builder
        .ins()
        .brif(shape_ok, check_proto_blk, &[], slow_blk, &[]);

    builder.switch_to_block(check_proto_blk);
    let cur_proto_idx = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, cur_proto_idx, 0);
    builder
        .ins()
        .brif(is_null, null_proto_blk, &[], non_null_proto_blk, &[]);

    builder.switch_to_block(null_proto_blk);
    let null_packed = builder
        .ins()
        .iconst(types::I64, (FOR_IN_NO_PROTO << 28) as i64);
    builder
        .ins()
        .jump(cmp_packed_blk, &[BlockArg::Value(null_packed)]);

    builder.switch_to_block(non_null_proto_blk);
    let max_proto = builder
        .ins()
        .iconst(types::I32, FOR_IN_MAX_PROTO_IDX as i64);
    let proto_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, cur_proto_idx, max_proto);
    let ver_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, for_in_ver_ptr) as i32,
    );
    let cur_ver_u32 = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
    let max_ver = builder.ins().iconst(types::I32, FOR_IN_MAX_VER as i64);
    let ver_ok = builder
        .ins()
        .icmp(IntCC::UnsignedLessThanOrEqual, cur_ver_u32, max_ver);
    let both_ok = builder.ins().band(proto_ok, ver_ok);
    let proto_u64 = builder.ins().uextend(types::I64, cur_proto_idx);
    let shifted = builder.ins().ishl_imm_u(proto_u64, 28);
    let ver_u64 = builder.ins().uextend(types::I64, cur_ver_u32);
    let packed = builder.ins().bor(shifted, ver_u64);
    let ok_blk = builder.create_block();
    builder.ins().brif(both_ok, ok_blk, &[], slow_blk, &[]);
    builder.switch_to_block(ok_blk);
    builder
        .ins()
        .jump(cmp_packed_blk, &[BlockArg::Value(packed)]);

    builder.switch_to_block(cmp_packed_blk);
    let cur_packed_u64 = builder.block_params(cmp_packed_blk)[0];
    let cur_packed_f64 = builder.ins().fcvt_from_uint(types::F64, cur_packed_u64);
    let cur_packed_bits = builder
        .ins()
        .bitcast(types::I64, MemFlagsData::new(), cur_packed_f64);
    let packed_eq = builder
        .ins()
        .icmp(IntCC::Equal, cur_packed_bits, snap_packed_v);
    builder.ins().brif(packed_eq, hit_blk, &[], slow_blk, &[]);

    builder.switch_to_block(hit_blk);
    let true_v = builder.ins().iconst(types::I64, TAG_BOOL | 1);
    builder.ins().jump(done_blk, &[BlockArg::Value(true_v)]);

    builder.switch_to_block(slow_blk);
    let key_v = state.read_reg(builder, key, pc)?;
    let slow_res = call_runtime_op(builder, state, pc, RuntimeOp::ForInHasKey, 0, obj_v, key_v)?;
    builder.ins().jump(done_blk, &[BlockArg::Value(slow_res)]);

    builder.switch_to_block(done_blk);
    let out_v = builder.block_params(done_blk)[0];
    state.write_reg(builder, dst, out_v, pc + 1)?;
    Some(false)
}
#[cfg(feature = "ic-check")]
#[allow(clippy::too_many_arguments)]
fn emit_ic_check_instanceof(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    lhs_v: Value,
    rhs_v: Value,
    cached_res: u32,
    pc: u32,
    kind_code: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_instanceof));
    let res_v = imm32(builder, cached_res);
    let proto_v = imm32(builder, state.caller_proto_id);
    let pc_v = imm32(builder, pc);
    let kind_v = imm32(builder, kind_code);
    builder.ins().call_indirect(
        state.sigs.ic_check_instanceof,
        fn_ptr,
        &[state.ctx_ptr, lhs_v, rhs_v, res_v, proto_v, pc_v, kind_v],
    );
}

#[cfg(feature = "ic-check")]
#[allow(clippy::too_many_arguments)]
fn emit_ic_check_construct(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    callee_v: Value,
    expected_target_proto_id: u32,
    expected_prototype_bits: Value,
    pc: u32,
    kind_code: u32,
) {
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, ic_check_construct));
    let target_pid_v = imm32(builder, expected_target_proto_id);
    let proto_v = imm32(builder, state.caller_proto_id);
    let pc_v = imm32(builder, pc);
    let kind_v = imm32(builder, kind_code);
    builder.ins().call_indirect(
        state.sigs.ic_check_construct,
        fn_ptr,
        &[
            state.ctx_ptr,
            callee_v,
            target_pid_v,
            expected_prototype_bits,
            proto_v,
            pc_v,
            kind_v,
        ],
    );
}

/// Lowers `OpCode::Instanceof` with up to 4 inline `(shape, proto, ctor) -> bool` IC entries
/// guarded by validity cells. Falls back to the cold `jit_instanceof` helper on miss.
fn emit_instanceof(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    a: u16,
    b: u16,
) -> Option<bool> {
    let va = state.read_reg(builder, a, pc)?;
    let vb = state.read_reg(builder, b, pc)?;

    let ic_opt = state.proto.instanceof_ic(pc).filter(|ic| ic.count > 0);
    let Some(ic) = ic_opt else {
        let pc_v = imm32(builder, pc);
        let res = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, instanceof),
            state.sigs.instanceof,
            &[state.ctx_ptr, va, vb, pc_v],
        )?;
        state.write_reg(builder, dst, res, pc + 1)?;
        return Some(false);
    };

    let known_fact = state.get_shape_fact(va);
    let mut entries = Vec::with_capacity(ic.count as usize);
    for entry in ic.entries[..ic.count as usize].iter().flatten() {
        if let Some(fact) = known_fact
            && entry.receiver_shape != fact.shape
        {
            continue;
        }
        if entry.proto_cell.as_ref().is_some_and(|g| !g.is_valid())
            || entry.ctor_cell.as_ref().is_some_and(|g| !g.is_valid())
        {
            continue;
        }
        entries.push(entry.clone());
    }
    if entries.is_empty() {
        let pc_v = imm32(builder, pc);
        let res = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, instanceof),
            state.sigs.instanceof,
            &[state.ctx_ptr, va, vb, pc_v],
        )?;
        state.write_reg(builder, dst, res, pc + 1)?;
        return Some(false);
    }

    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();
    builder.append_block_param(done_blk, types::I64);

    // Guard validity cells for all selected entries.
    let check_blk = builder.create_block();
    let mut cell_ok = builder.ins().iconst(types::I8, 1);
    for entry in &entries {
        if let Some(guard) = entry.proto_cell.as_ref() {
            let ptr = builder
                .ins()
                .iconst(state.ptr_ty, guard.version_ptr() as i64);
            let cur_v = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ptr, 0);
            let eq = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, cur_v, guard.version as i64);
            cell_ok = builder.ins().band(cell_ok, eq);
            state.record_validity_cell(guard);
        }
        if let Some(guard) = entry.ctor_cell.as_ref() {
            let ptr = builder
                .ins()
                .iconst(state.ptr_ty, guard.version_ptr() as i64);
            let cur_v = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ptr, 0);
            let eq = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, cur_v, guard.version as i64);
            cell_ok = builder.ins().band(cell_ok, eq);
            state.record_validity_cell(guard);
        }
    }
    builder.ins().brif(cell_ok, check_blk, &[], slow_blk, &[]);

    builder.switch_to_block(check_blk);
    let (hdr, recv_shape_opt) = if let Some(fact) = known_fact {
        (fact.hdr_ptr, None)
    } else {
        let (_, hdr, shape) = emit_arena_object_hdr(
            builder,
            state,
            va,
            slow_blk,
            crate::gc::header::CellFlags::DICT_MODE.bits(),
        );
        (hdr, Some(shape))
    };
    let recv_proto = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), hdr, 8);

    for (i, entry) in entries.iter().enumerate() {
        let ctor_want = builder.ins().iconst(types::I64, entry.ctor_bits as i64);
        let ctor_ok = builder.ins().icmp(IntCC::Equal, vb, ctor_want);
        let proto_ok = builder.ins().icmp_imm_s(
            IntCC::Equal,
            recv_proto,
            i64::from(entry.receiver_proto_idx()),
        );
        let mut matched = builder.ins().band(ctor_ok, proto_ok);
        if let Some(recv_shape) = recv_shape_opt {
            let shape_ok = builder.ins().icmp_imm_s(
                IntCC::Equal,
                recv_shape,
                i64::from(entry.receiver_shape.0),
            );
            matched = builder.ins().band(matched, shape_ok);
        }
        let res_bits = builder
            .ins()
            .iconst(types::I64, TAG_BOOL | i64::from(entry.result));
        let next_blk = if i + 1 < entries.len() {
            builder.create_block()
        } else {
            slow_blk
        };
        #[cfg(feature = "ic-check")]
        {
            let hit_blk = builder.create_block();
            builder.ins().brif(matched, hit_blk, &[], next_blk, &[]);
            builder.switch_to_block(hit_blk);
            emit_ic_check_instanceof(builder, state, va, vb, u32::from(entry.result), pc, 0);
            builder.ins().jump(done_blk, &[BlockArg::Value(res_bits)]);
        }
        #[cfg(not(feature = "ic-check"))]
        builder.ins().brif(
            matched,
            done_blk,
            &[BlockArg::Value(res_bits)],
            next_blk,
            &[],
        );
        if i + 1 < entries.len() {
            builder.switch_to_block(next_blk);
        }
    }

    builder.switch_to_block(slow_blk);
    let pc_v = imm32(builder, pc);
    let slow_res = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, instanceof),
        state.sigs.instanceof,
        &[state.ctx_ptr, va, vb, pc_v],
    )?;
    builder.ins().jump(done_blk, &[BlockArg::Value(slow_res)]);

    builder.switch_to_block(done_blk);
    state.clear_shape_facts();
    let out_v = builder.block_params(done_blk)[0];
    state.write_reg(builder, dst, out_v, pc + 1)?;
    Some(false)
}
/// Lowers `OpCode::ToString`. A string operand passes through inline.
fn emit_to_string(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
) -> Option<bool> {
    let v = state.read_reg(builder, src, pc)?;
    let prefix = builder.ins().ushr_imm_u(v, 32);
    let is_str = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
    let slow = builder.create_block();
    builder.set_cold_block(slow);
    let done = builder.create_block();
    builder.def_var(state.tmp_i64, v);
    builder.ins().brif(is_str, done, &[], slow, &[]);

    builder.switch_to_block(slow);
    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let res = call_runtime_op(builder, state, pc, RuntimeOp::ToString, 0, v, undef)?;
    builder.def_var(state.tmp_i64, res);
    builder.ins().jump(done, &[]);

    builder.switch_to_block(done);
    let val = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, val, pc + 1)?;
    Some(false)
}

/// Lowers `OpCode::ConcatN` to a single `JitHelpers::concat_n` call.
fn emit_concat_n(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    base: u16,
    count: u16,
    is_template: bool,
) -> Option<bool> {
    let args_ptr = if count == 0 {
        builder.ins().iconst(state.ptr_ty, 0)
    } else {
        let slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            u32::from(count) * 8,
            3,
        ));
        let ptr = builder.ins().stack_addr(state.ptr_ty, slot, 0);
        for i in 0..count {
            let v = state.read_reg(builder, base.saturating_add(i), pc)?;
            builder
                .ins()
                .store(MemFlagsData::trusted(), v, ptr, i32::from(i) * 8);
        }
        ptr
    };
    let count_v = imm32(builder, u32::from(count));
    // Pass `is_template` in the 4th (previously unused `_pc`) argument slot.
    let flags_v = imm32(builder, u32::from(is_template));
    let out = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, concat_n),
        state.sigs.concat_n,
        &[state.ctx_ptr, args_ptr, count_v, flags_v],
    )?;
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

/// Lowers `OpCode::New`.
#[allow(clippy::too_many_arguments)]
fn emit_construct(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    callee: u16,
    base: u16,
    argc: u16,
) -> Option<bool> {
    use crate::jit::runtime::DirectCallTarget;

    let callee_v = state.read_reg(builder, callee, pc)?;
    let mut arg_vals = Vec::with_capacity(argc as usize);
    for i in 0..argc {
        arg_vals.push(state.read_reg(builder, base + i, pc)?);
    }

    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();

    // Fast path 0: direct built-in `new Map()` and `new Array(x)`.
    if argc == 0 {
        let map_blk = builder.create_block();
        let next_blk = builder.create_block();
        let b_off = (offset_of!(JitContext, builtin_fn_bits)
            + crate::ic::BuiltinId::MapCtor.index() * 8) as i32;
        let expected_bits =
            builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
        let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
        let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
        let is_map = builder.ins().band(nonzero, eq);
        builder.ins().brif(is_map, map_blk, &[], next_blk, &[]);

        builder.switch_to_block(map_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        state.store_resume_pc_imm(builder, pc);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, new_map_0));
        let call_inst =
            builder
                .ins()
                .call_indirect(state.sigs.new_object, fn_ptr, &[state.ctx_ptr]);
        let ret = *builder.inst_results(call_inst).first()?;
        state.reload_fuel(builder);
        state.reload_fast_meta(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        builder.def_var(state.tmp_i64, ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(next_blk);
    } else if argc == 1 {
        let arr_blk = builder.create_block();
        let next_blk = builder.create_block();
        let b_off = (offset_of!(JitContext, builtin_fn_bits)
            + crate::ic::BuiltinId::ArrayCtor.index() * 8) as i32;
        let expected_bits =
            builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), state.ctx_ptr, b_off);
        let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
        let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
        let is_arr = builder.ins().band(nonzero, eq);
        builder.ins().brif(is_arr, arr_blk, &[], next_blk, &[]);

        builder.switch_to_block(arr_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        state.flush_fuel(builder);
        state.store_resume_pc_imm(builder, pc);
        let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, new_array_1));
        let call_inst = builder.ins().call_indirect(
            state.sigs.typeof_val,
            fn_ptr,
            &[state.ctx_ptr, arg_vals[0]],
        );
        let ret = *builder.inst_results(call_inst).first()?;
        state.reload_fuel(builder);
        state.reload_fast_meta(builder);
        state.check_helper_error_flushed(builder, pc + 1);
        builder.def_var(state.tmp_i64, ret);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(next_blk);
    }

    // Fast path: monomorphic `ConstructIc` hit with inline nursery allocation.
    let ic_opt = state
        .proto
        .construct_ic(pc)
        .filter(|ic| ic.has_proto_target())
        .cloned();
    // Prefer Fast Path 1 (match callee by `proto_id` and read `prototype`
    // dynamically from the constructor function cell) whenever the constructor
    // is non-derived and fits in inline slots. This survives both reloads and
    // repeated `class P { ... }` evaluations that create distinct closures and
    // `.prototype` objects sharing the same `proto_id`.
    if let Some(ic) = ic_opt.as_ref()
        && !ic.is_derived
        && usize::from(ic.learned_slot_cap) <= INLINE_PROP_SLOTS
    {
        crate::jit::record_embedded_proto_id(
            &mut state.embedded_proto_ids.borrow_mut(),
            ic.proto_id,
        );
        let (_fn_off, fn_hdr) =
            emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
        let fn_proto_id = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
        let pid_ok = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, fn_proto_id, i64::from(ic.proto_id));
        let fn_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
        let direct_bit = builder
            .ins()
            .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
        let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
        let super_ctor_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            fn_hdr,
            super::FN_SUPER_CTOR_OFFSET,
        );
        let is_non_derived = builder.ins().icmp_imm_s(IntCC::Equal, super_ctor_idx, 0);
        let props_bag_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            fn_hdr,
            super::FN_PROTOTYPE_OFFSET + 4,
        );
        let fn_state =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
        let fn_realm_idx = builder
            .ins()
            .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
        let ctx_realm_idx = load_ctx_word(
            builder,
            state,
            types::I32,
            offset_of!(JitContext, realm_index),
        );
        let same_realm = builder
            .ins()
            .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
        let fn_ok1 = builder.ins().band(pid_ok, is_direct);
        let fn_ok2 = builder.ins().band(is_non_derived, same_realm);
        let fn_ok = builder.ins().band(fn_ok1, fn_ok2);
        let ic_proto_blk = builder.create_block();
        builder.ins().brif(fn_ok, ic_proto_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_proto_blk);
        let proto_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            fn_hdr,
            super::FN_PROTOTYPE_OFFSET,
        );
        let has_proto = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_idx, 0);
        let ic_check_target_blk = builder.create_block();
        builder
            .ins()
            .brif(has_proto, ic_check_target_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_check_target_blk);
        let dt_len = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_len),
        );
        let proto_idx_v = builder.ins().iconst(state.ptr_ty, i64::from(ic.proto_id));
        let in_bounds = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
        let ic_load_dt_blk = builder.create_block();
        builder
            .ins()
            .brif(in_bounds, ic_load_dt_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_load_dt_blk);
        let dt_ptr = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_ptr),
        );
        let dt_stride = builder
            .ins()
            .iconst(state.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
        let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
        let target_ptr = builder.ins().iadd(dt_ptr, dt_off);
        let ctor_fn_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, construct_fn_ptr) as i32,
        );
        let plain_fn_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, fn_ptr) as i32,
        );
        let has_ctor = builder.ins().icmp_imm_s(IntCC::NotEqual, ctor_fn_ptr, 0);
        // For ES6 class constructors (`fn_ptr == 0` with `construct_fn_ptr != 0`),
        // `.prototype` is non-writable and non-configurable, so `props_bag_idx != 0`
        // cannot shadow it with an accessor or primitive. For plain functions, require
        // `props_bag_idx == 0`.
        let no_props_bag = builder.ins().icmp_imm_s(IntCC::Equal, props_bag_idx, 0);
        let is_class_ctor = builder.ins().icmp_imm_s(IntCC::Equal, plain_fn_ptr, 0);
        let props_ok = builder.ins().bor(no_props_bag, is_class_ctor);
        let target_ok = builder.ins().band(has_ctor, props_ok);
        let ic_check_proto_cell_blk = builder.create_block();
        builder
            .ins()
            .brif(target_ok, ic_check_proto_cell_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_check_proto_cell_blk);
        // Ensure `proto_idx` points to a live `HeapKind::Object` cell.
        let proto_hdr = super::emit_arena_hdr(builder, state, proto_idx);
        let proto_kind = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), proto_hdr, 4);
        let proto_state = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), proto_hdr, 5);
        let proto_is_obj =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, proto_kind, i64::from(HeapKind::Object as u8));
        let proto_is_live = builder.ins().icmp_imm_s(
            IntCC::NotEqual,
            proto_state,
            i64::from(CellState::Free as u8),
        );
        let proto_cell_ok = builder.ins().band(proto_is_obj, proto_is_live);
        let ic_alloc_blk = builder.create_block();
        builder
            .ins()
            .brif(proto_cell_ok, ic_alloc_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_alloc_blk);
        let proto_word = builder.ins().uextend(types::I64, proto_idx);
        #[cfg(feature = "ic-check")]
        {
            let tag = builder
                .ins()
                .iconst(types::I64, ((OBJECT_HANDLE_PREFIX as u64) << 32) as i64);
            let proto_bits = builder.ins().bor(tag, proto_word);
            emit_ic_check_construct(builder, state, callee_v, ic.proto_id, proto_bits, pc, 0);
        }
        let inst_val = emit_inline_object_with_proto(
            builder,
            state,
            ic.initial_shape.0,
            Some(proto_word),
            &[],
            slow_blk,
        )?;
        super::emit_direct_call_sequence_ext(
            builder,
            state,
            pc,
            callee_v,
            inst_val,
            &arg_vals,
            None,
            Some(ic.proto_id),
            true,
            true,
            false,
            slow_blk,
            done_blk,
        )?;
    } else if let Some(ic) = ic_opt.filter(crate::ic::ConstructIc::is_valid)
        && ic.prototype_idx() != 0
        && let Some(guard) = ic.cell.as_ref()
    {
        crate::jit::record_embedded_proto_id(
            &mut state.embedded_proto_ids.borrow_mut(),
            ic.proto_id,
        );
        let callee_match = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, callee_v, ic.callee_bits as i64);
        let cell_ptr = builder
            .ins()
            .iconst(state.ptr_ty, guard.version_ptr() as i64);
        let cur_ver = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
        let ver_match = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
        state.record_validity_cell(guard);
        let ic_ok = builder.ins().band(callee_match, ver_match);
        let ic_check_target_blk = builder.create_block();
        builder
            .ins()
            .brif(ic_ok, ic_check_target_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_check_target_blk);
        let dt_len = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_len),
        );
        let proto_idx_v = builder.ins().iconst(state.ptr_ty, i64::from(ic.proto_id));
        let in_bounds = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
        let ic_load_dt_blk = builder.create_block();
        builder
            .ins()
            .brif(in_bounds, ic_load_dt_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_load_dt_blk);
        let dt_ptr = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_ptr),
        );
        let dt_stride = builder
            .ins()
            .iconst(state.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
        let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
        let target_ptr = builder.ins().iadd(dt_ptr, dt_off);
        let ctor_fn_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, construct_fn_ptr) as i32,
        );
        let has_ctor = builder.ins().icmp_imm_s(IntCC::NotEqual, ctor_fn_ptr, 0);
        let ic_alloc_blk = builder.create_block();
        builder
            .ins()
            .brif(has_ctor, ic_alloc_blk, &[], slow_blk, &[]);

        builder.switch_to_block(ic_alloc_blk);
        let inst_val = if ic.is_derived {
            builder.ins().iconst(types::I64, TAG_EMPTY)
        } else if usize::from(ic.learned_slot_cap) <= INLINE_PROP_SLOTS {
            let proto_word = builder
                .ins()
                .iconst(types::I64, i64::from(ic.prototype_idx()));
            emit_inline_object_with_proto(
                builder,
                state,
                ic.initial_shape.0,
                Some(proto_word),
                &[],
                slow_blk,
            )?
        } else {
            state.emit_flush_regs(builder, state.live_mask(pc));
            let alloc_fn =
                state.load_helper_fn(builder, offset_of!(JitHelpers, alloc_ctor_instance));
            let alloc_inst = builder.ins().call_indirect(
                state.sigs.alloc_ctor_instance,
                alloc_fn,
                &[state.ctx_ptr, callee_v],
            );
            let val = *builder.inst_results(alloc_inst).first()?;
            state.reload_fast_meta(builder);
            let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_EMPTY);
            let ic_call_blk = builder.create_block();
            builder
                .ins()
                .brif(is_empty, slow_blk, &[], ic_call_blk, &[]);
            builder.switch_to_block(ic_call_blk);
            val
        };
        super::emit_direct_call_sequence_ext(
            builder,
            state,
            pc,
            callee_v,
            inst_val,
            &arg_vals,
            None,
            Some(ic.proto_id),
            true,
            true,
            ic.is_derived,
            slow_blk,
            done_blk,
        )?;
    } else {
        let check_target_blk = builder.create_block();
        let alloc_blk = builder.create_block();
        let call_blk = builder.create_block();

        // Generic guard: callee is a direct-callable non-derived Function with a non-null `construct_fn_ptr`.
        let (_fn_off, fn_hdr) =
            emit_arena_kind_hdr(builder, state, callee_v, FUNCTION_HANDLE_PREFIX, slow_blk);
        let proto_id = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
        let fn_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
        let direct_bit = builder
            .ins()
            .band_imm_s(fn_flags, i64::from(crate::heap::FN_FLAG_DIRECT.bits()));
        let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
        let super_ctor_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            fn_hdr,
            super::FN_SUPER_CTOR_OFFSET,
        );
        let is_non_derived = builder.ins().icmp_imm_s(IntCC::Equal, super_ctor_idx, 0);
        let fn_state =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
        let fn_realm_idx = builder
            .ins()
            .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
        let ctx_realm_idx = load_ctx_word(
            builder,
            state,
            types::I32,
            offset_of!(JitContext, realm_index),
        );
        let same_realm = builder
            .ins()
            .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
        let is_direct = builder.ins().band(is_direct, is_non_derived);
        let is_direct = builder.ins().band(is_direct, same_realm);
        builder
            .ins()
            .brif(is_direct, check_target_blk, &[], slow_blk, &[]);

        builder.switch_to_block(check_target_blk);
        let dt_len = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_len),
        );
        let proto_idx_v = if state.ptr_ty == types::I32 {
            proto_id
        } else {
            builder.ins().uextend(state.ptr_ty, proto_id)
        };
        let in_bounds = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
        let load_dt_blk = builder.create_block();
        builder
            .ins()
            .brif(in_bounds, load_dt_blk, &[], slow_blk, &[]);

        builder.switch_to_block(load_dt_blk);
        let dt_ptr = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, direct_targets_ptr),
        );
        let dt_stride = builder
            .ins()
            .iconst(state.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
        let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
        let target_ptr = builder.ins().iadd(dt_ptr, dt_off);
        let ctor_fn_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, construct_fn_ptr) as i32,
        );
        let has_ctor = builder.ins().icmp_imm_s(IntCC::NotEqual, ctor_fn_ptr, 0);
        builder.ins().brif(has_ctor, alloc_blk, &[], slow_blk, &[]);

        builder.switch_to_block(alloc_blk);
        state.emit_flush_regs(builder, state.live_mask(pc));
        let alloc_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, alloc_ctor_instance));
        let alloc_inst = builder.ins().call_indirect(
            state.sigs.alloc_ctor_instance,
            alloc_fn,
            &[state.ctx_ptr, callee_v],
        );
        let inst_val = *builder.inst_results(alloc_inst).first()?;
        state.reload_fast_meta(builder);
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, inst_val, TAG_EMPTY);
        builder.ins().brif(is_empty, slow_blk, &[], call_blk, &[]);

        builder.switch_to_block(call_blk);
        super::emit_direct_call_sequence_ext(
            builder, state, pc, callee_v, inst_val, &arg_vals, None, None, false, true, false,
            slow_blk, done_blk,
        )?;
    }

    builder.switch_to_block(slow_blk);
    let args_ptr = if argc > 0 {
        let ptr = builder.ins().stack_addr(state.ptr_ty, state.args_slot?, 0);
        for (i, &v) in arg_vals.iter().enumerate() {
            builder
                .ins()
                .store(MemFlagsData::trusted(), v, ptr, (i as i32) * 8);
        }
        ptr
    } else {
        builder.ins().iconst(state.ptr_ty, 0)
    };
    let argc_v = imm32(builder, u32::from(argc));
    let pc_v = imm32(builder, pc);
    let slow_res = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, construct),
        state.sigs.construct,
        &[state.ctx_ptr, callee_v, args_ptr, argc_v, pc_v],
    )?;
    builder.def_var(state.tmp_i64, slow_res);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let final_res = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, final_res, pc + 1)?;
    Some(false)
}

/// Lowers `OpCode::SuperCall` with a monomorphic `ConstructIc` direct-call fast path.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_super_call(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    base: u16,
    argc: u16,
) -> Option<bool> {
    emit_super_call_impl(builder, state, pc, dst, Some((base, argc)))
}

/// Lowers `OpCode::SuperCallForward` by forwarding the current frame's raw argument slice
/// (`cur_args_base`, `cur_argc`) through the monomorphic `ConstructIc` direct-call fast path.
pub(super) fn emit_super_call_forward(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
) -> Option<bool> {
    emit_super_call_impl(builder, state, pc, dst, None)
}

#[allow(clippy::too_many_arguments)]
fn emit_super_call_impl(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    static_args: Option<(u16, u16)>,
) -> Option<bool> {
    use crate::jit::runtime::{DirectCallTarget, JitFrame, SINGLE_OP_BAILOUT, SINGLE_OP_RETURN};
    use crate::vm::{FRAME_NEW_TARGET_IS_CALLEE, FrameStackRaw, NO_EXTRAS};

    let ic_opt = state
        .proto
        .construct_ic(pc)
        .filter(|ic| {
            ic.is_valid()
                && !ic.is_derived
                && ic.callee_idx() != 0
                && ic.prototype_idx() != 0
                && usize::from(ic.learned_slot_cap) <= INLINE_PROP_SLOTS
        })
        .cloned();
    let Some(ic) = ic_opt else {
        return super::emit_single_op_fallback(builder, state, pc, Some(dst));
    };
    let Some(guard) = ic.cell.as_ref() else {
        return super::emit_single_op_fallback(builder, state, pc, Some(dst));
    };
    if static_args.is_none()
        && (state.lookup_callee)(ic.proto_id)
            .is_some_and(|v| (v.proto.call_flags & crate::bytecode::CALL_FLAG_UNESCAPED_ARGS) != 0)
    {
        return super::emit_single_op_fallback(builder, state, pc, Some(dst));
    }

    let mut arg_vals = Vec::new();
    if let Some((base, argc)) = static_args {
        arg_vals.reserve(argc as usize);
        for i in 0..argc {
            arg_vals.push(state.read_reg(builder, base + i, pc)?);
        }
    }

    crate::jit::record_embedded_proto_id(&mut state.embedded_proto_ids.borrow_mut(), ic.proto_id);

    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();

    // 1. Guard `this_bits == TAG_EMPTY` and constructor validity cell.
    let cur_this = load_ctx_word(
        builder,
        state,
        types::I64,
        offset_of!(JitContext, this_bits),
    );
    let this_empty = builder.ins().icmp_imm_s(IntCC::Equal, cur_this, TAG_EMPTY);
    let cell_ptr = builder
        .ins()
        .iconst(state.ptr_ty, guard.version_ptr() as i64);
    let cur_ver = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
    let ver_ok = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, cur_ver, guard.version as i64);
    state.record_validity_cell(guard);
    let ok1 = builder.ins().band(this_empty, ver_ok);
    let check_frame_blk = builder.create_block();
    builder.ins().brif(ok1, check_frame_blk, &[], slow_blk, &[]);

    // 2. Load active frame and guard `extras == NO_EXTRAS` and `FRAME_NEW_TARGET_IS_CALLEE`.
    builder.switch_to_block(check_frame_blk);
    let frame_stack = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, frame_stack),
    );
    let frame_idx_v = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, frame_idx),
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
    let extras = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        jf_entry,
        offset_of!(JitFrame, extras) as i32,
    );
    let no_extras = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, extras, i64::from(NO_EXTRAS as i32));
    let flags = builder.ins().load(
        types::I16,
        MemFlagsData::trusted(),
        jf_entry,
        offset_of!(JitFrame, flags) as i32,
    );
    let nt_bit = builder
        .ins()
        .band_imm_s(flags, i64::from(FRAME_NEW_TARGET_IS_CALLEE));
    let nt_is_callee = builder.ins().icmp_imm_s(IntCC::NotEqual, nt_bit, 0);
    let frame_ok = builder.ins().band(no_extras, nt_is_callee);
    let check_callee_blk = builder.create_block();
    builder
        .ins()
        .brif(frame_ok, check_callee_blk, &[], slow_blk, &[]);

    // 3. Guard `active_callee.[[Prototype]] == ic.callee_idx()` and
    //    `active_callee.prototype == ic.prototype_idx()`.
    builder.switch_to_block(check_callee_blk);
    let active_callee = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        jf_entry,
        offset_of!(JitFrame, callee) as i32,
    );
    let (_fn_off, active_fn_hdr) = emit_arena_kind_hdr(
        builder,
        state,
        active_callee,
        FUNCTION_HANDLE_PREFIX,
        slow_blk,
    );
    let parent_proto_idx =
        builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), active_fn_hdr, 8);
    let parent_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::Equal, parent_proto_idx, i64::from(ic.callee_idx()));
    let nt_proto_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        active_fn_hdr,
        super::FN_PROTOTYPE_OFFSET,
    );
    let nt_proto_ok =
        builder
            .ins()
            .icmp_imm_s(IntCC::Equal, nt_proto_idx, i64::from(ic.prototype_idx()));
    let ctor_ok = builder.ins().band(parent_ok, nt_proto_ok);
    let check_dt_blk = builder.create_block();
    builder
        .ins()
        .brif(ctor_ok, check_dt_blk, &[], slow_blk, &[]);

    // 4. Guard `ic.proto_id` has a non-null `construct_fn_ptr`.
    builder.switch_to_block(check_dt_blk);
    let dt_len = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, direct_targets_len),
    );
    let proto_idx_v = builder.ins().iconst(state.ptr_ty, i64::from(ic.proto_id));
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
    let load_dt_blk = builder.create_block();
    builder
        .ins()
        .brif(in_bounds, load_dt_blk, &[], slow_blk, &[]);

    builder.switch_to_block(load_dt_blk);
    let dt_ptr = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, direct_targets_ptr),
    );
    let dt_stride = builder
        .ins()
        .iconst(state.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
    let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
    let target_ptr = builder.ins().iadd(dt_ptr, dt_off);
    let ctor_fn_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        target_ptr,
        offset_of!(DirectCallTarget, construct_fn_ptr) as i32,
    );
    let has_ctor = builder.ins().icmp_imm_s(IntCC::NotEqual, ctor_fn_ptr, 0);
    let alloc_blk = builder.create_block();
    builder.ins().brif(has_ctor, alloc_blk, &[], slow_blk, &[]);

    // 5. Allocate inline in nursery with `nt_proto` and call parent constructor directly.
    builder.switch_to_block(alloc_blk);
    let proto_word = builder
        .ins()
        .iconst(types::I64, i64::from(ic.prototype_idx()));
    let inst_val = emit_inline_object_with_proto(
        builder,
        state,
        ic.initial_shape.0,
        Some(proto_word),
        &[],
        slow_blk,
    )?;
    let dyn_args = if static_args.is_none() {
        let rs_base = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, reg_stack_base_ptr),
        );
        let args_base = load_ctx_word(
            builder,
            state,
            state.ptr_ty,
            offset_of!(JitContext, cur_args_base),
        );
        let cur_argc = load_ctx_word(builder, state, types::I32, offset_of!(JitContext, cur_argc));
        let args_off = builder.ins().ishl_imm_s(args_base, 3);
        let src_args_ptr = builder.ins().iadd(rs_base, args_off);
        Some((src_args_ptr, cur_argc))
    } else {
        None
    };
    let parent_ctor_v = builder.ins().iconst(types::I64, ic.callee_bits as i64);
    super::emit_direct_call_sequence_ext(
        builder,
        state,
        pc,
        parent_ctor_v,
        inst_val,
        &arg_vals,
        dyn_args,
        Some(ic.proto_id),
        true,
        true,
        false,
        slow_blk,
        done_blk,
    )?;

    // Slow path: run `OpCode::SuperCall` via `exec_single_op`.
    builder.switch_to_block(slow_blk);
    state.emit_flush_regs(builder, state.live_mask(pc));
    state.flush_fuel(builder);
    let fn_ptr = state.load_helper_fn(builder, offset_of!(JitHelpers, exec_single_op));
    let pc_v = imm32(builder, pc);
    let inst =
        builder
            .ins()
            .call_indirect(state.sigs.exec_single_op, fn_ptr, &[state.ctx_ptr, pc_v]);
    let status = *builder.inst_results(inst).first()?;
    state.reload_fuel(builder);
    let is_bail = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_BAILOUT));
    let bail_bb = builder.create_block();
    builder.set_cold_block(bail_bb);
    let check_ret_bb = builder.create_block();
    builder.ins().brif(is_bail, bail_bb, &[], check_ret_bb, &[]);

    builder.switch_to_block(bail_bb);
    builder.seal_block(bail_bb);
    let rpc = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, resume_pc) as i32,
    );
    builder
        .ins()
        .jump(state.bailout_block, &[BlockArg::Value(rpc)]);

    builder.switch_to_block(check_ret_bb);
    builder.seal_block(check_ret_bb);
    let is_ret = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_RETURN));
    let ret_bb = builder.create_block();
    let cont_bb = builder.create_block();
    builder.ins().brif(is_ret, ret_bb, &[], cont_bb, &[]);

    builder.switch_to_block(ret_bb);
    builder.seal_block(ret_bb);
    state.flush_exit_state(builder);
    let ok_code = builder
        .ins()
        .iconst(types::I32, i64::from(super::JIT_STATUS_OK_INT));
    builder.ins().return_(&[ok_code]);

    builder.switch_to_block(cont_bb);
    builder.seal_block(cont_bb);
    state.check_helper_error_flushed(builder, pc + 1);
    state.reload_fast_meta(builder);
    let regs_ptr = load_ctx_word(
        builder,
        state,
        state.ptr_ty,
        offset_of!(JitContext, regs_ptr),
    );
    let slow_res = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        regs_ptr,
        (usize::from(dst) * 8) as i32,
    );
    builder.def_var(state.tmp_i64, slow_res);
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    let final_res = builder.use_var(state.tmp_i64);
    state.write_reg(builder, dst, final_res, pc + 1)?;
    Some(false)
}

/// Lowers `OpCode::IteratorNext`.
///
/// In a compiler-emitted `for-of` head, a built-in iterator writes `done` and
/// `value` straight to their registers and skips the two property reads, so no
/// result object exists. Any other iterator stores the object in `dst`.
#[allow(clippy::too_many_arguments)]
fn emit_iterator_next(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    blocks: &[Option<Block>],
    dst: u16,
    iter: u16,
    val: u16,
) -> Option<bool> {
    let iter_v = state.read_reg(builder, iter, pc)?;
    let input_v = state.read_reg(builder, val, pc)?;
    let site =
        Vm::match_for_of_at_loop_start(&state.proto.code, &state.proto.constants, pc as usize)
            .filter(|s| {
                blocks.get(s.after_pc as usize).copied().flatten().is_some()
                    && blocks.get(s.done_pc as usize).copied().flatten().is_some()
            });
    let Some(site) = site else {
        let out_slot =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        let out_ptr = builder.ins().stack_addr(state.ptr_ty, out_slot, 0);
        let unboxed = imm32(builder, 0);
        let pc_v = imm32(builder, pc);
        let _status = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, iterator_next),
            state.sigs.iterator_next,
            &[state.ctx_ptr, iter_v, input_v, out_ptr, unboxed, pc_v],
        )?;
        let out = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), out_ptr, 0);
        state.write_reg(builder, dst, out, pc + 1)?;
        return Some(false);
    };

    let undef_val = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let slow_block = builder.create_block();
    builder.append_block_param(slow_block, types::I64);
    builder.set_cold_block(slow_block);
    let unboxed_block = builder.create_block();
    builder.append_block_param(unboxed_block, types::I64);
    builder.append_block_param(unboxed_block, types::I8);
    let object_block = builder.create_block();
    let table_block = builder.create_block();

    if let Some(slot) = state.fast_iter(iter) {
        let kind = builder.use_var(slot.kind_var);
        let is_fast = builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 0);
        let fast_dispatch = builder.create_block();
        builder
            .ins()
            .brif(is_fast, fast_dispatch, &[], table_block, &[]);

        builder.switch_to_block(fast_dispatch);
        let src_v = builder.use_var(slot.arr_var);
        let cur_idx = builder.use_var(slot.idx_var);
        let intact_ptr = builder.ins().load(
            state.ptr_ty,
            MemFlagsData::trusted(),
            state.ctx_ptr,
            offset_of!(JitContext, iteration_intact_ptr) as i32,
        );
        let intact = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), intact_ptr, 0);
        let mat_block = builder.create_block();
        builder.set_cold_block(mat_block);
        let arr_fast = builder.create_block();
        let coll_fast = builder.create_block();
        let is_arr_kind = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, kind, i64::from(FAST_ITER_ARRAY));
        builder
            .ins()
            .brif(is_arr_kind, arr_fast, &[], coll_fast, &[]);

        // Fast Array index loop: zero iterator object, zero result object, pure register cursor.
        builder.switch_to_block(arr_fast);
        let arr_bit = builder
            .ins()
            .band_imm_s(intact, i64::from(Vm::ITER_INTACT_ARRAY));
        let arr_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_bit, 0);
        let arr_hdr_blk = builder.create_block();
        builder
            .ins()
            .brif(arr_intact, arr_hdr_blk, &[], mat_block, &[]);

        builder.switch_to_block(arr_hdr_blk);
        let (_arr_off, arr_hdr) =
            emit_arena_kind_hdr(builder, state, src_v, ARRAY_HANDLE_PREFIX, mat_block);
        let arr_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
        let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
        let len_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, arr_len, i64::from(u32::MAX as i32));
        let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
        let dense_ok = builder.ins().band(is_arr, len_ok);
        let dense_ok = builder.ins().band(dense_ok, ptr_ok);
        let arr_bounds = builder.create_block();
        builder
            .ins()
            .brif(dense_ok, arr_bounds, &[], mat_block, &[]);

        builder.switch_to_block(arr_bounds);
        let in_bounds = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, cur_idx, arr_len);
        let arr_load = builder.create_block();
        let arr_done = builder.create_block();
        builder.ins().brif(in_bounds, arr_load, &[], arr_done, &[]);

        builder.switch_to_block(arr_done);
        let done_one = builder.ins().iconst(types::I8, 1);
        builder.ins().jump(
            unboxed_block,
            &[BlockArg::Value(undef_val), BlockArg::Value(done_one)],
        );

        builder.switch_to_block(arr_load);
        let idx_ptr = if state.ptr_ty == types::I32 {
            cur_idx
        } else {
            builder.ins().uextend(state.ptr_ty, cur_idx)
        };
        let elem_off = builder.ins().ishl_imm_s(idx_ptr, 3);
        let elem_ptr = builder.ins().iadd(data_ptr, elem_off);
        let elem = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
        let hole = builder.ins().iconst(types::I64, TAG_EMPTY);
        let not_hole = builder.ins().icmp(IntCC::NotEqual, elem, hole);
        let arr_commit = builder.create_block();
        builder
            .ins()
            .brif(not_hole, arr_commit, &[], mat_block, &[]);

        builder.switch_to_block(arr_commit);
        let next_idx = builder.ins().iadd_imm_s(cur_idx, 1);
        builder.def_var(slot.idx_var, next_idx);
        let done_zero = builder.ins().iconst(types::I8, 0);
        builder.ins().jump(
            unboxed_block,
            &[BlockArg::Value(elem), BlockArg::Value(done_zero)],
        );

        // Fast Map / Set step: zero iterator object, zero result object, inline Map pair.
        builder.switch_to_block(coll_fast);
        let is_map = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, kind, i64::from(FAST_ITER_MAP));
        let map_mask = builder
            .ins()
            .iconst(types::I8, i64::from(Vm::ITER_INTACT_MAP));
        let set_mask = builder
            .ins()
            .iconst(types::I8, i64::from(Vm::ITER_INTACT_SET));
        let need_mask = builder.ins().select(is_map, map_mask, set_mask);
        let coll_bit = builder.ins().band(intact, need_mask);
        let coll_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, coll_bit, 0);
        let coll_step = builder.create_block();
        builder
            .ins()
            .brif(coll_intact, coll_step, &[], mat_block, &[]);

        builder.switch_to_block(coll_step);
        let idx_slot =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 4, 2));
        let out_slot =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        let idx_slot_ptr = builder.ins().stack_addr(state.ptr_ty, idx_slot, 0);
        let out_slot_ptr = builder.ins().stack_addr(state.ptr_ty, out_slot, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), cur_idx, idx_slot_ptr, 0);
        let kind_u32 = builder.ins().uextend(types::I32, kind);
        let pc_v = imm32(builder, pc);
        let coll_status = call_helper(
            builder,
            state,
            pc,
            offset_of!(JitHelpers, collection_iter_next),
            state.sigs.collection_iter_next,
            &[
                state.ctx_ptr,
                kind_u32,
                src_v,
                idx_slot_ptr,
                out_slot_ptr,
                pc_v,
            ],
        )?;
        let is_coll_slow =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, coll_status, i64::from(ITER_STEP_OBJECT));
        let coll_ok = builder.create_block();
        builder
            .ins()
            .brif(is_coll_slow, mat_block, &[], coll_ok, &[]);

        builder.switch_to_block(coll_ok);
        let next_coll_idx =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), idx_slot_ptr, 0);
        let coll_out = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), out_slot_ptr, 0);
        builder.def_var(slot.idx_var, next_coll_idx);
        let coll_done =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, coll_status, i64::from(ITER_STEP_DONE));
        builder.ins().jump(
            unboxed_block,
            &[BlockArg::Value(coll_out), BlockArg::Value(coll_done)],
        );

        // Cold materialization: turn `(kind, src_v, cur_idx)` into a real `JsIterator`.
        builder.switch_to_block(mat_block);
        let mat_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, materialize_iter));
        let mat_kind = builder.ins().uextend(types::I32, kind);
        let mat_call = builder.ins().call_indirect(
            state.sigs.materialize_iter,
            mat_fn,
            &[state.ctx_ptr, mat_kind, src_v, cur_idx],
        );
        let mat_iter = *builder.inst_results(mat_call).first()?;
        let zero_i8 = builder.ins().iconst(types::I8, 0);
        builder.def_var(slot.kind_var, zero_i8);
        state.write_reg(builder, slot.iter_reg, mat_iter, pc)?;
        builder.ins().jump(slow_block, &[BlockArg::Value(mat_iter)]);
    } else {
        builder.ins().jump(table_block, &[]);
    }

    builder.switch_to_block(table_block);
    // Inline fast path: `GetIterator` already decided fast vs generic once at loop entry.
    // Use the direct-mapped `FastArrayIter` cursor + dense `FAST_META_ARRAY` load;
    // holes (`TAG_EMPTY`) and arrays that gain a property bag (`FAST_META_SLOW`)
    // fall back to `jit_iterator_next` for `Get(array, index)`.
    let table_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, fast_array_iters_ptr) as i32,
    );
    let iter_idx = builder
        .ins()
        .band_imm_s(iter_v, (FAST_ARRAY_ITER_SLOTS - 1) as i64);
    let iter_idx_ptr = if state.ptr_ty == types::I32 {
        builder.ins().ireduce(types::I32, iter_idx)
    } else {
        iter_idx
    };
    let entry_size = builder
        .ins()
        .iconst(state.ptr_ty, std::mem::size_of::<FastArrayIter>() as i64);
    let entry_off = builder.ins().imul(iter_idx_ptr, entry_size);
    let entry_ptr = builder.ins().iadd(table_ptr, entry_off);
    let slot_iter = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        entry_ptr,
        offset_of!(FastArrayIter, iter_bits) as i32,
    );
    let slot_hit = builder.ins().icmp(IntCC::Equal, slot_iter, iter_v);
    let check_arr_block = builder.create_block();
    builder.ins().brif(
        slot_hit,
        check_arr_block,
        &[],
        slow_block,
        &[BlockArg::Value(iter_v)],
    );

    builder.switch_to_block(check_arr_block);
    let arr_v = builder.ins().load(
        types::I64,
        MemFlagsData::trusted(),
        entry_ptr,
        offset_of!(FastArrayIter, array_bits) as i32,
    );
    let cur_idx = builder.ins().load(
        types::I32,
        MemFlagsData::trusted(),
        entry_ptr,
        offset_of!(FastArrayIter, index) as i32,
    );
    let slow_from_table = builder.create_block();
    builder.set_cold_block(slow_from_table);
    let (_arr_off, arr_hdr) =
        emit_arena_kind_hdr(builder, state, arr_v, ARRAY_HANDLE_PREFIX, slow_from_table);
    let arr_len = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), arr_hdr, 12);
    let (is_arr, data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
    let len_ok = builder
        .ins()
        .icmp_imm_s(IntCC::NotEqual, arr_len, i64::from(u32::MAX as i32));
    let ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
    let dense_ok = builder.ins().band(is_arr, len_ok);
    let dense_ok = builder.ins().band(dense_ok, ptr_ok);
    let bounds_block = builder.create_block();
    builder.ins().brif(
        dense_ok,
        bounds_block,
        &[],
        slow_block,
        &[BlockArg::Value(iter_v)],
    );

    builder.switch_to_block(bounds_block);
    let in_bounds = builder
        .ins()
        .icmp(IntCC::UnsignedLessThan, cur_idx, arr_len);
    let load_elem_block = builder.create_block();
    let inline_done_block = builder.create_block();
    builder
        .ins()
        .brif(in_bounds, load_elem_block, &[], inline_done_block, &[]);

    builder.switch_to_block(inline_done_block);
    let done_one = builder.ins().iconst(types::I8, 1);
    builder.ins().jump(
        unboxed_block,
        &[BlockArg::Value(undef_val), BlockArg::Value(done_one)],
    );

    builder.switch_to_block(load_elem_block);
    let idx_ptr = if state.ptr_ty == types::I32 {
        cur_idx
    } else {
        builder.ins().uextend(state.ptr_ty, cur_idx)
    };
    let elem_off = builder.ins().ishl_imm_s(idx_ptr, 3);
    let elem_ptr = builder.ins().iadd(data_ptr, elem_off);
    let elem = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
    let hole = builder.ins().iconst(types::I64, TAG_EMPTY);
    let not_hole = builder.ins().icmp(IntCC::NotEqual, elem, hole);
    let commit_block = builder.create_block();
    builder.ins().brif(
        not_hole,
        commit_block,
        &[],
        slow_block,
        &[BlockArg::Value(iter_v)],
    );

    builder.switch_to_block(commit_block);
    let next_idx = builder.ins().iadd_imm_s(cur_idx, 1);
    builder.ins().store(
        MemFlagsData::trusted(),
        next_idx,
        entry_ptr,
        offset_of!(FastArrayIter, index) as i32,
    );
    let done_zero = builder.ins().iconst(types::I8, 0);
    builder.ins().jump(
        unboxed_block,
        &[BlockArg::Value(elem), BlockArg::Value(done_zero)],
    );

    // Slow path: call `jit_iterator_next`.
    builder.switch_to_block(slow_from_table);
    builder.ins().jump(slow_block, &[BlockArg::Value(iter_v)]);

    builder.switch_to_block(slow_block);
    let slow_iter_v = *builder.block_params(slow_block).first()?;
    let out_slot =
        builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
    let out_ptr = builder.ins().stack_addr(state.ptr_ty, out_slot, 0);
    let unboxed = imm32(builder, 1);
    let pc_v = imm32(builder, pc);
    let status = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, iterator_next),
        state.sigs.iterator_next,
        &[state.ctx_ptr, slow_iter_v, input_v, out_ptr, unboxed, pc_v],
    )?;
    let out = builder
        .ins()
        .load(types::I64, MemFlagsData::trusted(), out_ptr, 0);
    let is_object = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(ITER_STEP_OBJECT));
    let slow_unboxed_block = builder.create_block();
    builder.set_cold_block(slow_unboxed_block);
    builder
        .ins()
        .brif(is_object, object_block, &[], slow_unboxed_block, &[]);

    builder.switch_to_block(slow_unboxed_block);
    let slow_done = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, status, i64::from(ITER_STEP_DONE));
    builder.ins().jump(
        unboxed_block,
        &[BlockArg::Value(out), BlockArg::Value(slow_done)],
    );

    builder.switch_to_block(unboxed_block);
    let value = builder.block_params(unboxed_block)[0];
    let done = builder.block_params(unboxed_block)[1];
    let done_bits = state.box_bool(builder, done);
    state.write_reg(builder, site.done_reg, done_bits, site.after_pc)?;
    state.clear_local_const_smi(site.done_reg);
    let val_write_blk = builder.create_block();
    let done_exit_blk = builder.create_block();
    builder
        .ins()
        .brif(done, done_exit_blk, &[], val_write_blk, &[]);

    builder.switch_to_block(val_write_blk);
    state.write_reg(builder, site.val_reg, value, site.after_pc)?;
    state.clear_local_const_smi(site.val_reg);
    state.flush_and_clear_local_f64(builder);
    let zero_done = builder.ins().iconst(types::I8, 0);
    emit_cond_branch_with_loop_edges(
        builder,
        state,
        site.after_pc - 1,
        blocks,
        blocks.get(site.after_pc as usize).copied().flatten(),
        zero_done,
        true,
        site.done_pc,
    )?;

    builder.switch_to_block(done_exit_blk);
    state.flush_and_clear_local_f64(builder);
    let one_done = builder.ins().iconst(types::I8, 1);
    emit_cond_branch_with_loop_edges(
        builder,
        state,
        site.after_pc - 1,
        blocks,
        blocks.get(site.after_pc as usize).copied().flatten(),
        one_done,
        true,
        site.done_pc,
    )?;

    builder.switch_to_block(object_block);
    state.write_reg(builder, dst, out, pc + 1)?;
    Some(false)
}

/// Zero-allocation `GetIterator` fast path for ordinary dense arrays, `Map`, and `Set`.
fn emit_get_iterator(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    src: u16,
    is_async: bool,
) -> Option<bool> {
    if is_async {
        return emit_runtime_op(
            builder,
            state,
            pc,
            RuntimeOp::GetIterator,
            1,
            Some(src),
            None,
            Some(dst),
        );
    }
    let Some(slot) = state.fast_iter(dst) else {
        return emit_runtime_op(
            builder,
            state,
            pc,
            RuntimeOp::GetIterator,
            0,
            Some(src),
            None,
            Some(dst),
        );
    };
    let src_v = state.read_reg(builder, src, pc)?;

    let arr_blk = builder.create_block();
    let map_or_set_blk = builder.create_block();
    let set_blk = builder.create_block();
    let slow_blk = builder.create_block();
    builder.set_cold_block(slow_blk);
    let hit_blk = builder.create_block();
    builder.append_block_param(hit_blk, types::I8);
    let done_blk = builder.create_block();

    let intact_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, iteration_intact_ptr) as i32,
    );
    let intact = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), intact_ptr, 0);
    let prefix = builder.ins().ushr_imm_u(src_v, 32);
    let is_arr_prefix = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
    builder
        .ins()
        .brif(is_arr_prefix, arr_blk, &[], map_or_set_blk, &[]);

    builder.switch_to_block(arr_blk);
    let arr_bit = builder
        .ins()
        .band_imm_s(intact, i64::from(Vm::ITER_INTACT_ARRAY));
    let arr_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_bit, 0);
    let arr_hdr_blk = builder.create_block();
    builder
        .ins()
        .brif(arr_intact, arr_hdr_blk, &[], slow_blk, &[]);

    builder.switch_to_block(arr_hdr_blk);
    let (_arr_off, arr_hdr) =
        emit_arena_kind_hdr(builder, state, src_v, ARRAY_HANDLE_PREFIX, slow_blk);
    let (is_dense, _data_ptr) = emit_array_tag_and_data_ptr(builder, state, arr_hdr);
    let arr_kind_v = builder.ins().iconst(types::I8, i64::from(FAST_ITER_ARRAY));
    builder.ins().brif(
        is_dense,
        hit_blk,
        &[BlockArg::Value(arr_kind_v)],
        slow_blk,
        &[],
    );

    builder.switch_to_block(map_or_set_blk);
    let is_map_prefix = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, prefix, MAP_HANDLE_PREFIX);
    let map_chk = builder.create_block();
    builder
        .ins()
        .brif(is_map_prefix, map_chk, &[], set_blk, &[]);

    builder.switch_to_block(map_chk);
    let map_bit = builder
        .ins()
        .band_imm_s(intact, i64::from(Vm::ITER_INTACT_MAP));
    let map_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, map_bit, 0);
    let map_hdr_blk = builder.create_block();
    builder
        .ins()
        .brif(map_intact, map_hdr_blk, &[], slow_blk, &[]);

    builder.switch_to_block(map_hdr_blk);
    let (_map_off, map_hdr) =
        emit_arena_kind_hdr(builder, state, src_v, MAP_HANDLE_PREFIX, slow_blk);
    let map_shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), map_hdr, 0);
    let map_fast =
        builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, map_shape, i64::from(FAST_META_SLOW as i32));
    let map_kind_v = builder.ins().iconst(types::I8, i64::from(FAST_ITER_MAP));
    builder.ins().brif(
        map_fast,
        hit_blk,
        &[BlockArg::Value(map_kind_v)],
        slow_blk,
        &[],
    );

    builder.switch_to_block(set_blk);
    let is_set_prefix = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, prefix, SET_HANDLE_PREFIX);
    let set_bit = builder
        .ins()
        .band_imm_s(intact, i64::from(Vm::ITER_INTACT_SET));
    let set_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, set_bit, 0);
    let set_ok = builder.ins().band(is_set_prefix, set_intact);
    let set_hdr_blk = builder.create_block();
    builder.ins().brif(set_ok, set_hdr_blk, &[], slow_blk, &[]);

    builder.switch_to_block(set_hdr_blk);
    let (_set_off, set_hdr) =
        emit_arena_kind_hdr(builder, state, src_v, SET_HANDLE_PREFIX, slow_blk);
    let set_shape = builder
        .ins()
        .load(types::I32, MemFlagsData::trusted(), set_hdr, 0);
    let set_fast =
        builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, set_shape, i64::from(FAST_META_SLOW as i32));
    let set_kind_v = builder.ins().iconst(types::I8, i64::from(FAST_ITER_SET));
    builder.ins().brif(
        set_fast,
        hit_blk,
        &[BlockArg::Value(set_kind_v)],
        slow_blk,
        &[],
    );

    builder.switch_to_block(hit_blk);
    let kind_v = *builder.block_params(hit_blk).first()?;
    let zero_i32 = builder.ins().iconst(types::I32, 0);
    builder.def_var(slot.kind_var, kind_v);
    builder.def_var(slot.arr_var, src_v);
    builder.def_var(slot.idx_var, zero_i32);
    state.write_reg(builder, dst, src_v, pc + 1)?;
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(slow_blk);
    let zero_i8 = builder.ins().iconst(types::I8, 0);
    builder.def_var(slot.kind_var, zero_i8);
    let op_v = imm32(builder, RuntimeOp::GetIterator as u32);
    let imm_v = imm32(builder, 0);
    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    let pc_v = imm32(builder, pc);
    let slow_iter = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, runtime_op),
        state.sigs.runtime_op,
        &[state.ctx_ptr, op_v, imm_v, src_v, undef_v, pc_v],
    )?;
    state.write_reg(builder, dst, slow_iter, pc + 1)?;
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    Some(false)
}

/// Fast path for `GetPropIc(iter, "return")` on a non-allocated iterator slot.
///
/// When the corresponding `ITER_INTACT_*` bit is set and `array_props_len == 0`,
/// `.return` is guaranteed `undefined` on the entire prototype chain. Otherwise
/// materializes the real `JsIterator` before calling `get_prop`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fast_iter_get_return(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    dst: u16,
    obj: u16,
    name_idx: u16,
    ic_idx: u16,
    slot: FastIterSlot,
) -> Option<bool> {
    let kind = builder.use_var(slot.kind_var);
    let is_fast = builder.ins().icmp_imm_s(IntCC::NotEqual, kind, 0);
    let check_intact = builder.create_block();
    let mat_blk = builder.create_block();
    builder.set_cold_block(mat_blk);
    let fast_undef = builder.create_block();
    let slow_blk = builder.create_block();
    builder.append_block_param(slow_blk, types::I64);
    builder.set_cold_block(slow_blk);
    let done_blk = builder.create_block();

    let obj_v = state.read_reg(builder, obj, pc)?;
    builder.ins().brif(
        is_fast,
        check_intact,
        &[],
        slow_blk,
        &[BlockArg::Value(obj_v)],
    );

    builder.switch_to_block(check_intact);
    let intact_ptr = builder.ins().load(
        state.ptr_ty,
        MemFlagsData::trusted(),
        state.ctx_ptr,
        offset_of!(JitContext, iteration_intact_ptr) as i32,
    );
    let intact = builder
        .ins()
        .load(types::I8, MemFlagsData::trusted(), intact_ptr, 0);
    let is_arr = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, kind, i64::from(FAST_ITER_ARRAY));
    let is_map = builder
        .ins()
        .icmp_imm_s(IntCC::Equal, kind, i64::from(FAST_ITER_MAP));
    let arr_m = builder
        .ins()
        .iconst(types::I8, i64::from(Vm::ITER_INTACT_ARRAY));
    let map_m = builder
        .ins()
        .iconst(types::I8, i64::from(Vm::ITER_INTACT_MAP));
    let set_m = builder
        .ins()
        .iconst(types::I8, i64::from(Vm::ITER_INTACT_SET));
    let m23 = builder.ins().select(is_map, map_m, set_m);
    let need_m = builder.ins().select(is_arr, arr_m, m23);
    let bit = builder.ins().band(intact, need_m);
    let is_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, bit, 0);
    builder.ins().brif(is_intact, fast_undef, &[], mat_blk, &[]);

    builder.switch_to_block(fast_undef);
    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
    state.write_reg(builder, dst, undef, pc + 1)?;
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(mat_blk);
    let mat_fn = state.load_helper_fn(builder, offset_of!(JitHelpers, materialize_iter));
    let kind_u32 = builder.ins().uextend(types::I32, kind);
    let arr_v = builder.use_var(slot.arr_var);
    let idx_v = builder.use_var(slot.idx_var);
    let call = builder.ins().call_indirect(
        state.sigs.materialize_iter,
        mat_fn,
        &[state.ctx_ptr, kind_u32, arr_v, idx_v],
    );
    let mat_iter = *builder.inst_results(call).first()?;
    let zero_i8 = builder.ins().iconst(types::I8, 0);
    builder.def_var(slot.kind_var, zero_i8);
    state.write_reg(builder, slot.iter_reg, mat_iter, pc)?;
    builder.ins().jump(slow_blk, &[BlockArg::Value(mat_iter)]);

    builder.switch_to_block(slow_blk);
    let slow_iter = *builder.block_params(slow_blk).first()?;
    let name_v = imm32(builder, u32::from(name_idx));
    let ic_v = imm32(builder, u32::from(ic_idx));
    let ret_val = call_helper(
        builder,
        state,
        pc,
        offset_of!(JitHelpers, get_prop),
        state.sigs.get_prop,
        &[state.ctx_ptr, slow_iter, name_v, ic_v],
    )?;
    state.write_reg(builder, dst, ret_val, pc + 1)?;
    builder.ins().jump(done_blk, &[]);

    builder.switch_to_block(done_blk);
    Some(false)
}

/// Lowers the opcodes this module owns. Returns `None` for any other opcode.
pub(super) fn emit(
    builder: &mut FunctionBuilder<'_>,
    state: &IrState<'_>,
    pc: u32,
    op: OpCode,
    blocks: &[Option<Block>],
) -> Option<bool> {
    use RuntimeOp as R;
    match op {
        OpCode::GetPrivate {
            dst,
            obj,
            name_idx,
            ic_idx,
        } => emit_private(
            builder,
            state,
            pc,
            obj,
            name_idx,
            ic_idx,
            Private::Get { dst },
        ),
        OpCode::SetPrivate {
            obj,
            name_idx,
            val,
            ic_idx,
        } => emit_private(
            builder,
            state,
            pc,
            obj,
            name_idx,
            ic_idx,
            Private::Set { val },
        ),
        OpCode::HasPrivate {
            dst,
            obj,
            name_idx,
            ic_idx,
        } => emit_private(
            builder,
            state,
            pc,
            obj,
            name_idx,
            ic_idx,
            Private::Has { dst },
        ),
        OpCode::Instanceof { dst, a, b } => emit_instanceof(builder, state, pc, dst, a, b),
        OpCode::New {
            dst,
            callee,
            base,
            argc,
        } => emit_construct(builder, state, pc, dst, callee, base, argc),
        OpCode::IteratorNext { dst, iter, val } => {
            emit_iterator_next(builder, state, pc, blocks, dst, iter, val)
        }
        OpCode::CallSpread {
            dst,
            callee,
            args_arr,
        } => emit_call_spread(builder, state, pc, SPREAD_CALL, dst, callee, None, args_arr),
        OpCode::DirectCallSpread {
            dst,
            callee,
            args_arr,
        } => emit_call_spread(
            builder,
            state,
            pc,
            SPREAD_DIRECT_EVAL,
            dst,
            callee,
            None,
            args_arr,
        ),
        OpCode::CallMethodSpread {
            dst,
            this_reg,
            callee,
            args_arr,
        } => emit_call_spread(
            builder,
            state,
            pc,
            SPREAD_CALL,
            dst,
            callee,
            Some(this_reg),
            args_arr,
        ),
        OpCode::NewSpread {
            dst,
            callee,
            args_arr,
        } => emit_call_spread(builder, state, pc, SPREAD_NEW, dst, callee, None, args_arr),
        OpCode::GetIterator { dst, src, is_async } => {
            emit_get_iterator(builder, state, pc, dst, src, is_async)
        }
        OpCode::ToString { dst, src } => emit_to_string(builder, state, pc, dst, src),
        OpCode::ConcatN {
            dst,
            base,
            count,
            is_template,
        } => emit_concat_n(builder, state, pc, dst, base, count, is_template),
        OpCode::ArrayPush { arr, val } => {
            let arr_v = state.read_reg(builder, arr, pc)?;
            let val_v = state.read_reg(builder, val, pc)?;
            let slow_blk = builder.create_block();
            builder.set_cold_block(slow_blk);
            let done_blk = builder.create_block();
            let _ = super::emit_inline_array_push_fast(builder, state, arr_v, val_v, slow_blk);
            builder.ins().jump(done_blk, &[]);
            builder.switch_to_block(slow_blk);
            let _ = emit_runtime_op(
                builder,
                state,
                pc,
                R::ArrayPush,
                0,
                Some(arr),
                Some(val),
                None,
            )?;
            builder.ins().jump(done_blk, &[]);
            builder.switch_to_block(done_blk);
            Some(false)
        }
        OpCode::ArraySpread { arr, src } => emit_runtime_op(
            builder,
            state,
            pc,
            R::ArraySpread,
            0,
            Some(arr),
            Some(src),
            None,
        ),
        OpCode::ObjectSpread { dst, src } => emit_runtime_op(
            builder,
            state,
            pc,
            R::ObjectSpread,
            0,
            Some(dst),
            Some(src),
            None,
        ),
        OpCode::ObjectRest {
            dst,
            src,
            exclude_arr,
        } => emit_runtime_op(
            builder,
            state,
            pc,
            R::ObjectRest,
            0,
            Some(src),
            Some(exclude_arr),
            Some(dst),
        ),
        OpCode::ArraySlice { dst, arr, start } => emit_runtime_op(
            builder,
            state,
            pc,
            R::ArraySlice,
            u32::from(start),
            Some(arr),
            None,
            Some(dst),
        ),
        OpCode::DeleteProp { dst, obj, key } => emit_runtime_op(
            builder,
            state,
            pc,
            R::DeleteProp,
            0,
            Some(obj),
            Some(key),
            Some(dst),
        ),
        OpCode::In { dst, a, b } => {
            emit_runtime_op(builder, state, pc, R::In, 0, Some(a), Some(b), Some(dst))
        }
        OpCode::Pow { dst, a, b } => {
            emit_runtime_op(builder, state, pc, R::Pow, 0, Some(a), Some(b), Some(dst))
        }
        OpCode::InitPrivate { obj, name_idx, val } => emit_runtime_op(
            builder,
            state,
            pc,
            R::InitPrivate,
            u32::from(name_idx),
            Some(obj),
            Some(val),
            None,
        ),
        OpCode::ObjectKeys { dst, obj, snap } => {
            emit_object_keys(builder, state, pc, dst, obj, snap)
        }
        OpCode::ForInHasKey {
            dst,
            obj,
            snap,
            key,
        } => emit_for_in_has_key(builder, state, pc, dst, obj, snap, key),
        OpCode::NewRegExp {
            dst,
            pattern_idx,
            flags_idx,
        } => emit_runtime_op(
            builder,
            state,
            pc,
            R::NewRegExp,
            u32::from(pattern_idx) | (u32::from(flags_idx) << 16),
            None,
            None,
            Some(dst),
        ),
        OpCode::Throw { src } => {
            emit_runtime_op(builder, state, pc, R::Throw, 0, Some(src), None, None)?;
            // The helper always reports an error, so this edge never runs.
            state.jump_deopt(builder, pc);
            Some(true)
        }
        OpCode::ThrowTypeError { msg_idx } => {
            emit_runtime_op(
                builder,
                state,
                pc,
                R::ThrowTypeError,
                u32::from(msg_idx),
                None,
                None,
                None,
            )?;
            state.jump_deopt(builder, pc);
            Some(true)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use crate::{EcmaResult, Realm, VmConfig};

    fn realm() -> EcmaResult<Realm> {
        Realm::with_config(VmConfig {
            sync_jit: true,
            hot_threshold: 2,
            ..VmConfig::default()
        })
    }

    /// Warms `run(n)` until it is compiled, then repeats it with a collection at
    /// every safepoint. Both results must match.
    fn same_under_gc_stress(source: &str) -> EcmaResult<()> {
        let mut rt = realm()?;
        rt.eval(source)?;
        let warm = rt.eval("for (let r = 0; r < 20; r++) run(100); run(100)")?;
        rt.set_gc_stress(true);
        let stressed = rt.eval("run(100)");
        rt.set_gc_stress(false);
        assert_eq!(warm.as_number(), stressed?.as_number());
        Ok(())
    }

    #[test]
    fn instanceof_accessors_and_literals_keep_locals_alive_under_gc_stress() -> EcmaResult<()> {
        same_under_gc_stress(
            r#"
            class Even {
                static [Symbol.hasInstance](v) { const junk = {v: [v]}; return (junk.v[0] & 1) === 0; }
            }
            class P {
                #x = 1;
                #box = null;
                get #g() { return {n: this.#x}; }
                set #s(v) { this.#box = {n: v.n}; }
                step(i) {
                    const held = {k: i};
                    const a = this.#g;
                    this.#s = a;
                    const even = i instanceof Even;
                    const o = {u: held, v: i};
                    return held.k + a.n + this.#box.n + o.u.k + o.v + (even ? 1 : 0) + (#x in this ? 1 : 0);
                }
            }
            var p = new P();
            function run(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    const held = {k: "a" + i};
                    const lit = {u: held, v: i + 1};
                    s += p.step(i) + (lit.u.k === "a" + i ? 1 : 0) + lit.v;
                }
                return s;
            }
            "#,
        )
    }

    #[test]
    fn typed_helpers_match_the_interpreter_under_gc_stress() -> EcmaResult<()> {
        same_under_gc_stress(
            r#"
            function Box(a, b) { this.a = a; this.b = b; }
            function run(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    const b = new Box({v: i}, [i]);
                    const arr = [i, ...b.b, 2 ** 3];
                    const [head, ...tail] = arr;
                    const {a, ...rest} = {a: 1, c: i, d: `x${i}`};
                    for (const x of arr) s += x;
                    for (const c of `${i}`) s += c.length;
                    delete rest.c;
                    s += b.a.v + head + tail.length + a + ("c" in rest ? 1 : 0) + rest.d.length;
                    try { if (i % 7 === 0) throw b; } catch (e) { s += e.a.v; }
                }
                return s;
            }
            "#,
        )
    }

    #[test]
    fn scalar_replaced_strings_and_bigints_stay_rooted_under_gc_stress() -> EcmaResult<()> {
        same_under_gc_stress(
            r#"
            function strings(p, q) {
                const o = {a: p + q, b: q + p};
                const x = o.a;
                const y = o.b;
                return x + y;
            }
            function bigints(p, q) {
                const o = {a: p + q, b: p * q};
                const x = o.a;
                const y = o.b;
                return x + y;
            }
            function run(n) {
                let s = 0;
                for (let i = 0; i < n; i++) {
                    const t = strings("left-part-that-is-long-" + i, "right-part-that-is-long-" + i);
                    const b = bigints(BigInt(i) + 1n, 3n);
                    s += t.length + Number(b) + (t.startsWith("left-part-that-is-long-" + i) ? 1 : 0);
                }
                return s;
            }
            "#,
        )
    }

    #[test]
    fn spread_calls_and_try_blocks_survive_gc_stress() -> EcmaResult<()> {
        same_under_gc_stress(
            r#"
            function make(a, b) { return {s: a + b}; }
            class C { constructor(a, b) { this.s = a + b; } }
            var o = { m(a, b) { return {s: a + b + this.tail}; }, tail: "!" };
            function run(n) {
                let t = 0;
                for (let i = 0; i < n; i++) {
                    const args = ["x" + i, "y"];
                    const held = {k: i};
                    t += make(...args).s.length + o.m(...args).s.length + new C(...args).s.length;
                    let seen = "before" + i;
                    const outer = "outer" + i;
                    try {
                        seen = "inside" + i;
                        if (i % 5 === 0) throw held;
                        seen = "after" + i;
                    } catch (e) {
                        t += e.k + seen.length + outer.length;
                    }
                    t += seen.length + held.k;
                }
                return t;
            }
            "#,
        )
    }

    #[test]
    fn coercion_inside_a_scalar_window_runs_once() -> EcmaResult<()> {
        let mut rt = realm()?;
        let out = rt.eval(
            r#"
            var count = 0;
            var v = { valueOf() { count++; return 1; } };
            function f(a, b, c) {
                const o = {x: a + 1, y: b + c};
                const x = o.x;
                const y = o.y;
                return x + y;
            }
            var s = 0;
            for (let i = 0; i < 2000; i++) s += f(i, 1, 2);
            var first = f(v, 2, 3);
            var second = f(1, 2, v);
            var third = f(v, "s", 1);
            first + "," + second + "," + third + "," + count
            "#,
        )?;
        let text = rt.eval("first + ',' + second + ',' + third + ',' + count === '7,5,2s1,3'")?;
        assert_eq!(text.as_bool(), Some(true), "{out:?}");
        Ok(())
    }

    #[test]
    fn compiled_private_access_keeps_brand_errors() -> EcmaResult<()> {
        let mut rt = realm()?;
        let out = rt.eval(
            r#"
            class A {
                #x = 1;
                #m() { return 2; }
                static get(o) { return o.#x; }
                static set(o) { o.#x = 5; return o.#x; }
                static has(o) { return #x in o; }
                static method(o) { o.#m = 0; }
            }
            const a = new A();
            let s = 0;
            for (let i = 0; i < 200; i++) s += A.set(a) + A.get(a) + (A.has(a) ? 1 : 0) + (A.has({}) ? 1 : 0);
            let errors = 0;
            for (const f of [() => A.get({}), () => A.set({}), () => A.has(1), () => A.method(a)]) {
                try { f(); } catch (e) { if (e instanceof TypeError) errors++; }
            }
            s + errors * 100000
            "#,
        )?;
        assert_eq!(out.as_number(), Some(402_200.0));
        Ok(())
    }
}
