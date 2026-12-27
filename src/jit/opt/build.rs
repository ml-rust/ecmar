//! Pass 1: Register bytecode → typed SSA [`OptGraph`].
//!
//! Part D1 covers pure integer/float arithmetic, bitwise ops, comparisons, constants,
//! local moves, branches, loops, and returns. Functions with unsupported opcodes,
//! `try`/`with`, `arguments`, `eval`, `new.target`, `super`, generators, or `async`
//! return `false` from [`supports_proto`] so the existing compiler handles them.

use std::collections::{HashMap, HashSet};

use crate::bytecode::{
    CALL_FLAG_HAS_ARGUMENTS, CALL_FLAG_HAS_TRY_OR_WITH, CALL_FLAG_UNESCAPED_ARGS,
    CALL_FLAG_USES_NEW_TARGET, CALL_FLAG_USES_SUPER_CALL, Constant, FunctionProto, OpCode,
};
use crate::heap::INLINE_PROP_SLOTS;
use crate::ic::{IcEntry, IcSlot, IcState};

/// Returns the single monomorphic own-data `(shape, slot)` entry if `ic_idx` holds one
/// inline slot (no proto, setter, transition, or overflow entries).
fn mono_own_inline_entry(proto: &FunctionProto, ic_idx: u16) -> Option<IcEntry> {
    let slot = proto.ic_slot(ic_idx as usize)?;
    match slot {
        IcSlot::MonoOwn(entry) => {
            if (entry.slot as usize) < INLINE_PROP_SLOTS {
                Some(*entry)
            } else {
                None
            }
        }
        IcSlot::Full(ic) => {
            if ic.state() == IcState::Monomorphic
                && ic.entries().len() == 1
                && ic.proto_count() == 0
                && ic.setter_count() == 0
                && ic.transition_count() == 0
                && (ic.entries()[0].slot as usize) < INLINE_PROP_SLOTS
            {
                Some(ic.entries()[0])
            } else {
                None
            }
        }
        IcSlot::Empty => None,
    }
}

/// Returns `true` if `GetPropIc` should use sequence `.length` (`Array`/`TypedArray`).
fn is_seq_length_get(proto: &FunctionProto, name_idx: u16, ic_idx: u16) -> bool {
    let is_len = matches!(
        proto.constants.get(name_idx as usize),
        Some(Constant::String(s)) if s.as_ref() == "length"
    );
    if !is_len {
        return false;
    }
    matches!(proto.ic_slot(ic_idx as usize), None | Some(IcSlot::Empty))
}

use super::{
    ArithOp, BitOp, BlockId, CmpKind, Facts, FrameState, Inst, Op, OptGraph, Repr, Terminator,
    ValId,
};

/// Maximum register count supported by the SSA optimiser in Part D1.
const MAX_OPT_REGS: u16 = 128;

/// Returns `true` if `proto` uses only features supported by the typed SSA pipeline.
pub fn supports_proto(proto: &FunctionProto) -> bool {
    if proto.is_generator
        || proto.is_async
        || proto.has_rest
        || proto.arguments_reg.is_some()
        || proto.reg_count > MAX_OPT_REGS
        || proto.code.is_empty()
    {
        return false;
    }

    let unsupported_flags = CALL_FLAG_HAS_TRY_OR_WITH
        | CALL_FLAG_HAS_ARGUMENTS
        | CALL_FLAG_UNESCAPED_ARGS
        | CALL_FLAG_USES_NEW_TARGET
        | CALL_FLAG_USES_SUPER_CALL;
    if (proto.call_flags & unsupported_flags) != 0 {
        return false;
    }

    for op in proto.code.iter() {
        match op {
            OpCode::LoadConst { idx, .. } => {
                if !matches!(
                    proto.constants.get(*idx as usize),
                    Some(Constant::Number(_))
                ) {
                    return false;
                }
            }
            OpCode::GetGlobal { .. } | OpCode::GetIndex { .. } | OpCode::SetIndex { .. } => {}
            OpCode::LoadCtx { depth, .. } | OpCode::LoadCtxChecked { depth, .. } => {
                if *depth > 16 {
                    return false;
                }
            }
            OpCode::GetPropIc {
                name_idx, ic_idx, ..
            } => {
                if !is_seq_length_get(proto, *name_idx, *ic_idx)
                    && mono_own_inline_entry(proto, *ic_idx).is_none()
                {
                    return false;
                }
            }
            OpCode::SetPropIc { ic_idx, .. } => {
                if mono_own_inline_entry(proto, *ic_idx).is_none() {
                    return false;
                }
            }
            OpCode::LoadSmi { .. }
            | OpCode::LoadUndef { .. }
            | OpCode::LoadNull { .. }
            | OpCode::LoadBool { .. }
            | OpCode::LoadThis { .. }
            | OpCode::Move { .. }
            | OpCode::Add { .. }
            | OpCode::AddInt { .. }
            | OpCode::Sub { .. }
            | OpCode::Mul { .. }
            | OpCode::Div { .. }
            | OpCode::Mod { .. }
            | OpCode::IncLocal { .. }
            | OpCode::DecLocal { .. }
            | OpCode::Neg { .. }
            | OpCode::Pos { .. }
            | OpCode::BitAnd { .. }
            | OpCode::BitOr { .. }
            | OpCode::BitXor { .. }
            | OpCode::Shl { .. }
            | OpCode::Shr { .. }
            | OpCode::UShr { .. }
            | OpCode::BitNot { .. }
            | OpCode::Not { .. }
            | OpCode::Lt { .. }
            | OpCode::LessInt { .. }
            | OpCode::LtEq { .. }
            | OpCode::Gt { .. }
            | OpCode::GtEq { .. }
            | OpCode::EqEq { .. }
            | OpCode::BangEq { .. }
            | OpCode::StrictEq { .. }
            | OpCode::StrictNe { .. }
            | OpCode::Jump { .. }
            | OpCode::LoopBack { .. }
            | OpCode::JumpIfTrue { .. }
            | OpCode::JumpIfFalse { .. }
            | OpCode::Return { .. }
            | OpCode::Nop => {}
            _ => return false,
        }
    }
    true
}

/// Builds a typed SSA [`OptGraph`] from `proto` if [`supports_proto`] returns `true`.
pub fn build_graph(
    proto_id: u32,
    proto: &FunctionProto,
    deopted_pcs: HashSet<u32>,
) -> Option<OptGraph> {
    if !supports_proto(proto) {
        return None;
    }

    let code = &proto.code;
    let code_len = code.len() as u32;
    let reg_count = proto.reg_count as usize;

    // 1. Find CFG block leaders and loop header PCs.
    let mut leaders: Vec<u32> = vec![0];
    let mut loop_header_pcs: HashSet<u32> = HashSet::new();

    for (i, op) in code.iter().enumerate() {
        let pc = i as u32;
        match *op {
            OpCode::Jump { target } => {
                if target < code_len {
                    leaders.push(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::LoopBack { target } => {
                if target < code_len {
                    leaders.push(target);
                    loop_header_pcs.insert(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::JumpIfTrue { target, .. } | OpCode::JumpIfFalse { target, .. } => {
                if target < code_len {
                    leaders.push(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::Return { .. } if pc + 1 < code_len => {
                leaders.push(pc + 1);
            }
            _ => {}
        }
    }
    leaders.sort_unstable();
    leaders.dedup();

    let mut graph = OptGraph::new(proto_id, proto.param_count, proto.reg_count, deopted_pcs);
    let mut pc_to_block: HashMap<u32, BlockId> = HashMap::with_capacity(leaders.len());
    let mut block_ranges: Vec<(u32, u32)> = Vec::with_capacity(leaders.len());

    for (idx, &start) in leaders.iter().enumerate() {
        let end = leaders.get(idx + 1).copied().unwrap_or(code_len);
        let bb = graph.add_block(start);
        if loop_header_pcs.contains(&start) {
            graph.block_mut(bb).is_loop_header = true;
        }
        pc_to_block.insert(start, bb);
        block_ranges.push((start, end));
    }
    graph.entry = BlockId(0);

    let num_blocks = block_ranges.len();

    // 2. Compute CFG edges for liveness analysis.
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        if end == start {
            continue;
        }
        let last_pc = end - 1;
        let last_op = code[last_pc as usize];
        let mut add_edge = |target_pc: u32| {
            if let Some(&tbb) = pc_to_block.get(&target_pc) {
                if !succs[bi].contains(&tbb) {
                    succs[bi].push(tbb);
                }
                if !preds[tbb.idx()].contains(&BlockId(bi as u32)) {
                    preds[tbb.idx()].push(BlockId(bi as u32));
                }
            }
        };
        match last_op {
            OpCode::Jump { target } | OpCode::LoopBack { target } => add_edge(target),
            OpCode::JumpIfTrue { target, .. } | OpCode::JumpIfFalse { target, .. } => {
                add_edge(target);
                if end < code_len {
                    add_edge(end);
                }
            }
            OpCode::Return { .. } => {}
            _ => {
                if end < code_len {
                    add_edge(end);
                }
            }
        }
    }

    // 3. Backward register liveness so we only insert phis for live-in registers.
    let mut use_sets: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut def_sets: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        for pc in start..end {
            let op = code[pc as usize];
            for r in op_uses(op) {
                let ri = r as usize;
                if ri < reg_count && !def_sets[bi][ri] {
                    use_sets[bi][ri] = true;
                }
            }
            if let Some(r) = op_defs(op) {
                let ri = r as usize;
                if ri < reg_count {
                    def_sets[bi][ri] = true;
                }
            }
        }
    }

    let mut live_in: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut live_out: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..num_blocks).rev() {
            for &succ in &succs[bi] {
                let si = succ.idx();
                for r in 0..reg_count {
                    if live_in[si][r] && !live_out[bi][r] {
                        live_out[bi][r] = true;
                        changed = true;
                    }
                }
            }
            for r in 0..reg_count {
                let should_live = use_sets[bi][r] || (live_out[bi][r] && !def_sets[bi][r]);
                if should_live && !live_in[bi][r] {
                    live_in[bi][r] = true;
                    changed = true;
                }
            }
        }
    }

    // 4. Pre-create block-entry Phis for merge blocks and loop headers.
    let mut block_entry_phis: Vec<Vec<Option<ValId>>> = vec![vec![None; reg_count]; num_blocks];
    for bi in 1..num_blocks {
        let bb = BlockId(bi as u32);
        let needs_phi = preds[bi].len() > 1 || graph.blocks[bi].is_loop_header;
        if !needs_phi {
            continue;
        }
        for r in 0..reg_count {
            if live_in[bi][r] {
                let id = graph.fresh_val();
                graph.blocks[bi].phis.push(super::Phi {
                    id,
                    reg: r as u16,
                    repr: Repr::Boxed,
                    facts: Facts::unknown(),
                    args: Vec::with_capacity(preds[bi].len()),
                });
                block_entry_phis[bi][r] = Some(id);
                let _ = bb;
            }
        }
    }

    // 5. Translate each block in order, recording outgoing register states.
    let mut reg_out: Vec<Vec<ValId>> = vec![Vec::new(); num_blocks];

    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        let bb = BlockId(bi as u32);
        let mut cur_regs: Vec<ValId> = if bi == 0 {
            let mut init = Vec::with_capacity(reg_count);
            for r in 0..reg_count {
                let id = if (r as u16) < proto.param_count {
                    emit_inst(
                        &mut graph,
                        bb,
                        0,
                        Op::Param(r as u16),
                        Repr::Boxed,
                        Facts::unknown(),
                    )
                } else {
                    emit_inst(
                        &mut graph,
                        bb,
                        0,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    )
                };
                init.push(id);
            }
            init
        } else if preds[bi].len() == 1 && !graph.blocks[bi].is_loop_header {
            let p = preds[bi][0].idx();
            if !reg_out[p].is_empty() {
                reg_out[p].clone()
            } else {
                vec![ValId(0); reg_count]
            }
        } else {
            let mut init = vec![ValId(0); reg_count];
            for r in 0..reg_count {
                if let Some(phi_val) = block_entry_phis[bi][r] {
                    init[r] = phi_val;
                } else if let Some(&first_pred) = preds[bi].first()
                    && let Some(&v) = reg_out[first_pred.idx()].get(r)
                {
                    init[r] = v;
                }
            }
            init
        };

        // Track last emitted instruction metadata per register inside this block
        // for `(a op b) | 0` wrapping i32 recognition.
        let mut block_terminated = false;
        let mut val_defs_in_block: HashMap<ValId, usize> = HashMap::new();

        for pc in start..end {
            let op = code[pc as usize];
            match op {
                OpCode::Nop => {}
                OpCode::LoadSmi { dst, val } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(val),
                        Repr::I32,
                        Facts::int32(Some((val as i64, val as i64))),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadConst { dst, idx } => {
                    let num = match proto.constants.get(idx as usize) {
                        Some(Constant::Number(n)) => *n,
                        _ => return None,
                    };
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstF64(num),
                        Repr::F64,
                        Facts::number(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadUndef { dst } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadNull { dst } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstNull,
                        Repr::Boxed,
                        Facts::null(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadBool { dst, val } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstBool(val),
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadThis { dst } => {
                    let id = emit_inst(&mut graph, bb, pc, Op::This, Repr::Boxed, Facts::unknown());
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::GetGlobal { dst, name_idx } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::GetGlobal { name_idx, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadCtx { dst, depth, slot } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadCtx {
                            depth,
                            slot,
                            checked: false,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadCtxChecked {
                    dst, depth, slot, ..
                } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadCtx {
                            depth,
                            slot,
                            checked: true,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::GetPropIc {
                    dst,
                    obj,
                    name_idx,
                    ic_idx,
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    if is_seq_length_get(proto, name_idx, ic_idx) {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckSeq { obj: obj_v, frame },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let len_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadSeqLen { obj: obj_v, frame },
                            Repr::I32,
                            Facts::int32(Some((0, i32::MAX as i64))),
                        );
                        set_reg(&mut cur_regs, dst, len_v);
                    } else {
                        let entry = mono_own_inline_entry(proto, ic_idx)?;
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckShape {
                                obj: obj_v,
                                shape: entry.shape.0,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let val_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadField {
                                obj: obj_v,
                                slot: entry.slot,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, val_v);
                    }
                }
                OpCode::SetPropIc {
                    obj, val, ic_idx, ..
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let entry = mono_own_inline_entry(proto, ic_idx)?;
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CheckShapeWritable {
                            obj: obj_v,
                            shape: entry.shape.0,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::StoreField {
                            obj: obj_v,
                            slot: entry.slot,
                            val: val_v,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::GetIndex { dst, obj, key } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let key_v = get_reg(&cur_regs, key);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CheckSeq { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let len_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqLen { obj: obj_v, frame },
                        Repr::I32,
                        Facts::int32(Some((0, i32::MAX as i64))),
                    );
                    let data_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqDataPtr { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let tag_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqTag { obj: obj_v },
                        Repr::U32,
                        Facts::unknown(),
                    );
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CheckBounds {
                            idx: key_v,
                            len: len_v,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    let elem_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqElement {
                            obj: obj_v,
                            data: data_v,
                            tag: tag_v,
                            idx: key_v,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, elem_v);
                }
                OpCode::SetIndex { obj, key, val } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let key_v = get_reg(&cur_regs, key);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CheckSeq { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let len_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqLen { obj: obj_v, frame },
                        Repr::I32,
                        Facts::int32(Some((0, i32::MAX as i64))),
                    );
                    let data_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqDataPtr { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let tag_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::LoadSeqTag { obj: obj_v },
                        Repr::U32,
                        Facts::unknown(),
                    );
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CheckBounds {
                            idx: key_v,
                            len: len_v,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::StoreSeqElement {
                            obj: obj_v,
                            data: data_v,
                            tag: tag_v,
                            idx: key_v,
                            val: val_v,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::Move { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    set_reg(&mut cur_regs, dst, v);
                }
                OpCode::IncLocal { dst } => {
                    let cur = get_reg(&cur_regs, dst);
                    let one = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(1),
                        Repr::I32,
                        Facts::int32(Some((1, 1))),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ArithI32 {
                            op: ArithOp::Add,
                            lhs: cur,
                            rhs: Some(one),
                            no_overflow: false,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::DecLocal { dst } => {
                    let cur = get_reg(&cur_regs, dst);
                    let one = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(1),
                        Repr::I32,
                        Facts::int32(Some((1, 1))),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ArithI32 {
                            op: ArithOp::Sub,
                            lhs: cur,
                            rhs: Some(one),
                            no_overflow: false,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::AddInt { dst, a, b } => {
                    let va = get_reg(&cur_regs, a);
                    let vb = get_reg(&cur_regs, b);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ArithI32 {
                            op: ArithOp::Add,
                            lhs: va,
                            rhs: Some(vb),
                            no_overflow: false,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Add { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Add, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Sub { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Sub, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Mul { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Mul, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Div { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Div, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Mod { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Mod, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Neg { dst, src } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Neg, src, None, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Pos { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::GenericToNumeric { src: v, frame },
                        Repr::Boxed,
                        Facts::number(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitOr { dst, a, b } => {
                    let va = get_reg(&cur_regs, a);
                    let vb = get_reg(&cur_regs, b);
                    // Recognize `(lhs op rhs) | 0` for Add/Sub/Mul as wrapping i32.
                    if let Some(wrap_id) =
                        try_fold_wrap_i32(&mut graph, bb, pc, va, vb, &val_defs_in_block)
                    {
                        set_reg(&mut cur_regs, dst, wrap_id);
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::GenericBit {
                                op: BitOp::Or,
                                lhs: va,
                                rhs: Some(vb),
                                frame,
                            },
                            Repr::I32,
                            Facts::int32(None),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                }
                OpCode::BitAnd { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::And, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitXor { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Xor, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Shl { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Shl, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Shr { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Shr, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::UShr { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::UShr, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitNot { dst, src } => {
                    let id = emit_generic_bit(&mut graph, bb, pc, BitOp::Not, src, None, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Not { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::NotBool(v),
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LessInt { dst, a, b } => {
                    let va = get_reg(&cur_regs, a);
                    let vb = get_reg(&cur_regs, b);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CmpI32 {
                            kind: CmpKind::Lt,
                            lhs: va,
                            rhs: vb,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Lt { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Lt, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LtEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Le, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Gt { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Gt, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::GtEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Ge, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::EqEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Eq, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BangEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Ne, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::StrictEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::StrictEq, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::StrictNe { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::StrictNe, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Jump { target } | OpCode::LoopBack { target } => {
                    if let Some(&tbb) = pc_to_block.get(&target) {
                        graph.block_mut(bb).term = Terminator::Jump(tbb);
                        block_terminated = true;
                    }
                }
                OpCode::JumpIfTrue { cond, target } => {
                    let c = get_reg(&cur_regs, cond);
                    let then_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let else_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::JumpIfFalse { cond, target } => {
                    let c = get_reg(&cur_regs, cond);
                    let else_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let then_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::Return { src } => {
                    let v = get_reg(&cur_regs, src);
                    graph.block_mut(bb).term = Terminator::Return(v);
                    block_terminated = true;
                }
                _ => return None,
            }
        }

        if !block_terminated
            && end < code_len
            && let Some(&next_bb) = pc_to_block.get(&end)
        {
            graph.block_mut(bb).term = Terminator::Jump(next_bb);
        }
        reg_out[bi] = cur_regs;
    }

    graph.rebuild_preds();

    // 6. Populate incoming Phi arguments from every predecessor's outgoing state.
    for block in graph.blocks.iter_mut().take(num_blocks) {
        let block_preds = block.preds.clone();
        for phi in &mut block.phis {
            let r = phi.reg as usize;
            phi.args.clear();
            for &p in &block_preds {
                if let Some(&val) = reg_out[p.idx()].get(r) {
                    phi.args.push((p, val));
                }
            }
        }
    }

    Some(graph)
}

#[inline]
fn get_reg(regs: &[ValId], r: u16) -> ValId {
    regs.get(r as usize).copied().unwrap_or(ValId(0))
}

#[inline]
fn set_reg(regs: &mut [ValId], r: u16, val: ValId) {
    if let Some(slot) = regs.get_mut(r as usize) {
        *slot = val;
    }
}

fn push_frame(graph: &mut OptGraph, pc: u32, cur_regs: &[ValId]) -> u32 {
    let live_regs: Vec<(u16, ValId)> = cur_regs
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u16, v))
        .collect();
    graph.add_frame(FrameState {
        pc,
        live_regs,
        caller: None,
    })
}

fn emit_inst(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: Op,
    repr: Repr,
    facts: Facts,
) -> ValId {
    let id = graph.fresh_val();
    graph.block_mut(bb).insts.push(Inst {
        id,
        op,
        repr,
        facts,
        pc,
    });
    id
}

fn emit_generic_arith(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: ArithOp,
    a: u16,
    b: Option<u16>,
    cur_regs: &[ValId],
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = b.map(|r| get_reg(cur_regs, r));
    let frame = push_frame(graph, pc, cur_regs);
    emit_inst(
        graph,
        bb,
        pc,
        Op::GenericArith {
            op,
            lhs,
            rhs,
            frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    )
}

fn emit_generic_bit(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: BitOp,
    a: u16,
    b: Option<u16>,
    cur_regs: &[ValId],
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = b.map(|r| get_reg(cur_regs, r));
    let frame = push_frame(graph, pc, cur_regs);
    emit_inst(
        graph,
        bb,
        pc,
        Op::GenericBit {
            op,
            lhs,
            rhs,
            frame,
        },
        Repr::I32,
        Facts::int32(None),
    )
}

fn emit_cmp(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    kind: CmpKind,
    a: u16,
    b: u16,
    cur_regs: &[ValId],
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = get_reg(cur_regs, b);
    let frame = push_frame(graph, pc, cur_regs);
    emit_inst(
        graph,
        bb,
        pc,
        Op::CmpBoxed {
            kind,
            lhs,
            rhs,
            frame,
        },
        Repr::Bool,
        Facts::boolean(),
    )
}

/// Checks if `va | vb` matches `(lhs op rhs) | 0` for `Add`/`Sub`/`Mul` defined in `bb`.
fn try_fold_wrap_i32(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    va: ValId,
    vb: ValId,
    val_defs_in_block: &HashMap<ValId, usize>,
) -> Option<ValId> {
    let is_zero = |v: ValId| -> bool {
        let Some(&idx) = val_defs_in_block.get(&v) else {
            return graph
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|inst| inst.id == v && matches!(inst.op, Op::ConstI32(0)));
        };
        matches!(
            graph.block(bb).insts.get(idx).map(|i| &i.op),
            Some(Op::ConstI32(0))
        )
    };

    let candidate = if is_zero(vb) {
        va
    } else if is_zero(va) {
        vb
    } else {
        return None;
    };

    let &inst_idx = val_defs_in_block.get(&candidate)?;
    let (arith_op, lhs, rhs) = match &graph.block(bb).insts.get(inst_idx)?.op {
        Op::GenericArith {
            op: op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul),
            lhs,
            rhs,
            ..
        }
        | Op::ArithI32 {
            op: op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul),
            lhs,
            rhs,
            ..
        } => (*op, *lhs, *rhs),
        _ => return None,
    };

    Some(emit_inst(
        graph,
        bb,
        pc,
        Op::ArithI32Wrap {
            op: arith_op,
            lhs,
            rhs,
        },
        Repr::I32,
        Facts::int32(None),
    ))
}

fn op_uses(op: OpCode) -> impl Iterator<Item = u16> {
    let mut buf = [u16::MAX; 3];
    let mut len = 0usize;
    let mut push = |r: u16| {
        if len < buf.len() {
            buf[len] = r;
            len += 1;
        }
    };
    match op {
        OpCode::Move { src, .. }
        | OpCode::Neg { src, .. }
        | OpCode::Pos { src, .. }
        | OpCode::Not { src, .. }
        | OpCode::BitNot { src, .. }
        | OpCode::GetPropIc { obj: src, .. }
        | OpCode::Return { src } => push(src),
        OpCode::SetPropIc { obj, val, .. } => {
            push(obj);
            push(val);
        }
        OpCode::GetIndex { obj, key, .. } => {
            push(obj);
            push(key);
        }
        OpCode::SetIndex { obj, key, val } => {
            push(obj);
            push(key);
            push(val);
        }
        OpCode::IncLocal { dst } | OpCode::DecLocal { dst } => push(dst),
        OpCode::JumpIfTrue { cond, .. } | OpCode::JumpIfFalse { cond, .. } => push(cond),
        OpCode::Add { a, b, .. }
        | OpCode::AddInt { a, b, .. }
        | OpCode::Sub { a, b, .. }
        | OpCode::Mul { a, b, .. }
        | OpCode::Div { a, b, .. }
        | OpCode::Mod { a, b, .. }
        | OpCode::BitAnd { a, b, .. }
        | OpCode::BitOr { a, b, .. }
        | OpCode::BitXor { a, b, .. }
        | OpCode::Shl { a, b, .. }
        | OpCode::Shr { a, b, .. }
        | OpCode::UShr { a, b, .. }
        | OpCode::Lt { a, b, .. }
        | OpCode::LessInt { a, b, .. }
        | OpCode::LtEq { a, b, .. }
        | OpCode::Gt { a, b, .. }
        | OpCode::GtEq { a, b, .. }
        | OpCode::EqEq { a, b, .. }
        | OpCode::BangEq { a, b, .. }
        | OpCode::StrictEq { a, b, .. }
        | OpCode::StrictNe { a, b, .. } => {
            push(a);
            push(b);
        }
        _ => {}
    }
    buf.into_iter().take(len)
}

fn op_defs(op: OpCode) -> Option<u16> {
    match op {
        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadThis { dst }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::GetPropIc { dst, .. }
        | OpCode::GetIndex { dst, .. }
        | OpCode::Move { dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::DecLocal { dst }
        | OpCode::Add { dst, .. }
        | OpCode::AddInt { dst, .. }
        | OpCode::Sub { dst, .. }
        | OpCode::Mul { dst, .. }
        | OpCode::Div { dst, .. }
        | OpCode::Mod { dst, .. }
        | OpCode::Neg { dst, .. }
        | OpCode::Pos { dst, .. }
        | OpCode::BitAnd { dst, .. }
        | OpCode::BitOr { dst, .. }
        | OpCode::BitXor { dst, .. }
        | OpCode::Shl { dst, .. }
        | OpCode::Shr { dst, .. }
        | OpCode::UShr { dst, .. }
        | OpCode::BitNot { dst, .. }
        | OpCode::Not { dst, .. }
        | OpCode::Lt { dst, .. }
        | OpCode::LessInt { dst, .. }
        | OpCode::LtEq { dst, .. }
        | OpCode::Gt { dst, .. }
        | OpCode::GtEq { dst, .. }
        | OpCode::EqEq { dst, .. }
        | OpCode::BangEq { dst, .. }
        | OpCode::StrictEq { dst, .. }
        | OpCode::StrictNe { dst, .. } => Some(dst),
        _ => None,
    }
}
