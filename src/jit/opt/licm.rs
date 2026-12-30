//! Pass 4: Loop-Invariant Code Motion (LICM).
//!
//! For each natural loop (innermost-first), computes the union of [`op_effects`] across
//! the loop body and hoists loop-invariant checks, metadata loads (`ArrayLen`,
//! `ArrayDataPtr`, `TypedArrayLen`, `TypedArrayDataPtr`, `LoadField`), unboxing ops,
//! and pure arithmetic into the loop preheader.

use std::collections::{HashMap, HashSet};

use super::{
    BlockId, CmpKind, DomTree, Effects, FrameState, LoopInfo, NaturalLoop, Op, OptGraph,
    Terminator, ValId, op_effects, op_reads_effects, visit_op_operands,
};

/// Runs LICM across all natural loops in `graph`.
pub fn run_licm(graph: &mut OptGraph) {
    let mut dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);

    for lp in loops.loops {
        let preheader = match lp.preheader {
            Some(ph) => ph,
            None => {
                let Some(ph) = ensure_preheader(graph, &lp) else {
                    continue;
                };
                dom = DomTree::compute(graph);
                ph
            }
        };

        // Map header phis to their preheader incoming values so hoisted FrameStates stay valid.
        let mut header_phi_pre: HashMap<ValId, ValId> = HashMap::new();
        for phi in &graph.blocks[lp.header.idx()].phis {
            if let Some(&(_, v)) = phi.args.iter().find(|&&(p, _)| p == preheader) {
                header_phi_pre.insert(phi.id, v);
            }
        }

        let mut def_block: HashMap<ValId, BlockId> = HashMap::new();
        for b in &graph.blocks {
            for phi in &b.phis {
                def_block.insert(phi.id, b.id);
            }
            for inst in &b.insts {
                def_block.insert(inst.id, b.id);
            }
        }

        // Union of all effects executed anywhere inside the loop.
        let mut loop_effects = Effects::NONE;
        let mut loop_defs: HashSet<ValId> = HashSet::new();
        let mut const_i32: HashMap<ValId, i32> = HashMap::new();
        for &bb in &lp.body {
            let b = &graph.blocks[bb.idx()];
            for phi in &b.phis {
                loop_defs.insert(phi.id);
            }
            for inst in &b.insts {
                loop_defs.insert(inst.id);
                loop_effects |= op_effects(&inst.op);
                if let Op::ConstI32(v) = inst.op {
                    const_i32.insert(inst.id, v);
                }
            }
        }
        for inst in &graph.blocks[preheader.idx()].insts {
            if let Op::ConstI32(v) = inst.op {
                const_i32.insert(inst.id, v);
            }
        }
        for b in &graph.blocks {
            if b.id != lp.header && dom.dominates(b.id, preheader) {
                for inst in &b.insts {
                    if let Op::ConstI32(v) = inst.op {
                        const_i32.insert(inst.id, v);
                    }
                }
            }
        }

        // Loop exit blocks (inside loop with an outgoing edge outside loop).
        let exits: Vec<BlockId> = lp
            .body
            .iter()
            .copied()
            .filter(|&bb| {
                graph.blocks[bb.idx()]
                    .term
                    .succs()
                    .into_iter()
                    .flatten()
                    .any(|s| !lp.body_set.contains(&s))
            })
            .collect();

        // If header is `i < limit` with constant `start < limit`, `then_bb` always executes
        // on iteration 0 so checks/loads in `then_bb` (e.g. `o.stock`) can hoist safely.
        let always_then_bb = guaranteed_entry_bb(graph, &lp, &header_phi_pre, &const_i32);

        // Hoist invariant instructions in body order starting at header.
        let mut body_order = Vec::with_capacity(lp.body.len());
        body_order.push(lp.header);
        for &bb in &lp.body {
            if bb != lp.header {
                body_order.push(bb);
            }
        }

        let mut hoisted_dense_vec_objs: HashSet<ValId> = HashSet::new();
        // Capture a header FrameState before any instruction is hoisted out of `lp.header`.
        let header_frame = graph.blocks[lp.header.idx()]
            .insts
            .iter()
            .find_map(|i| op_frame_idx(&i.op));

        loop {
            let mut moved_any = false;
            for &bb in &body_order {
                let dom_all_exits = exits.iter().all(|&ex| dom.dominates(bb, ex))
                    || always_then_bb.is_some_and(|tb| bb == tb);
                let bi = bb.idx();
                let mut hoisted = Vec::new();
                let inst_count = graph.blocks[bi].insts.len();

                for ii in 0..inst_count {
                    let op_clone = graph.blocks[bi].insts[ii].op.clone();
                    if !is_hoistable_kind(&op_clone) {
                        continue;
                    }
                    if !op_effects(&op_clone).is_empty() {
                        continue;
                    }
                    if op_reads_effects(&op_clone).intersects(loop_effects) {
                        continue;
                    }
                    let mut invariant = true;
                    visit_op_operands(&op_clone, |v| {
                        if loop_defs.contains(&v) {
                            invariant = false;
                        }
                    });
                    if !invariant {
                        continue;
                    }
                    // `CheckDenseVecArray` is a pure speculative guard whose preheader deopt
                    // (resuming at the loop header) is semantically safe even if the loop
                    // executes 0 times. Its dependent len/data loads may hoist only after the
                    // guard for the same `obj` has been hoisted into the preheader.
                    let spec_dense_vec_hoist = match op_clone {
                        Op::CheckDenseVecArray { .. } => true,
                        Op::LoadDenseVecLen { obj, .. } | Op::LoadDenseVecDataPtr { obj, .. } => {
                            hoisted_dense_vec_objs.contains(&obj)
                        }
                        _ => false,
                    };
                    // Guard/deopt-capable ops and shape-dependent `LoadField` may only hoist
                    // when guaranteed to execute before the loop can exit.
                    if (is_check_op(&op_clone) || matches!(op_clone, Op::LoadField { .. }))
                        && !dom_all_exits
                        && !spec_dense_vec_hoist
                    {
                        continue;
                    }

                    // Remap any deopt FrameState so it never references loop-internal SSA values.
                    // Never drop live registers from a FrameState: when speculatively hoisting
                    // a dense-vec guard from `!dom_all_exits`, reuse a FrameState from `lp.header`
                    // (whose `live_regs` are already exact at `header_start_pc`).
                    let use_header_frame = spec_dense_vec_hoist && !dom_all_exits;
                    let new_frame = if let Some(frame_idx) = op_frame_idx(&op_clone) {
                        let src_frame = if use_header_frame {
                            match header_frame {
                                Some(hf) => hf,
                                None => continue,
                            }
                        } else {
                            frame_idx
                        };
                        let header_start_pc = graph.blocks[lp.header.idx()].start_pc;
                        match remap_frame_for_preheader(
                            graph,
                            src_frame,
                            &loop_defs,
                            &header_phi_pre,
                            &def_block,
                            &dom,
                            preheader,
                            Some(header_start_pc),
                            false,
                        ) {
                            Some(nf) => Some(nf),
                            None => continue,
                        }
                    } else {
                        None
                    };

                    let mut moved = graph.blocks[bi].insts[ii].clone();
                    if let Some(nf) = new_frame {
                        set_op_frame_idx(&mut moved.op, nf);
                    }
                    if let Op::CheckDenseVecArray { obj, .. } = moved.op {
                        hoisted_dense_vec_objs.insert(obj);
                    }
                    graph.blocks[bi].insts[ii].op = Op::Nop;
                    loop_defs.remove(&moved.id);
                    if matches!(moved.op, Op::Nop) {
                        continue;
                    }
                    def_block.insert(moved.id, preheader);
                    moved_any = true;
                    hoisted.push(moved);
                }

                if !hoisted.is_empty() {
                    graph.blocks[bi]
                        .insts
                        .retain(|inst| !matches!(inst.op, Op::Nop));
                    graph.blocks[preheader.idx()].insts.extend(hoisted);
                }
            }
            if !moved_any {
                break;
            }
        }
    }
}

fn ensure_preheader(graph: &mut OptGraph, lp: &NaturalLoop) -> Option<BlockId> {
    let header_idx = lp.header.idx();
    let outside_preds: Vec<BlockId> = graph.blocks[header_idx]
        .preds
        .iter()
        .copied()
        .filter(|p| !lp.body_set.contains(p))
        .collect();
    if outside_preds.is_empty() {
        return None;
    }

    let ph = graph.add_block(graph.blocks[header_idx].start_pc);
    graph.blocks[ph.idx()].term = Terminator::Jump(lp.header);

    for &pred in &outside_preds {
        let term = &mut graph.blocks[pred.idx()].term;
        match term {
            Terminator::Jump(t) if *t == lp.header => *t = ph,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == lp.header {
                    *then_bb = ph;
                }
                if *else_bb == lp.header {
                    *else_bb = ph;
                }
            }
            _ => {}
        }
    }

    // Split header phis that merge multiple outside predecessors into preheader phis.
    let old_phis = std::mem::take(&mut graph.blocks[header_idx].phis);
    let mut new_header_phis = Vec::with_capacity(old_phis.len());

    for mut phi in old_phis {
        let mut outside_args = Vec::new();
        let mut inside_args = Vec::new();
        for (p, v) in phi.args {
            if lp.body_set.contains(&p) {
                inside_args.push((p, v));
            } else {
                outside_args.push((p, v));
            }
        }
        let ph_val = if outside_args.len() == 1 {
            outside_args[0].1
        } else {
            let ph_id = graph.fresh_val();
            graph.blocks[ph.idx()].phis.push(super::Phi {
                id: ph_id,
                reg: phi.reg,
                repr: phi.repr,
                facts: phi.facts,
                args: outside_args,
            });
            ph_id
        };
        inside_args.push((ph, ph_val));
        phi.args = inside_args;
        new_header_phis.push(phi);
    }

    graph.blocks[header_idx].phis = new_header_phis;
    graph.rebuild_preds();
    Some(ph)
}

fn guaranteed_entry_bb(
    graph: &OptGraph,
    lp: &NaturalLoop,
    header_phi_pre: &HashMap<ValId, ValId>,
    const_i32: &HashMap<ValId, i32>,
) -> Option<BlockId> {
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = graph.blocks[lp.header.idx()].term
    else {
        return None;
    };
    if !lp.body_set.contains(&then_bb) || lp.body_set.contains(&else_bb) {
        return None;
    }
    let cond_inst = graph.blocks[lp.header.idx()]
        .insts
        .iter()
        .find(|i| i.id == cond)?;
    let Op::CmpI32 {
        kind: CmpKind::Lt,
        lhs,
        rhs,
    } = cond_inst.op
    else {
        return None;
    };
    let start_v = header_phi_pre.get(&lhs)?;
    let start = *const_i32.get(start_v)?;
    let limit = *const_i32.get(&rhs)?;
    (start < limit).then_some(then_bb)
}

fn op_frame_idx(op: &Op) -> Option<u32> {
    match op {
        Op::CheckInt { frame, .. }
        | Op::CheckNumber { frame, .. }
        | Op::CheckBool { frame, .. }
        | Op::CheckShape { frame, .. }
        | Op::CheckShapeWritable { frame, .. }
        | Op::CheckSeq { frame, .. }
        | Op::CheckDenseArray { frame, .. }
        | Op::CheckDenseVecArray { frame, .. }
        | Op::CheckTypedArray { frame, .. }
        | Op::CheckBounds { frame, .. }
        | Op::CheckCallee { frame, .. }
        | Op::CheckValidityCell { frame, .. }
        | Op::CheckNotHole { frame, .. }
        | Op::CheckIterationIntact { frame, .. }
        | Op::CheckFnApplyIntact { frame, .. }
        | Op::CheckArrayMethod { frame, .. }
        | Op::CheckArrayProtoMethod { frame, .. }
        | Op::CheckCollectionProtoMethod { frame, .. }
        | Op::CheckArraySpeciesOk { frame, .. }
        | Op::LoadSeqLen { frame, .. }
        | Op::LoadSeqDataPtr { frame, .. }
        | Op::LoadDenseVecLen { frame, .. }
        | Op::LoadDenseVecDataPtr { frame, .. }
        | Op::GetGlobal { frame, .. }
        | Op::GetGlobalDirect { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::LoadCtxFrom { frame, .. } => Some(*frame),
        _ => None,
    }
}

fn set_op_frame_idx(op: &mut Op, new_frame: u32) {
    match op {
        Op::CheckInt { frame, .. }
        | Op::CheckNumber { frame, .. }
        | Op::CheckBool { frame, .. }
        | Op::CheckShape { frame, .. }
        | Op::CheckShapeWritable { frame, .. }
        | Op::CheckSeq { frame, .. }
        | Op::CheckDenseArray { frame, .. }
        | Op::CheckDenseVecArray { frame, .. }
        | Op::CheckTypedArray { frame, .. }
        | Op::CheckBounds { frame, .. }
        | Op::CheckCallee { frame, .. }
        | Op::CheckValidityCell { frame, .. }
        | Op::CheckNotHole { frame, .. }
        | Op::CheckIterationIntact { frame, .. }
        | Op::CheckFnApplyIntact { frame, .. }
        | Op::CheckArrayMethod { frame, .. }
        | Op::CheckArrayProtoMethod { frame, .. }
        | Op::CheckCollectionProtoMethod { frame, .. }
        | Op::CheckArraySpeciesOk { frame, .. }
        | Op::LoadSeqLen { frame, .. }
        | Op::LoadSeqDataPtr { frame, .. }
        | Op::LoadDenseVecLen { frame, .. }
        | Op::LoadDenseVecDataPtr { frame, .. }
        | Op::GetGlobal { frame, .. }
        | Op::GetGlobalDirect { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::LoadCtxFrom { frame, .. } => *frame = new_frame,
        _ => {}
    }
}

fn remap_frame_state_recursive(
    fs: &FrameState,
    loop_defs: &HashSet<ValId>,
    header_phi_pre: &HashMap<ValId, ValId>,
    def_block: &HashMap<ValId, BlockId>,
    dom: &DomTree,
    preheader: BlockId,
    drop_loop_temps: bool,
) -> Option<(FrameState, bool)> {
    let mut changed = false;
    let mut new_live = Vec::with_capacity(fs.live_regs.len());
    for &(reg, vid) in &fs.live_regs {
        if loop_defs.contains(&vid) {
            if let Some(&pre_v) = header_phi_pre.get(&vid) {
                if !def_block
                    .get(&pre_v)
                    .is_some_and(|&db| dom.dominates(db, preheader))
                {
                    return None;
                }
                new_live.push((reg, pre_v));
            } else if !drop_loop_temps {
                return None;
            }
            changed = true;
        } else if !def_block
            .get(&vid)
            .is_some_and(|&db| dom.dominates(db, preheader))
        {
            return None;
        } else {
            new_live.push((reg, vid));
        }
    }
    let new_caller = match &fs.caller {
        Some(c) => {
            let (rc, c_changed) = remap_frame_state_recursive(
                c,
                loop_defs,
                header_phi_pre,
                def_block,
                dom,
                preheader,
                drop_loop_temps,
            )?;
            changed |= c_changed;
            Some(Box::new(rc))
        }
        None => None,
    };
    Some((
        FrameState {
            proto_id: fs.proto_id,
            pc: fs.pc,
            live_regs: new_live,
            caller: new_caller,
        },
        changed,
    ))
}

#[allow(clippy::too_many_arguments)]
fn remap_frame_for_preheader(
    graph: &mut OptGraph,
    frame_idx: u32,
    loop_defs: &HashSet<ValId>,
    header_phi_pre: &HashMap<ValId, ValId>,
    def_block: &HashMap<ValId, BlockId>,
    dom: &DomTree,
    preheader: BlockId,
    override_pc: Option<u32>,
    drop_loop_temps: bool,
) -> Option<u32> {
    let fs = graph.frames.get(frame_idx as usize)?.clone();
    let (mut new_fs, mut changed) = remap_frame_state_recursive(
        &fs,
        loop_defs,
        header_phi_pre,
        def_block,
        dom,
        preheader,
        drop_loop_temps,
    )?;
    if let Some(pc) = override_pc
        && new_fs.caller.is_none()
        && new_fs.pc != pc
    {
        new_fs.pc = pc;
        changed = true;
    }
    if !changed {
        return Some(frame_idx);
    }
    let id = graph.frames.len() as u32;
    graph.frames.push(new_fs);
    Some(id)
}

fn is_check_op(op: &Op) -> bool {
    matches!(
        op,
        Op::CheckInt { .. }
            | Op::CheckNumber { .. }
            | Op::CheckBool { .. }
            | Op::CheckShape { .. }
            | Op::CheckShapeWritable { .. }
            | Op::CheckSeq { .. }
            | Op::CheckDenseArray { .. }
            | Op::CheckDenseVecArray { .. }
            | Op::CheckTypedArray { .. }
            | Op::CheckBounds { .. }
            | Op::CheckCallee { .. }
            | Op::CheckValidityCell { .. }
            | Op::CheckNotHole { .. }
            | Op::CheckIterationIntact { .. }
            | Op::CheckFnApplyIntact { .. }
            | Op::CheckArrayMethod { .. }
            | Op::CheckArrayProtoMethod { .. }
            | Op::CheckCollectionProtoMethod { .. }
            | Op::CheckArraySpeciesOk { .. }
            | Op::LoadSeqLen { .. }
            | Op::LoadSeqDataPtr { .. }
            | Op::LoadDenseVecLen { .. }
            | Op::LoadDenseVecDataPtr { .. }
            | Op::GetGlobal { .. }
            | Op::GetGlobalDirect { .. }
            | Op::LoadCtx { checked: true, .. }
            | Op::LoadCtxFrom { checked: true, .. }
    )
}

fn is_hoistable_kind(op: &Op) -> bool {
    matches!(
        op,
        Op::CheckInt { .. }
            | Op::CheckNumber { .. }
            | Op::CheckBool { .. }
            | Op::CheckShape { .. }
            | Op::CheckShapeWritable { .. }
            | Op::CheckSeq { .. }
            | Op::CheckDenseArray { .. }
            | Op::CheckDenseVecArray { .. }
            | Op::CheckTypedArray { .. }
            | Op::CheckCallee { .. }
            | Op::CheckValidityCell { .. }
            | Op::ArrayLen { .. }
            | Op::CheckIterationIntact { .. }
            | Op::CheckFnApplyIntact { .. }
            | Op::CheckArrayMethod { .. }
            | Op::CheckArrayProtoMethod { .. }
            | Op::CheckCollectionProtoMethod { .. }
            | Op::CheckArraySpeciesOk { .. }
            | Op::ArrayDataPtr { .. }
            | Op::TypedArrayLen { .. }
            | Op::TypedArrayDataPtr { .. }
            | Op::LoadSeqLen { .. }
            | Op::LoadSeqDataPtr { .. }
            | Op::LoadDenseVecLen { .. }
            | Op::LoadDenseVecDataPtr { .. }
            | Op::LoadSeqTag { .. }
            | Op::GetGlobal { .. }
            | Op::GetGlobalDirect { .. }
            | Op::LoadCtx { .. }
            | Op::LoadFnCtx { .. }
            | Op::LoadCtxFrom { .. }
            | Op::LoadField { .. }
            | Op::UnboxI32(_)
            | Op::UnboxF64(_)
            | Op::UnboxBool(_)
            | Op::I32ToF64(_)
            | Op::F64ToI32(_)
            | Op::ArithI32Wrap { .. }
            | Op::ArithF64 { .. }
            | Op::BitI32 { .. }
            | Op::CmpI32 { .. }
            | Op::CmpF64 { .. }
            | Op::NotBool(_)
    )
}
