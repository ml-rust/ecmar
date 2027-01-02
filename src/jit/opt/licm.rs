//! Pass 4: Loop-Invariant Code Motion (LICM).
//!
//! For each natural loop (innermost-first), computes the union of [`op_effects`] across
//! the loop body and hoists loop-invariant checks, metadata loads (`ArrayLen`,
//! `ArrayDataPtr`, `TypedArrayLen`, `TypedArrayDataPtr`, `LoadField`), unboxing ops,
//! and pure arithmetic into the loop preheader.

use std::collections::{HashMap, HashSet};

use super::{
    ArithOp, BlockId, CmpKind, DomTree, Effects, Facts, FrameState, Inst, LoopInfo, NaturalLoop,
    Op, OptGraph, Repr, Terminator, ValId, ValueType, op_effects, op_reads_effects,
    visit_op_operands,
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
        // Plain `SetGlobal` writes are tracked per `name_idx` so writes to one global
        // do not block hoisting unrelated globals or object properties.
        let mut loop_defs: HashSet<ValId> = HashSet::new();
        let mut const_i32: HashMap<ValId, i32> = HashMap::new();
        for &bb in &lp.body {
            let b = &graph.blocks[bb.idx()];
            for phi in &b.phis {
                loop_defs.insert(phi.id);
            }
            for inst in &b.insts {
                loop_defs.insert(inst.id);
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
        let mut guarded_numeric_vals: HashSet<ValId> = HashSet::new();
        let mut needs_generic_arith_guards = false;
        // Capture a header FrameState before any instruction is hoisted out of `lp.header`.
        let header_frame = graph.blocks[lp.header.idx()]
            .insts
            .iter()
            .find_map(|i| op_frame_idx(&i.op));

        loop {
            let mut loop_effects_no_sg = Effects::NONE;
            let mut written_globals: HashSet<u16> = HashSet::new();
            let mut get_global_by_val: HashMap<ValId, u16> = HashMap::new();
            let mut loop_has_own_gpp = false;
            let mut loop_has_generic_arith = false;
            for &bb in &lp.body {
                for inst in &graph.blocks[bb.idx()].insts {
                    if let Op::SetGlobal { name_idx, .. } = inst.op {
                        written_globals.insert(name_idx);
                    } else if let Op::GetGlobal { name_idx, .. } = inst.op {
                        get_global_by_val.insert(inst.id, name_idx);
                    } else if is_hoistable_own_get_prop_poly(&inst.op) {
                        loop_has_own_gpp = true;
                    } else if is_hoist_tolerant_generic_arith(&inst.op) {
                        loop_has_generic_arith = true;
                    } else {
                        loop_effects_no_sg |= op_effects(&inst.op);
                    }
                }
            }
            if loop_has_generic_arith && !loop_has_own_gpp {
                loop_effects_no_sg |= Effects::ALL;
            }
            let mut all_own_gpp_invariant = true;
            let mut has_own_gpp = false;
            for &bb in &lp.body {
                for inst in &graph.blocks[bb.idx()].insts {
                    if is_hoistable_own_get_prop_poly(&inst.op) {
                        has_own_gpp = true;
                        visit_op_operands(&inst.op, |v| {
                            if loop_defs.contains(&v) {
                                all_own_gpp_invariant = false;
                            }
                        });
                    }
                }
            }
            let mut all_own_gpp_eventually_invariant = true;
            if has_own_gpp && !all_own_gpp_invariant {
                for &bb in &lp.body {
                    for inst in &graph.blocks[bb.idx()].insts {
                        if is_hoistable_own_get_prop_poly(&inst.op) {
                            visit_op_operands(&inst.op, |v| {
                                if loop_defs.contains(&v)
                                    && !get_global_by_val
                                        .get(&v)
                                        .is_some_and(|g| !written_globals.contains(g))
                                {
                                    all_own_gpp_eventually_invariant = false;
                                }
                            });
                        }
                    }
                }
            }
            let own_gpp_eff = if has_own_gpp && !all_own_gpp_invariant {
                Effects::ALL
            } else {
                Effects::NONE
            };
            let loop_effects_for_reads = loop_effects_no_sg | own_gpp_eff;
            let all_globals_clobbered = if all_own_gpp_eventually_invariant {
                loop_effects_no_sg.intersects(Effects::GLOBALS)
            } else {
                loop_effects_for_reads.intersects(Effects::GLOBALS)
            };

            let mut moved_any = false;
            for &bb in &body_order {
                let dom_all_exits = exits.iter().all(|&ex| dom.dominates(bb, ex))
                    || always_then_bb.is_some_and(|tb| bb == tb);
                let bi = bb.idx();
                let mut hoisted = Vec::new();
                let inst_count = graph.blocks[bi].insts.len();

                for ii in 0..inst_count {
                    let op_clone = graph.blocks[bi].insts[ii].op.clone();
                    let is_own_gpp = is_hoistable_own_get_prop_poly(&op_clone);
                    if !is_hoistable_kind(&op_clone) && !is_own_gpp {
                        continue;
                    }
                    if !is_own_gpp && !op_effects(&op_clone).is_empty() {
                        continue;
                    }
                    let reads = op_reads_effects(&op_clone);
                    let reads_blocked = match op_clone {
                        Op::GetGlobal { name_idx, .. } => {
                            all_globals_clobbered || written_globals.contains(&name_idx)
                        }
                        _ => {
                            reads.intersects(loop_effects_for_reads)
                                || (reads.intersects(Effects::GLOBALS)
                                    && !written_globals.is_empty()
                                    && !matches!(
                                        op_clone,
                                        Op::LoadCtx { .. } | Op::LoadCtxFrom { .. }
                                    ))
                        }
                    };
                    if reads_blocked {
                        continue;
                    }
                    if is_own_gpp && !all_own_gpp_invariant {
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
                    // `CheckDenseVecArray`, hoisted `own` `GetPropPoly`, and hoisted `GetGlobal`
                    // (each marked to deopt on miss) are pure speculative guards whose preheader
                    // deopt (resuming at the loop header) is semantically safe even if the loop
                    // executes 0 times.
                    let is_get_global = matches!(op_clone, Op::GetGlobal { .. });
                    let spec_dense_vec_hoist = match op_clone {
                        Op::CheckDenseVecArray { .. } | Op::CheckShapeWritable { .. } => true,
                        Op::LoadDenseVecLen { obj, .. } | Op::LoadDenseVecDataPtr { obj, .. } => {
                            hoisted_dense_vec_objs.contains(&obj)
                        }
                        _ => is_own_gpp || is_get_global,
                    };
                    // Guard/deopt-capable ops and shape-dependent `LoadField` may only hoist
                    // when guaranteed to execute before the loop can exit.
                    if (is_check_op(&op_clone)
                        || is_own_gpp
                        || matches!(op_clone, Op::LoadField { .. }))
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
                    let moved_pc = moved.pc;
                    if let Some(nf) = new_frame {
                        set_op_frame_idx(&mut moved.op, nf);
                    }
                    if let Op::CheckDenseVecArray { obj, .. } = moved.op {
                        hoisted_dense_vec_objs.insert(obj);
                    }
                    if is_own_gpp {
                        graph.hoisted_get_prop_poly.insert(moved.id);
                    }
                    if is_get_global {
                        graph.hoisted_get_global.insert(moved.id);
                    }
                    graph.blocks[bi].insts[ii].op = Op::Nop;
                    loop_defs.remove(&moved.id);
                    if matches!(moved.op, Op::Nop) {
                        continue;
                    }
                    def_block.insert(moved.id, preheader);
                    moved_any = true;
                    let moved_id = moved.id;
                    let hoisted_global = matches!(moved.op, Op::GetGlobal { .. });
                    hoisted.push(moved);
                    if loop_has_generic_arith && loop_has_own_gpp && (is_own_gpp || hoisted_global)
                    {
                        needs_generic_arith_guards = true;
                    }
                    if is_own_gpp
                        && loop_has_generic_arith
                        && let Some(nf) = new_frame
                        && guarded_numeric_vals.insert(moved_id)
                    {
                        let chk_id = ValId(graph.next_val);
                        graph.next_val += 1;
                        def_block.insert(chk_id, preheader);
                        hoisted.push(Inst {
                            id: chk_id,
                            op: Op::CheckNumber {
                                val: moved_id,
                                frame: nf,
                            },
                            repr: Repr::Boxed,
                            facts: Facts::unknown(),
                            pc: moved_pc,
                        });
                    }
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

        // Guard every operand of `GenericArith` inside loops where we hoisted `own` `GetPropPoly`
        // across `GenericArith`, preventing `valueOf`/`toString` from mutating the hoisted loads.
        if needs_generic_arith_guards {
            let mut known_numeric: HashSet<ValId> = guarded_numeric_vals;
            for b in &graph.blocks {
                for phi in &b.phis {
                    if matches!(phi.facts.ty, ValueType::Int32 | ValueType::Number) {
                        known_numeric.insert(phi.id);
                    }
                }
                for inst in &b.insts {
                    if matches!(inst.facts.ty, ValueType::Int32 | ValueType::Number) {
                        known_numeric.insert(inst.id);
                    }
                }
            }
            for &bb in &body_order {
                let bi = bb.idx();
                let old_insts = std::mem::take(&mut graph.blocks[bi].insts);
                let mut new_insts = Vec::with_capacity(old_insts.len());
                for inst in old_insts {
                    if let Op::GenericArith {
                        op: ArithOp::Add | ArithOp::Sub | ArithOp::Mul,
                        lhs,
                        rhs: Some(rhs),
                        frame,
                    } = inst.op
                    {
                        for operand in [lhs, rhs] {
                            if known_numeric.insert(operand) {
                                let chk_id = ValId(graph.next_val);
                                graph.next_val += 1;
                                new_insts.push(Inst {
                                    id: chk_id,
                                    op: Op::CheckNumber {
                                        val: operand,
                                        frame,
                                    },
                                    repr: Repr::Boxed,
                                    facts: Facts::unknown(),
                                    pc: inst.pc,
                                });
                            }
                        }
                        known_numeric.insert(inst.id);
                    }
                    new_insts.push(inst);
                }
                graph.blocks[bi].insts = new_insts;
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

pub(super) fn op_frame_idx(op: &Op) -> Option<u32> {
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
        | Op::GetPropPoly { frame, .. }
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
        | Op::GetPropPoly { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::LoadCtxFrom { frame, .. } => *frame = new_frame,
        _ => {}
    }
}

pub(super) fn remap_frame_state_recursive(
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
pub(super) fn remap_frame_for_preheader(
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

fn is_hoistable_own_get_prop_poly(op: &Op) -> bool {
    matches!(
        op,
        Op::GetPropPoly {
            entries,
            is_call_prop: false,
            ..
        } if !entries.is_empty()
            && entries
                .iter()
                .all(|e| matches!(e, super::PropGetEntry::Own { .. }))
    )
}

fn is_hoist_tolerant_generic_arith(op: &Op) -> bool {
    matches!(
        op,
        Op::GenericArith {
            op: ArithOp::Add | ArithOp::Sub | ArithOp::Mul,
            rhs: Some(_),
            ..
        }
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
