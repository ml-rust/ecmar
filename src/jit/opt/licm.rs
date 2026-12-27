//! Pass 4: Loop-Invariant Code Motion (LICM).
//!
//! For each natural loop (innermost-first), computes the union of [`op_effects`] across
//! the loop body and hoists loop-invariant checks, metadata loads (`ArrayLen`,
//! `ArrayDataPtr`, `TypedArrayLen`, `TypedArrayDataPtr`, `LoadField`), unboxing ops,
//! and pure arithmetic into the loop preheader.

use std::collections::HashSet;

use super::{
    BlockId, DomTree, Effects, LoopInfo, NaturalLoop, Op, OptGraph, Terminator, ValId, op_effects,
    op_reads_effects, visit_op_operands,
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

        // Union of all effects executed anywhere inside the loop.
        let mut loop_effects = Effects::NONE;
        let mut loop_defs: HashSet<ValId> = HashSet::new();
        for &bb in &lp.body {
            let b = &graph.blocks[bb.idx()];
            for phi in &b.phis {
                loop_defs.insert(phi.id);
            }
            for inst in &b.insts {
                loop_defs.insert(inst.id);
                loop_effects |= op_effects(&inst.op);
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

        // Hoist invariant instructions in body order starting at header.
        let mut body_order = Vec::with_capacity(lp.body.len());
        body_order.push(lp.header);
        for &bb in &lp.body {
            if bb != lp.header {
                body_order.push(bb);
            }
        }

        for bb in body_order {
            let dom_all_exits = exits.iter().all(|&ex| dom.dominates(bb, ex));
            let bi = bb.idx();
            let mut hoisted = Vec::new();

            for inst_slot in &mut graph.blocks[bi].insts {
                let op = &inst_slot.op;
                if !is_hoistable_kind(op) {
                    continue;
                }
                if !op_effects(op).is_empty() {
                    continue;
                }
                if op_reads_effects(op).intersects(loop_effects) {
                    continue;
                }
                let mut invariant = true;
                visit_op_operands(op, |v| {
                    if loop_defs.contains(&v) {
                        invariant = false;
                    }
                });
                if !invariant {
                    continue;
                }
                // Guard/deopt-capable ops may only hoist if they dominate all loop exits.
                if is_check_op(op) && !dom_all_exits {
                    continue;
                }

                let mut moved = inst_slot.clone();
                inst_slot.op = Op::Nop;
                loop_defs.remove(&moved.id);
                // Preserve hoisted op cleanly at preheader end.
                if matches!(moved.op, Op::Nop) {
                    continue;
                }
                hoisted.push(std::mem::replace(
                    &mut moved,
                    super::Inst {
                        id: ValId(0),
                        op: Op::Nop,
                        repr: super::Repr::Boxed,
                        facts: super::Facts::unknown(),
                        pc: 0,
                    },
                ));
            }

            if !hoisted.is_empty() {
                graph.blocks[preheader.idx()].insts.extend(hoisted);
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
            | Op::CheckTypedArray { .. }
            | Op::CheckBounds { .. }
            | Op::CheckCallee { .. }
            | Op::CheckValidityCell { .. }
            | Op::CheckNotHole { .. }
            | Op::CheckIterationIntact { .. }
            | Op::CheckArrayMethod { .. }
            | Op::CheckArraySpeciesOk { .. }
            | Op::LoadSeqLen { .. }
            | Op::LoadSeqDataPtr { .. }
            | Op::GetGlobal { .. }
            | Op::LoadCtx { checked: true, .. }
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
            | Op::CheckTypedArray { .. }
            | Op::CheckCallee { .. }
            | Op::CheckValidityCell { .. }
            | Op::ArrayLen { .. }
            | Op::CheckIterationIntact { .. }
            | Op::CheckArrayMethod { .. }
            | Op::CheckArraySpeciesOk { .. }
            | Op::ArrayDataPtr { .. }
            | Op::TypedArrayLen { .. }
            | Op::TypedArrayDataPtr { .. }
            | Op::LoadSeqLen { .. }
            | Op::LoadSeqDataPtr { .. }
            | Op::LoadSeqTag { .. }
            | Op::GetGlobal { .. }
            | Op::LoadCtx { .. }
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
