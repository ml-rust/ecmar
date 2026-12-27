//! Pass 5: Bounds-Check Elimination (BCE) and induction-variable overflow elimination.
//!
//! Recognizes basic induction variables `i = phi(start, i + step)` with `step > 0`
//! and `start >= 0`, guarded by a loop exit condition `i < bound` (or `i <= bound - 1`).
//! Eliminates dominated `CheckBounds { idx: i, len: bound }` ops and marks `i + 1` as
//! `no_overflow` when `bound` is a non-negative `i32` length.

use std::collections::HashMap;

use super::{
    ArithOp, CmpKind, DomTree, Effects, LoopInfo, Op, OptGraph, Terminator, ValId, op_effects,
};

struct InductionVar {
    phi_id: ValId,
    inc_val: ValId,
    start_non_neg: bool,
    step: i32,
}

fn unwrap_alias(mut v: ValId, def_map: &HashMap<ValId, (usize, usize)>, graph: &OptGraph) -> ValId {
    for _ in 0..8 {
        let Some(&(bi, ii)) = def_map.get(&v) else {
            break;
        };
        match graph.blocks[bi].insts[ii].op {
            Op::Copy(src)
            | Op::CheckSeq { obj: src, .. }
            | Op::CheckDenseVecArray { obj: src, .. } => v = src,
            _ => break,
        }
    }
    v
}

fn resolve_len_obj(
    v: ValId,
    def_map: &HashMap<ValId, (usize, usize)>,
    graph: &OptGraph,
) -> Option<ValId> {
    let base = unwrap_alias(v, def_map, graph);
    let &(bi, ii) = def_map.get(&base)?;
    let obj = match graph.blocks[bi].insts[ii].op {
        Op::LoadSeqLen { obj, .. }
        | Op::LoadDenseVecLen { obj, .. }
        | Op::ArrayLen { arr: obj }
        | Op::TypedArrayLen { ta: obj } => obj,
        _ => return None,
    };
    Some(unwrap_alias(obj, def_map, graph))
}

fn is_non_neg_bound(
    v: ValId,
    const_i32: &HashMap<ValId, i32>,
    def_map: &HashMap<ValId, (usize, usize)>,
    graph: &OptGraph,
) -> bool {
    let base = unwrap_alias(v, def_map, graph);
    const_i32.get(&base).is_some_and(|&n| n >= 0) || resolve_len_obj(base, def_map, graph).is_some()
}

/// Runs bounds-check elimination across all natural loops in `graph`.
pub fn run_bce(graph: &mut OptGraph) {
    let dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);
    if loops.loops.is_empty() {
        return;
    }

    // Build quick lookup tables for constant ints and defining ops.
    let mut const_i32: HashMap<ValId, i32> = HashMap::new();
    let mut def_map: HashMap<ValId, (usize, usize)> = HashMap::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        for (ii, inst) in b.insts.iter().enumerate() {
            def_map.insert(inst.id, (bi, ii));
            if let Op::ConstI32(v) = inst.op {
                const_i32.insert(inst.id, v);
            }
        }
    }

    for lp in &loops.loops {
        let header_idx = lp.header.idx();

        // Check header exit branch: runs loop body while `then_bb` is entered.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = graph.blocks[header_idx].term
        else {
            continue;
        };
        if !lp.body_set.contains(&then_bb) || lp.body_set.contains(&else_bb) {
            continue;
        }

        let Some(&(c_bi, c_ii)) = def_map.get(&cond) else {
            continue;
        };
        let (cmp_kind, cmp_lhs, cmp_rhs) = match graph.blocks[c_bi].insts[c_ii].op {
            Op::CmpI32 { kind, lhs, rhs } => (kind, lhs, rhs),
            _ => continue,
        };

        // Determine upper bound `cmp_lhs < bound`.
        let bound = match cmp_kind {
            CmpKind::Lt => cmp_rhs,
            CmpKind::Le => {
                let Some(&(b_bi, b_ii)) = def_map.get(&cmp_rhs) else {
                    continue;
                };
                match graph.blocks[b_bi].insts[b_ii].op {
                    Op::ArithI32 {
                        op: ArithOp::Sub,
                        lhs,
                        rhs: Some(one),
                        ..
                    }
                    | Op::ArithI32Wrap {
                        op: ArithOp::Sub,
                        lhs,
                        rhs: Some(one),
                    } if const_i32.get(&one) == Some(&1) => lhs,
                    _ => continue,
                }
            }
            _ => continue,
        };

        // Find matching basic induction variable in header phis.
        let cmp_lhs_base = unwrap_alias(cmp_lhs, &def_map, graph);
        let mut matched_iv: Option<InductionVar> = None;
        for phi in &graph.blocks[header_idx].phis {
            if phi.id != cmp_lhs_base || phi.args.len() != 2 {
                continue;
            }
            let (start_val, back_val) = if lp.body_set.contains(&phi.args[0].0) {
                (phi.args[1].1, phi.args[0].1)
            } else if lp.body_set.contains(&phi.args[1].0) {
                (phi.args[0].1, phi.args[1].1)
            } else {
                continue;
            };

            let start_non_neg = const_i32.get(&start_val).is_some_and(|&s| s >= 0);
            if !start_non_neg {
                continue;
            }

            let Some(&(inc_bi, inc_ii)) = def_map.get(&back_val) else {
                continue;
            };
            let step = match graph.blocks[inc_bi].insts[inc_ii].op {
                Op::ArithI32 {
                    op: ArithOp::Add,
                    lhs,
                    rhs: Some(rhs),
                    ..
                }
                | Op::ArithI32Wrap {
                    op: ArithOp::Add,
                    lhs,
                    rhs: Some(rhs),
                } => {
                    if lhs == phi.id {
                        const_i32.get(&rhs).copied()
                    } else if rhs == phi.id {
                        const_i32.get(&lhs).copied()
                    } else {
                        None
                    }
                }
                _ => None,
            };

            if let Some(step) = step
                && step > 0
            {
                matched_iv = Some(InductionVar {
                    phi_id: phi.id,
                    inc_val: back_val,
                    start_non_neg,
                    step,
                });
                break;
            }
        }

        let Some(iv) = matched_iv else {
            continue;
        };

        let loop_mutates_lengths = lp.body.iter().any(|&bb| {
            graph.blocks[bb.idx()]
                .insts
                .iter()
                .any(|inst| op_effects(&inst.op).intersects(Effects::LENGTHS))
        });

        let bound_base = unwrap_alias(bound, &def_map, graph);
        let bound_len_obj = if loop_mutates_lengths {
            None
        } else {
            resolve_len_obj(bound, &def_map, graph)
        };
        let bound_non_neg = is_non_neg_bound(bound, &const_i32, &def_map, graph);

        // Eliminate dominated `CheckBounds { idx: iv.phi_id, len: bound }` inside the loop body,
        // matching both direct `ValId` equality and identical `LoadSeqLen`/`ArrayLen`/`TypedArrayLen`
        // sequence owners (e.g. `i < a.length` and `const n = a.length; i < n`).
        for &bb in &lp.body {
            if !dom.dominates(then_bb, bb) {
                continue;
            }
            let n_insts = graph.blocks[bb.idx()].insts.len();
            for ii in 0..n_insts {
                if let Op::CheckBounds { idx, len, .. } = graph.blocks[bb.idx()].insts[ii].op {
                    let idx_match = unwrap_alias(idx, &def_map, graph) == iv.phi_id;
                    let len_match = unwrap_alias(len, &def_map, graph) == bound_base
                        || (bound_len_obj.is_some()
                            && resolve_len_obj(len, &def_map, graph) == bound_len_obj);
                    if idx_match && len_match {
                        graph.blocks[bb.idx()].insts[ii].op = Op::Nop;
                    }
                }
            }
        }

        // Since `0 <= i < bound` with non-negative `bound: i32` and `step == 1`,
        // `i + 1` cannot overflow signed `i32`.
        if iv.start_non_neg
            && iv.step == 1
            && bound_non_neg
            && let Some(&(inc_bi, inc_ii)) = def_map.get(&iv.inc_val)
            && let Op::ArithI32 { no_overflow, .. } = &mut graph.blocks[inc_bi].insts[inc_ii].op
        {
            *no_overflow = true;
        }
    }
}
