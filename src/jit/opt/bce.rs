//! Pass 5: Bounds-Check Elimination (BCE) and induction-variable overflow elimination.
//!
//! Recognizes basic induction variables `i = phi(start, i + step)` with `step > 0`
//! and `start >= 0`, guarded by a loop exit condition `i < bound` (or `i <= bound - 1`).
//! Eliminates dominated `CheckBounds { idx: i, len: bound }` ops and marks `i + 1` as
//! `no_overflow` when `bound` is a non-negative `i32` length.

use std::collections::HashMap;

use super::{ArithOp, CmpKind, DomTree, LoopInfo, Op, OptGraph, Terminator, ValId};

struct InductionVar {
    phi_id: ValId,
    inc_val: ValId,
    start_non_neg: bool,
    step: i32,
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
        let mut matched_iv: Option<InductionVar> = None;
        for phi in &graph.blocks[header_idx].phis {
            if phi.id != cmp_lhs || phi.args.len() != 2 {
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

        // Eliminate dominated `CheckBounds { idx: iv.phi_id, len: bound }` inside the loop body.
        for &bb in &lp.body {
            if !dom.dominates(then_bb, bb) {
                continue;
            }
            for inst in &mut graph.blocks[bb.idx()].insts {
                if let Op::CheckBounds { idx, len, .. } = inst.op
                    && idx == iv.phi_id
                    && len == bound
                {
                    inst.op = Op::Nop;
                }
            }
        }

        // Since `i < bound` with `bound: i32` and `step == 1`, `i + 1` cannot overflow signed `i32`.
        if iv.start_non_neg
            && iv.step == 1
            && let Some(&(inc_bi, inc_ii)) = def_map.get(&iv.inc_val)
            && let Op::ArithI32 { no_overflow, .. } = &mut graph.blocks[inc_bi].insts[inc_ii].op
        {
            *no_overflow = true;
        }
    }
}
