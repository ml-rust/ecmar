//! Pass 6: Escape analysis and scalar-replacement scaffold.
//!
//! Identifies [`Op::AllocObject`] and [`Op::AllocClosure`] allocations that do not
//! escape the compiled function so Parts D4/D5 can scalar-replace them into registers
//! and materialize them only inside cold deoptimization exits. When no allocations
//! are present this pass returns immediately.

use std::collections::HashSet;

use super::{Op, OptGraph, Terminator, ValId};

/// Runs escape analysis on `graph`.
///
/// Currently a lightweight scaffold that computes non-escaping allocations once
/// [`Op::AllocObject`] / [`Op::AllocClosure`] nodes are emitted (Parts D4/D5).
pub fn run_escape(graph: &mut OptGraph) {
    let _non_escaping = find_non_escaping_allocs(graph);
}

/// Returns all `AllocObject` / `AllocClosure` [`ValId`]s that do not escape `graph`.
pub fn find_non_escaping_allocs(graph: &OptGraph) -> Vec<ValId> {
    let mut allocs = Vec::new();
    for b in &graph.blocks {
        for inst in &b.insts {
            if matches!(inst.op, Op::AllocObject { .. } | Op::AllocClosure { .. }) {
                allocs.push(inst.id);
            }
        }
    }
    if allocs.is_empty() {
        return allocs;
    }

    let mut escaped: HashSet<ValId> = HashSet::new();
    for b in &graph.blocks {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                escaped.insert(v);
            }
        }
        for inst in &b.insts {
            match &inst.op {
                Op::StoreElement { val, .. } => {
                    escaped.insert(*val);
                }
                Op::StoreField { val, .. } => {
                    escaped.insert(*val);
                }
                Op::GenericCall { callee, args, .. } => {
                    escaped.insert(*callee);
                    for &a in args {
                        escaped.insert(a);
                    }
                }
                _ => {}
            }
        }
        if let Terminator::Return(v) = b.term {
            escaped.insert(v);
        }
    }
    for frame in &graph.frames {
        let mut cur = Some(frame);
        while let Some(f) = cur {
            for &(_, v) in &f.live_regs {
                escaped.insert(v);
            }
            cur = f.caller.as_deref();
        }
    }

    allocs.retain(|id| !escaped.contains(id));
    allocs
}
