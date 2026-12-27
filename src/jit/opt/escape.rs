//! Pass 6: Escape analysis and scalar-replacement scaffold.
//!
//! Identifies [`Op::AllocObject`] and [`Op::AllocClosure`] allocations that do not
//! escape the compiled function so Parts D4/D5 can scalar-replace them into registers
//! and materialize them only inside cold deoptimization exits. When no allocations
//! are present this pass returns immediately.

use std::collections::{HashMap, HashSet};

use super::{Op, OptGraph, Terminator, ValId, rewrite_op_operands, visit_op_operands};

/// Runs escape analysis and intra-block scalar replacement on `graph`.
///
/// For any [`Op::AllocObject`] or [`Op::NewObject`] allocation that:
/// - never appears in any deopt `FrameState` (including inlined callers),
/// - never appears in any phi argument or block terminator,
/// - is only used inside its defining basic block as the receiver of
///   `CheckShape`, `CheckShapeWritable`, `LoadField`, or `StoreField`
///   (never as a stored value), and
/// - every `LoadField { obj, slot }` is preceded by a `StoreField { obj, slot, val }`
///   in the same block,
///
/// replaces each `LoadField` with the last stored `ValId` and turns the dead
/// allocation, guards, stores, and loads into [`Op::Nop`].
pub fn run_escape(graph: &mut OptGraph) {
    let mut alloc_block: HashMap<ValId, usize> = HashMap::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        for inst in &b.insts {
            if matches!(inst.op, Op::AllocObject { .. } | Op::NewObject { .. }) {
                alloc_block.insert(inst.id, bi);
            }
        }
    }
    if alloc_block.is_empty() {
        return;
    }

    let mut escaped: HashSet<ValId> = HashSet::new();
    for frame in &graph.frames {
        let mut cur = Some(frame);
        while let Some(f) = cur {
            for &(_, v) in &f.live_regs {
                if alloc_block.contains_key(&v) {
                    escaped.insert(v);
                }
            }
            cur = f.caller.as_deref();
        }
    }

    for (bi, b) in graph.blocks.iter().enumerate() {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if alloc_block.contains_key(&v) {
                    escaped.insert(v);
                }
            }
        }
        match b.term {
            Terminator::Return(v) => {
                if alloc_block.contains_key(&v) {
                    escaped.insert(v);
                }
            }
            Terminator::Branch { cond, .. } => {
                if alloc_block.contains_key(&cond) {
                    escaped.insert(cond);
                }
            }
            Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
        }
        for inst in &b.insts {
            match &inst.op {
                Op::CheckShape { obj, .. }
                | Op::CheckShapeWritable { obj, .. }
                | Op::LoadField { obj, .. } => {
                    if let Some(&def_bi) = alloc_block.get(obj)
                        && def_bi != bi
                    {
                        escaped.insert(*obj);
                    }
                }
                Op::StoreField { obj, val, .. } => {
                    if let Some(&def_bi) = alloc_block.get(obj)
                        && (def_bi != bi || val == obj)
                    {
                        escaped.insert(*obj);
                    }
                    if alloc_block.contains_key(val) {
                        escaped.insert(*val);
                    }
                }
                other => {
                    visit_op_operands(other, |v| {
                        if alloc_block.contains_key(&v) {
                            escaped.insert(v);
                        }
                    });
                }
            }
        }
    }

    alloc_block.retain(|id, _| !escaped.contains(id));
    if alloc_block.is_empty() {
        return;
    }

    // Verify every `LoadField` on a candidate allocation has a dominating `StoreField` in the same block.
    let mut stored_slots: HashMap<(ValId, u32), ()> = HashMap::new();
    let mut bad_loads: HashSet<ValId> = HashSet::new();
    let mut by_block: HashMap<usize, Vec<ValId>> = HashMap::new();
    for (&id, &bi) in &alloc_block {
        by_block.entry(bi).or_default().push(id);
    }
    for (&bi, ids) in &by_block {
        let id_set: HashSet<ValId> = ids.iter().copied().collect();
        for inst in &graph.blocks[bi].insts {
            match inst.op {
                Op::StoreField { obj, slot, .. } if id_set.contains(&obj) => {
                    stored_slots.insert((obj, slot), ());
                }
                Op::LoadField { obj, slot }
                    if id_set.contains(&obj) && !stored_slots.contains_key(&(obj, slot)) =>
                {
                    bad_loads.insert(obj);
                }
                _ => {}
            }
        }
    }
    alloc_block.retain(|id, _| !bad_loads.contains(id));
    if alloc_block.is_empty() {
        return;
    }

    let mut replacements: HashMap<ValId, ValId> = HashMap::new();
    let mut last_val: HashMap<(ValId, u32), ValId> = HashMap::new();
    for (&bi, ids) in &by_block {
        let id_set: HashSet<ValId> = ids
            .iter()
            .copied()
            .filter(|id| alloc_block.contains_key(id))
            .collect();
        if id_set.is_empty() {
            continue;
        }
        for inst in &mut graph.blocks[bi].insts {
            if id_set.contains(&inst.id) {
                inst.op = Op::Nop;
                continue;
            }
            match inst.op {
                Op::CheckShape { obj, .. } | Op::CheckShapeWritable { obj, .. }
                    if id_set.contains(&obj) =>
                {
                    inst.op = Op::Nop;
                }
                Op::StoreField { obj, slot, val } if id_set.contains(&obj) => {
                    let resolved = resolve_val(&replacements, val);
                    last_val.insert((obj, slot), resolved);
                    inst.op = Op::Nop;
                }
                Op::LoadField { obj, slot } if id_set.contains(&obj) => {
                    if let Some(&v) = last_val.get(&(obj, slot)) {
                        replacements.insert(inst.id, v);
                        inst.op = Op::Nop;
                    }
                }
                _ => {}
            }
        }
    }

    if replacements.is_empty() {
        return;
    }

    for b in &mut graph.blocks {
        for phi in &mut b.phis {
            for (_, v) in &mut phi.args {
                *v = resolve_val(&replacements, *v);
            }
        }
        for inst in &mut b.insts {
            rewrite_op_operands(&mut inst.op, |v| resolve_val(&replacements, v));
        }
        match &mut b.term {
            Terminator::Return(v) => *v = resolve_val(&replacements, *v),
            Terminator::Branch { cond, .. } => *cond = resolve_val(&replacements, *cond),
            Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
        }
    }
}

#[inline]
fn resolve_val(replacements: &HashMap<ValId, ValId>, mut v: ValId) -> ValId {
    let mut steps = 0;
    while let Some(&next) = replacements.get(&v) {
        if next == v || steps >= 16 {
            break;
        }
        v = next;
        steps += 1;
    }
    v
}

/// Returns all `AllocObject` / `NewObject` / `AllocClosure` [`ValId`]s that do not escape `graph`.
pub fn find_non_escaping_allocs(graph: &OptGraph) -> Vec<ValId> {
    let mut allocs = Vec::new();
    for b in &graph.blocks {
        for inst in &b.insts {
            if matches!(
                inst.op,
                Op::AllocObject { .. } | Op::NewObject { .. } | Op::AllocClosure { .. }
            ) {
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
                Op::CheckShape { .. } | Op::CheckShapeWritable { .. } | Op::LoadField { .. } => {}
                Op::StoreField { val, .. } => {
                    escaped.insert(*val);
                }
                other => {
                    visit_op_operands(other, |v| {
                        escaped.insert(v);
                    });
                }
            }
        }
        match b.term {
            Terminator::Return(v) => {
                escaped.insert(v);
            }
            Terminator::Branch { cond, .. } => {
                escaped.insert(cond);
            }
            Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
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
