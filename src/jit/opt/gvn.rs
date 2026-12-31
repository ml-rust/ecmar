//! Pass 3: Dominator-tree Global Value Numbering (GVN) and redundant check elimination.
//!
//! Walks the dominator tree in preorder maintaining available checks, metadata loads,
//! and pure expressions with scoped undo logs. Any instruction whose [`op_effects`]
//! intersects a tracked entry's [`op_reads_effects`] invalidates that entry.

use std::collections::HashMap;

use super::{
    ArithOp, BitOp, BlockId, CmpKind, DomTree, Effects, Op, OptGraph, TaKind, ValId, op_effects,
    op_reads_effects,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ExprKey {
    CheckInt(ValId),
    CheckNumber(ValId),
    CheckBool(ValId),
    CheckDenseArray(ValId),
    CheckTypedArray(ValId, TaKind),
    CheckShape(ValId, u32),
    CheckShapeWritable(ValId, u32),
    CheckSeq(ValId),
    CheckCallee(ValId, u32),
    CheckValidityCell(u32, u32),
    CheckNotHole(ValId),
    CheckIterationIntact,
    CheckFnApplyIntact(ValId),
    CheckArrayMethod(ValId, u8),
    CheckArrayProtoMethod(ValId, u8),
    CheckCollectionProtoMethod(ValId, u8),
    CheckArraySpeciesOk(ValId),
    LoadConstStr(u16),
    ArrayLen(ValId),
    ArrayDataPtr(ValId),
    TypedArrayLen(ValId),
    TypedArrayDataPtr(ValId),
    LoadSeqLen(ValId),
    LoadSeqDataPtr(ValId),
    LoadSeqTag(ValId),
    GetGlobal(u16, bool),
    LoadCtx(u16, u16, bool),
    LoadFnCtx(ValId),
    LoadCtxFrom(ValId, u16, u16, bool),
    LoadField(ValId, u32),
    UnboxI32(ValId),
    UnboxF64(ValId),
    UnboxBool(ValId),
    I32ToF64(ValId),
    F64ToI32(ValId),
    ConstI32(i32),
    ConstF64(u64),
    ConstBool(bool),
    ConstUndef,
    ConstNull,
    ArithI32Wrap(ArithOp, ValId, Option<ValId>),
    ArithF64(ArithOp, ValId, Option<ValId>),
    BitI32(BitOp, ValId, Option<ValId>),
    CmpI32(CmpKind, ValId, ValId),
    CmpF64(CmpKind, ValId, ValId),
}

impl ExprKey {
    fn from_op(op: &Op) -> Option<(Self, bool)> {
        // Returns (key, is_check_only).
        match *op {
            Op::CheckInt { val, .. } => Some((Self::CheckInt(val), true)),
            Op::CheckNumber { val, .. } => Some((Self::CheckNumber(val), true)),
            Op::CheckBool { val, .. } => Some((Self::CheckBool(val), true)),
            Op::CheckDenseArray { obj, .. } => Some((Self::CheckDenseArray(obj), true)),
            Op::CheckTypedArray { obj, kind, .. } => Some((Self::CheckTypedArray(obj, kind), true)),
            Op::CheckShape { obj, shape, .. } => Some((Self::CheckShape(obj, shape), true)),
            Op::CheckShapeWritable { obj, shape, .. } => {
                Some((Self::CheckShapeWritable(obj, shape), true))
            }
            Op::CheckSeq { obj, .. } => Some((Self::CheckSeq(obj), true)),
            Op::CheckCallee {
                callee, proto_id, ..
            } => Some((Self::CheckCallee(callee, proto_id), true)),
            Op::CheckValidityCell {
                cell_id,
                expected_version,
                ..
            } => Some((Self::CheckValidityCell(cell_id, expected_version), true)),
            Op::CheckNotHole { val, .. } => Some((Self::CheckNotHole(val), true)),
            Op::CheckIterationIntact { .. } => Some((Self::CheckIterationIntact, true)),
            Op::CheckFnApplyIntact { callee, .. } => Some((Self::CheckFnApplyIntact(callee), true)),
            Op::CheckArrayMethod {
                callee, builtin_id, ..
            } => Some((Self::CheckArrayMethod(callee, builtin_id), true)),
            Op::CheckArrayProtoMethod {
                arr, builtin_id, ..
            } => Some((Self::CheckArrayProtoMethod(arr, builtin_id), true)),
            Op::CheckCollectionProtoMethod {
                recv, builtin_id, ..
            } => Some((Self::CheckCollectionProtoMethod(recv, builtin_id), true)),
            Op::CheckArraySpeciesOk { arr, .. } => Some((Self::CheckArraySpeciesOk(arr), true)),
            Op::LoadConstStr { const_idx } => Some((Self::LoadConstStr(const_idx), false)),
            Op::ArrayLen { arr } => Some((Self::ArrayLen(arr), false)),
            Op::ArrayDataPtr { arr } => Some((Self::ArrayDataPtr(arr), false)),
            Op::TypedArrayLen { ta } => Some((Self::TypedArrayLen(ta), false)),
            Op::TypedArrayDataPtr { ta } => Some((Self::TypedArrayDataPtr(ta), false)),
            Op::LoadSeqLen { obj, .. } => Some((Self::LoadSeqLen(obj), false)),
            Op::LoadSeqDataPtr { obj, .. } => Some((Self::LoadSeqDataPtr(obj), false)),
            Op::LoadSeqTag { obj } => Some((Self::LoadSeqTag(obj), false)),
            Op::GetGlobal {
                name_idx,
                allow_missing_for_typeof,
                ..
            } => Some((Self::GetGlobal(name_idx, allow_missing_for_typeof), false)),
            Op::LoadCtx {
                depth,
                slot,
                checked,
                ..
            } => Some((Self::LoadCtx(depth, slot, checked), false)),
            Op::LoadFnCtx { func } => Some((Self::LoadFnCtx(func), false)),
            Op::LoadCtxFrom {
                ctx_id,
                depth,
                slot,
                checked,
                ..
            } => Some((Self::LoadCtxFrom(ctx_id, depth, slot, checked), false)),
            Op::LoadField { obj, slot } => Some((Self::LoadField(obj, slot), false)),
            Op::UnboxI32(v) => Some((Self::UnboxI32(v), false)),
            Op::UnboxF64(v) => Some((Self::UnboxF64(v), false)),
            Op::UnboxBool(v) => Some((Self::UnboxBool(v), false)),
            Op::I32ToF64(v) => Some((Self::I32ToF64(v), false)),
            Op::F64ToI32(v) => Some((Self::F64ToI32(v), false)),
            Op::ConstI32(v) => Some((Self::ConstI32(v), false)),
            Op::ConstF64(v) => Some((Self::ConstF64(v.to_bits()), false)),
            Op::ConstBool(v) => Some((Self::ConstBool(v), false)),
            Op::ConstUndef => Some((Self::ConstUndef, false)),
            Op::ConstNull => Some((Self::ConstNull, false)),
            Op::ArithI32Wrap { op, lhs, rhs } => Some((Self::ArithI32Wrap(op, lhs, rhs), false)),
            Op::ArithF64 { op, lhs, rhs } => Some((Self::ArithF64(op, lhs, rhs), false)),
            Op::BitI32 { op, lhs, rhs } => Some((Self::BitI32(op, lhs, rhs), false)),
            Op::CmpI32 { kind, lhs, rhs } => Some((Self::CmpI32(kind, lhs, rhs), false)),
            Op::CmpF64 { kind, lhs, rhs } => Some((Self::CmpF64(kind, lhs, rhs), false)),
            _ => None,
        }
    }
}

#[derive(Default)]
struct GlobalKills {
    all: bool,
    slots: Vec<u16>,
}

impl GlobalKills {
    fn union_op(&mut self, op: &Op) {
        if let Op::SetGlobal { name_idx, .. } = *op {
            if !self.all && !self.slots.contains(&name_idx) {
                self.slots.push(name_idx);
            }
        } else if op_effects(op).intersects(Effects::GLOBALS) {
            self.all = true;
            self.slots.clear();
        }
    }

    fn kills(&self, key: &ExprKey, reads: Effects) -> bool {
        if !reads.intersects(Effects::GLOBALS) {
            return false;
        }
        if self.all {
            return true;
        }
        if self.slots.is_empty() {
            return false;
        }
        match key {
            ExprKey::GetGlobal(name_idx, _) => self.slots.contains(name_idx),
            ExprKey::LoadCtx(..) | ExprKey::LoadCtxFrom(..) => false,
            _ => true,
        }
    }
}

enum UndoEntry {
    Inserted(ExprKey),
    Removed(ExprKey, (ValId, Effects)),
}

/// Eliminates trivial phis whose non-self incoming arguments all agree on one dominating value.
fn simplify_trivial_phis(graph: &mut OptGraph) {
    let dom = DomTree::compute(graph);
    let mut def_block: HashMap<ValId, BlockId> = HashMap::new();
    for b in &graph.blocks {
        for phi in &b.phis {
            def_block.insert(phi.id, b.id);
        }
        for inst in &b.insts {
            def_block.insert(inst.id, b.id);
        }
    }
    loop {
        let mut subst: HashMap<ValId, ValId> = HashMap::new();
        for b in &mut graph.blocks {
            let mut keep = Vec::with_capacity(b.phis.len());
            for phi in b.phis.drain(..) {
                let mut unique: Option<ValId> = None;
                let mut trivial = true;
                for &(_, arg) in &phi.args {
                    if arg == phi.id {
                        continue;
                    }
                    match unique {
                        None => unique = Some(arg),
                        Some(u) if u == arg => {}
                        Some(_) => {
                            trivial = false;
                            break;
                        }
                    }
                }
                if trivial
                    && let Some(u) = unique
                    && def_block.get(&u).is_some_and(|&db| dom.dominates(db, b.id))
                {
                    subst.insert(phi.id, u);
                } else {
                    keep.push(phi);
                }
            }
            b.phis = keep;
        }
        if subst.is_empty() {
            break;
        }
        graph.apply_value_subst(&subst);
    }
}

/// Runs dominator-tree GVN and redundant check elimination on `graph`.
pub fn run_gvn(graph: &mut OptGraph) {
    simplify_trivial_phis(graph);
    let dom = DomTree::compute(graph);
    if dom.rpo.is_empty() {
        return;
    }

    let mut avail: HashMap<ExprKey, (ValId, Effects)> = HashMap::new();
    let mut subst: HashMap<ValId, ValId> = HashMap::new();

    visit_block(graph, &dom, graph.entry, &mut avail, &mut subst);

    if !subst.is_empty() {
        graph.apply_value_subst(&subst);
    }
}

fn visit_block(
    graph: &mut OptGraph,
    dom: &DomTree,
    bb: BlockId,
    avail: &mut HashMap<ExprKey, (ValId, Effects)>,
    subst: &mut HashMap<ValId, ValId>,
) {
    let mut undo: Vec<UndoEntry> = Vec::new();
    let bi = bb.idx();

    // At a merge block (`preds.len() > 1`), any path from `idom(bb)` to `bb`
    // (including loop back-edges through `bb`) may write effects that invalidate
    // effect-reading entries inherited from `idom(bb)`.
    if graph.blocks[bi].preds.len() > 1 {
        let stop = dom.idom[bi];
        let mut seen = vec![false; graph.blocks.len()];
        let mut stack: Vec<BlockId> = graph.blocks[bi].preds.clone();
        let mut merge_eff = Effects::NONE;
        let mut merge_globals = GlobalKills::default();
        while let Some(p) = stack.pop() {
            let pi = p.idx();
            if Some(p) == stop || seen[pi] {
                continue;
            }
            seen[pi] = true;
            for inst in &graph.blocks[pi].insts {
                merge_globals.union_op(&inst.op);
                if !matches!(inst.op, Op::SetGlobal { .. }) {
                    merge_eff = merge_eff.union(op_effects(&inst.op));
                }
            }
            if merge_eff == Effects::ALL {
                merge_globals.all = true;
                break;
            }
            for &pred in &graph.blocks[pi].preds {
                if !seen[pred.idx()] && Some(pred) != stop {
                    stack.push(pred);
                }
            }
        }
        if !merge_eff.is_empty() || merge_globals.all || !merge_globals.slots.is_empty() {
            let killed: Vec<ExprKey> = avail
                .iter()
                .filter_map(|(&k, &(_, reads))| {
                    if reads.intersects(merge_eff) || merge_globals.kills(&k, reads) {
                        Some(k)
                    } else {
                        None
                    }
                })
                .collect();
            for k in killed {
                if let Some(prev) = avail.remove(&k) {
                    undo.push(UndoEntry::Removed(k, prev));
                }
            }
        }
    }

    for inst in &mut graph.blocks[bi].insts {
        if let Op::Copy(src) = inst.op {
            subst.insert(inst.id, src);
            inst.op = Op::Nop;
            continue;
        }

        if let Some((key, is_check)) = ExprKey::from_op(&inst.op) {
            if let Some(&(existing, _)) = avail.get(&key) {
                if !is_check {
                    subst.insert(inst.id, existing);
                }
                inst.op = Op::Nop;
                continue;
            }
            let reads = op_reads_effects(&inst.op);
            avail.insert(key, (inst.id, reads));
            undo.push(UndoEntry::Inserted(key));
        }

        if let Op::SetGlobal { name_idx, .. } = inst.op {
            let killed: Vec<ExprKey> = avail
                .iter()
                .filter_map(|(&k, &(_, reads))| {
                    if !reads.intersects(Effects::GLOBALS) {
                        return None;
                    }
                    let hit = match k {
                        ExprKey::GetGlobal(g, _) => g == name_idx,
                        ExprKey::LoadCtx(..) | ExprKey::LoadCtxFrom(..) => false,
                        _ => true,
                    };
                    hit.then_some(k)
                })
                .collect();
            for k in killed {
                if let Some(prev) = avail.remove(&k) {
                    undo.push(UndoEntry::Removed(k, prev));
                }
            }
        } else {
            let eff = op_effects(&inst.op);
            if !eff.is_empty() {
                let killed: Vec<ExprKey> = avail
                    .iter()
                    .filter_map(
                        |(&k, &(_, reads))| {
                            if reads.intersects(eff) { Some(k) } else { None }
                        },
                    )
                    .collect();
                for k in killed {
                    if let Some(prev) = avail.remove(&k) {
                        undo.push(UndoEntry::Removed(k, prev));
                    }
                }
            }
        }
    }

    let children = dom.children[bi].clone();
    for child in children {
        visit_block(graph, dom, child, avail, subst);
    }

    // Restore parent scope in reverse order.
    for entry in undo.into_iter().rev() {
        match entry {
            UndoEntry::Inserted(k) => {
                avail.remove(&k);
            }
            UndoEntry::Removed(k, prev) => {
                avail.insert(k, prev);
            }
        }
    }
}
