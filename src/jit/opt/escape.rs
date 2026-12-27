//! Pass 6: Escape analysis and intra-block scalar replacement.
//!
//! Identifies non-escaping object ([`Op::AllocObject`], [`Op::NewObject`]) and
//! array literal ([`Op::NewArray`]) allocations and scalar-replaces their
//! property loads / length reads intra-block, turning dead allocations, guards,
//! stores, and loads into [`Op::Nop`]. Runs up to 3 fixpoint iterations so
//! nested allocations whose outer container is eliminated can also be removed.

use std::collections::{HashMap, HashSet};

use super::{
    Facts, FrameState, Inst, Op, OptGraph, Repr, Terminator, ValId, rewrite_op_operands,
    visit_op_operands,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocKind {
    Object,
    Array(i32),
}

const MAX_ESCAPE_ITERS: usize = 3;

/// Runs escape analysis and intra-block scalar replacement on `graph`
/// (up to 3 fixpoint iterations).
///
/// For any [`Op::AllocObject`] / [`Op::NewObject`] allocation that:
/// - never appears in a `FrameState` (including inlined callers) of any
///   surviving instruction or [`Terminator::Deopt`],
/// - never appears in any phi argument or block terminator,
/// - is only used inside its defining basic block as the receiver of
///   `CheckShape`, `CheckShapeWritable`, `LoadField`, `StoreField`,
///   `SetPropTransition { define_own: true }`, `GetProp`, or `GetPropPoly`
///   (never as a stored value), and
/// - every `LoadField { obj, slot }` is preceded by a matching `StoreField` or
///   `SetPropTransition { define_own: true }` in the same block, and every
///   `GetProp`/`GetPropPoly` on `(obj, name_idx)` is preceded by a matching
///   `SetPropTransition { obj, name_idx, define_own: true }` with no
///   intervening `StoreField`,
///
/// replaces each load with the last stored `ValId` and turns the dead
/// allocation, guards, stores, and loads into [`Op::Nop`].
///
/// For any [`Op::NewArray`] allocation (`elems.len() <= i32::MAX`) that only
/// feeds `CheckSeq`, `CheckDenseVecArray`, `LoadSeqLen`, or `LoadDenseVecLen`
/// in its defining block (and never escapes through a surviving frame, phi, or
/// terminator), replaces each length load with `Op::ConstI32(len)` and turns
/// the allocation and guards into [`Op::Nop`].
pub fn run_escape(graph: &mut OptGraph) {
    for _ in 0..MAX_ESCAPE_ITERS {
        if !run_escape_iter(graph) {
            break;
        }
    }
}

fn run_escape_iter(graph: &mut OptGraph) -> bool {
    let mut candidates: HashMap<ValId, (usize, AllocKind)> = HashMap::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        for inst in &b.insts {
            match &inst.op {
                Op::AllocObject { .. } | Op::NewObject { .. } => {
                    candidates.insert(inst.id, (bi, AllocKind::Object));
                }
                Op::NewArray { elems, .. } if elems.len() <= i32::MAX as usize => {
                    candidates.insert(inst.id, (bi, AllocKind::Array(elems.len() as i32)));
                }
                _ => {}
            }
        }
    }
    if candidates.is_empty() {
        return false;
    }

    let mut escaped: HashSet<ValId> = HashSet::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if candidates.contains_key(&v) {
                    escaped.insert(v);
                }
            }
        }
        match b.term {
            Terminator::Return(v) => {
                if candidates.contains_key(&v) {
                    escaped.insert(v);
                }
            }
            Terminator::Branch { cond, .. } => {
                if candidates.contains_key(&cond) {
                    escaped.insert(cond);
                }
            }
            Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
        }
        for inst in &b.insts {
            match &inst.op {
                Op::CheckShape { obj, .. }
                | Op::CheckShapeWritable { obj, .. }
                | Op::LoadField { obj, .. }
                | Op::GetProp { obj, .. }
                | Op::GetPropPoly { obj, .. } => {
                    if let Some(&(def_bi, kind)) = candidates.get(obj)
                        && (def_bi != bi || kind != AllocKind::Object)
                    {
                        escaped.insert(*obj);
                    }
                }
                Op::StoreField { obj, val, .. } => {
                    if let Some(&(def_bi, kind)) = candidates.get(obj)
                        && (def_bi != bi || kind != AllocKind::Object || val == obj)
                    {
                        escaped.insert(*obj);
                    }
                    if candidates.contains_key(val) {
                        escaped.insert(*val);
                    }
                }
                Op::SetPropTransition {
                    obj,
                    val,
                    define_own: true,
                    ..
                } => {
                    if let Some(&(def_bi, kind)) = candidates.get(obj)
                        && (def_bi != bi || kind != AllocKind::Object || val == obj)
                    {
                        escaped.insert(*obj);
                    }
                    if candidates.contains_key(val) {
                        escaped.insert(*val);
                    }
                }
                Op::CheckSeq { obj, .. }
                | Op::CheckDenseVecArray { obj, .. }
                | Op::LoadSeqLen { obj, .. }
                | Op::LoadDenseVecLen { obj, .. } => {
                    if let Some(&(def_bi, kind)) = candidates.get(obj)
                        && (def_bi != bi || !matches!(kind, AllocKind::Array(_)))
                    {
                        escaped.insert(*obj);
                    }
                }
                other => {
                    visit_op_operands(other, |v| {
                        if candidates.contains_key(&v) {
                            escaped.insert(v);
                        }
                    });
                }
            }
        }
    }

    candidates.retain(|id, _| !escaped.contains(id));
    if candidates.is_empty() {
        return false;
    }

    // Verify every object load has a preceding matching store in the same block.
    let mut by_block: HashMap<usize, Vec<ValId>> = HashMap::new();
    for (&id, &(bi, _)) in &candidates {
        by_block.entry(bi).or_default().push(id);
    }

    let mut bad_loads: HashSet<ValId> = HashSet::new();
    for (&bi, ids) in &by_block {
        let obj_set: HashSet<ValId> = ids
            .iter()
            .copied()
            .filter(|id| {
                candidates
                    .get(id)
                    .is_some_and(|&(_, k)| k == AllocKind::Object)
            })
            .collect();
        if obj_set.is_empty() {
            continue;
        }
        let mut by_slot: HashSet<(ValId, u32)> = HashSet::new();
        let mut by_name: HashSet<(ValId, u16)> = HashSet::new();
        let mut slot_name: HashMap<(ValId, u32), u16> = HashMap::new();
        for inst in &graph.blocks[bi].insts {
            match inst.op {
                Op::StoreField { obj, slot, .. } if obj_set.contains(&obj) => {
                    by_slot.insert((obj, slot));
                    by_name.retain(|&(o, _)| o != obj);
                }
                Op::SetPropTransition {
                    obj,
                    name_idx,
                    slot,
                    define_own: true,
                    ..
                } if obj_set.contains(&obj) => {
                    if let Some(old_name) = slot_name.insert((obj, slot), name_idx)
                        && old_name != name_idx
                    {
                        by_name.remove(&(obj, old_name));
                    }
                    by_name.insert((obj, name_idx));
                    by_slot.insert((obj, slot));
                }
                Op::LoadField { obj, slot }
                    if obj_set.contains(&obj) && !by_slot.contains(&(obj, slot)) =>
                {
                    bad_loads.insert(obj);
                }
                Op::GetProp { obj, name_idx, .. } | Op::GetPropPoly { obj, name_idx, .. }
                    if obj_set.contains(&obj) && !by_name.contains(&(obj, name_idx)) =>
                {
                    bad_loads.insert(obj);
                }
                _ => {}
            }
        }
    }
    candidates.retain(|id, _| !bad_loads.contains(id));
    if candidates.is_empty() {
        return false;
    }

    // Sound surviving-frame escape fixpoint: a candidate escapes if it appears
    // in any frame (including inlined callers) referenced by a surviving
    // instruction or `Terminator::Deopt`.
    let mut frame_cands: HashMap<u32, Vec<ValId>> = HashMap::new();
    for (fi, frame) in graph.frames.iter().enumerate() {
        let mut cur = Some(frame);
        let mut found = Vec::new();
        while let Some(f) = cur {
            for &(_, v) in &f.live_regs {
                if candidates.contains_key(&v) {
                    found.push(v);
                }
            }
            cur = f.caller.as_deref();
        }
        if !found.is_empty() {
            frame_cands.insert(fi as u32, found);
        }
    }

    if !frame_cands.is_empty() {
        let mut newly_escaped: Vec<ValId> = Vec::new();
        loop {
            let mut surviving_frames: HashSet<u32> = HashSet::new();
            for (bi, b) in graph.blocks.iter().enumerate() {
                if let Terminator::Deopt { frame } = b.term {
                    surviving_frames.insert(frame);
                }
                for inst in &b.insts {
                    if is_eliminated_for_candidate(inst, bi, &candidates) {
                        continue;
                    }
                    if let Some(frame) = op_frame(&inst.op) {
                        surviving_frames.insert(frame);
                    }
                }
            }

            newly_escaped.clear();
            for &frame in &surviving_frames {
                if let Some(cands) = frame_cands.get(&frame) {
                    for &c in cands {
                        if candidates.contains_key(&c) {
                            newly_escaped.push(c);
                        }
                    }
                }
            }
            if newly_escaped.is_empty() {
                break;
            }
            for &c in &newly_escaped {
                candidates.remove(&c);
            }
            if candidates.is_empty() {
                return false;
            }
        }
    }

    let mut replacements: HashMap<ValId, ValId> = HashMap::new();
    let mut eliminated_any = false;
    for (&bi, ids) in &by_block {
        let active: HashMap<ValId, AllocKind> = ids
            .iter()
            .copied()
            .filter_map(|id| candidates.get(&id).map(|&(_, k)| (id, k)))
            .collect();
        if active.is_empty() {
            continue;
        }
        let mut last_by_slot: HashMap<(ValId, u32), ValId> = HashMap::new();
        let mut last_by_name: HashMap<(ValId, u16), ValId> = HashMap::new();
        for inst in &mut graph.blocks[bi].insts {
            if active.contains_key(&inst.id) {
                inst.op = Op::Nop;
                eliminated_any = true;
                continue;
            }
            match inst.op {
                Op::CheckShape { obj, .. } | Op::CheckShapeWritable { obj, .. }
                    if active.get(&obj) == Some(&AllocKind::Object) =>
                {
                    inst.op = Op::Nop;
                }
                Op::StoreField { obj, slot, val }
                    if active.get(&obj) == Some(&AllocKind::Object) =>
                {
                    let resolved = resolve_val(&replacements, val);
                    last_by_slot.insert((obj, slot), resolved);
                    last_by_name.retain(|&(o, _), _| o != obj);
                    inst.op = Op::Nop;
                }
                Op::SetPropTransition {
                    obj,
                    name_idx,
                    val,
                    slot,
                    define_own: true,
                    ..
                } if active.get(&obj) == Some(&AllocKind::Object) => {
                    let resolved = resolve_val(&replacements, val);
                    last_by_name.insert((obj, name_idx), resolved);
                    last_by_slot.insert((obj, slot), resolved);
                    inst.op = Op::Nop;
                }
                Op::LoadField { obj, slot } if active.get(&obj) == Some(&AllocKind::Object) => {
                    if let Some(&v) = last_by_slot.get(&(obj, slot)) {
                        replacements.insert(inst.id, v);
                        inst.op = Op::Nop;
                    }
                }
                Op::GetProp { obj, name_idx, .. } | Op::GetPropPoly { obj, name_idx, .. }
                    if active.get(&obj) == Some(&AllocKind::Object) =>
                {
                    if let Some(&v) = last_by_name.get(&(obj, name_idx)) {
                        replacements.insert(inst.id, v);
                        inst.op = Op::Nop;
                    }
                }
                Op::CheckSeq { obj, .. } | Op::CheckDenseVecArray { obj, .. }
                    if matches!(active.get(&obj), Some(AllocKind::Array(_))) =>
                {
                    inst.op = Op::Nop;
                }
                Op::LoadSeqLen { obj, .. } | Op::LoadDenseVecLen { obj, .. } => {
                    if let Some(&AllocKind::Array(len)) = active.get(&obj) {
                        inst.op = Op::ConstI32(len);
                        inst.repr = Repr::I32;
                        inst.facts = Facts::int32(Some((len as i64, len as i64)));
                        eliminated_any = true;
                    }
                }
                _ => {}
            }
        }
    }

    if !replacements.is_empty() {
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
        for frame in &mut graph.frames {
            rewrite_frame_vals(frame, &replacements);
        }
    }

    eliminated_any
}

#[inline]
fn is_eliminated_for_candidate(
    inst: &Inst,
    bi: usize,
    candidates: &HashMap<ValId, (usize, AllocKind)>,
) -> bool {
    if candidates.contains_key(&inst.id) {
        return true;
    }
    match &inst.op {
        Op::CheckShape { obj, .. }
        | Op::CheckShapeWritable { obj, .. }
        | Op::LoadField { obj, .. }
        | Op::GetProp { obj, .. }
        | Op::GetPropPoly { obj, .. } => {
            matches!(candidates.get(obj), Some(&(def_bi, AllocKind::Object)) if def_bi == bi)
        }
        Op::StoreField { obj, val, .. }
        | Op::SetPropTransition {
            obj,
            val,
            define_own: true,
            ..
        } => {
            val != obj
                && matches!(candidates.get(obj), Some(&(def_bi, AllocKind::Object)) if def_bi == bi)
        }
        Op::CheckSeq { obj, .. }
        | Op::CheckDenseVecArray { obj, .. }
        | Op::LoadSeqLen { obj, .. }
        | Op::LoadDenseVecLen { obj, .. } => {
            matches!(candidates.get(obj), Some(&(def_bi, AllocKind::Array(_))) if def_bi == bi)
        }
        _ => false,
    }
}

/// Exhaustively returns the `frame: u32` index carried by `op`, if any.
#[inline]
fn op_frame(op: &Op) -> Option<u32> {
    match op {
        Op::BytecodeOp { frame, .. }
        | Op::CheckInt { frame, .. }
        | Op::CheckNumber { frame, .. }
        | Op::CheckBool { frame, .. }
        | Op::CheckShape { frame, .. }
        | Op::CheckShapeWritable { frame, .. }
        | Op::CheckSeq { frame, .. }
        | Op::CheckDenseArray { frame, .. }
        | Op::CheckTypedArray { frame, .. }
        | Op::CheckBounds { frame, .. }
        | Op::CheckCallee { frame, .. }
        | Op::CheckValidityCell { frame, .. }
        | Op::CheckNotHole { frame, .. }
        | Op::CheckIterationIntact { frame, .. }
        | Op::CheckArrayMethod { frame, .. }
        | Op::CheckArraySpeciesOk { frame, .. }
        | Op::TruncF64ToI32 { frame, .. }
        | Op::ArithI32 { frame, .. }
        | Op::CmpBoxed { frame, .. }
        | Op::GenericArith { frame, .. }
        | Op::GenericBit { frame, .. }
        | Op::GenericToNumeric { frame, .. }
        | Op::LoadSeqLen { frame, .. }
        | Op::LoadSeqDataPtr { frame, .. }
        | Op::CheckDenseVecArray { frame, .. }
        | Op::LoadDenseVecLen { frame, .. }
        | Op::LoadDenseVecDataPtr { frame, .. }
        | Op::LoadDenseVecElem { frame, .. }
        | Op::LoadSeqElement { frame, .. }
        | Op::StoreSeqElement { frame, .. }
        | Op::GetGlobal { frame, .. }
        | Op::SetGlobal { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::GetProp { frame, .. }
        | Op::GetPropPoly { frame, .. }
        | Op::GetPropMega { frame, .. }
        | Op::GetIndexSlow { frame, .. }
        | Op::GetIndexKeyed { frame, .. }
        | Op::HasProp { frame, .. }
        | Op::ObjectKeys { frame, .. }
        | Op::ForInHasKey { frame, .. }
        | Op::SetProp { frame, .. }
        | Op::SetPropPoly { frame, .. }
        | Op::SetPropMega { frame, .. }
        | Op::SetPropTransition { frame, .. }
        | Op::GetPrivate { frame, .. }
        | Op::SetPrivate { frame, .. }
        | Op::NewObject { frame, .. }
        | Op::NewArray { frame, .. }
        | Op::ArrayNewDense { frame, .. }
        | Op::ArrayPushOne { frame, .. }
        | Op::StoreCtx { frame, .. }
        | Op::Call { frame, .. }
        | Op::DirectNativeCall { frame, .. }
        | Op::GenericCall { frame, .. } => Some(*frame),
        Op::ConstI32(_)
        | Op::ConstF64(_)
        | Op::ConstBool(_)
        | Op::ConstUndef
        | Op::ConstNull
        | Op::ConstBoxed(_)
        | Op::Param(_)
        | Op::LoadReg { .. }
        | Op::LoadConstStr { .. }
        | Op::This
        | Op::UnboxI32(_)
        | Op::UnboxF64(_)
        | Op::UnboxBool(_)
        | Op::BoxI32(_)
        | Op::BoxF64(_)
        | Op::BoxBool(_)
        | Op::I32ToF64(_)
        | Op::F64ToI32(_)
        | Op::ArithI32Wrap { .. }
        | Op::ArithF64 { .. }
        | Op::BitI32 { .. }
        | Op::CmpI32 { .. }
        | Op::CmpF64 { .. }
        | Op::Truthy(_)
        | Op::NotBool(_)
        | Op::ArrayLen { .. }
        | Op::ArrayDataPtr { .. }
        | Op::TypedArrayLen { .. }
        | Op::TypedArrayDataPtr { .. }
        | Op::LoadSeqTag { .. }
        | Op::LoadElement { .. }
        | Op::StoreElement { .. }
        | Op::LoadField { .. }
        | Op::ForInSnapShape { .. }
        | Op::ForInSnapPacked { .. }
        | Op::StoreField { .. }
        | Op::AllocObject { .. }
        | Op::PushTry { .. }
        | Op::PopTry
        | Op::Typeof { .. }
        | Op::AllocClosure { .. }
        | Op::Copy(_)
        | Op::Nop => None,
    }
}

fn rewrite_frame_vals(frame: &mut FrameState, replacements: &HashMap<ValId, ValId>) {
    for (_, v) in &mut frame.live_regs {
        *v = resolve_val(replacements, *v);
    }
    if let Some(caller) = frame.caller.as_deref_mut() {
        rewrite_frame_vals(caller, replacements);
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
