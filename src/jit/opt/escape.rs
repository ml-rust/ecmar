//! Pass 6: Escape analysis and scalar replacement (intra-block and dominated cross-block diamonds).
//!
//! Identifies non-escaping object ([`Op::AllocObject`], [`Op::NewObject`]) and
//! array literal ([`Op::NewArray`]) allocations and scalar-replaces their
//! property loads / length reads, turning dead allocations, guards, stores, and
//! loads into [`Op::Nop`]. For objects allocated before an `if`/`else` diamond
//! (or any region dominated by the allocation block), tracks per-slot and
//! per-property values in RPO order and inserts SSA [`Phi`] nodes at merge
//! blocks when all predecessor paths supply a known value. Runs up to 3
//! fixpoint iterations so nested allocations whose outer container is
//! eliminated can also be removed.

use std::collections::{HashMap, HashSet};

use super::{
    BlockId, DomTree, Facts, FrameState, Inst, Op, OptGraph, Phi, Repr, Terminator, ValId,
    rewrite_op_operands, visit_op_operands,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocKind {
    Object,
    Array(i32),
}

const MAX_ESCAPE_ITERS: usize = 3;

/// Runs escape analysis and scalar replacement on `graph`
/// (up to 3 fixpoint iterations).
///
/// For any [`Op::AllocObject`] / [`Op::NewObject`] allocation that:
/// - never appears in a `FrameState` (including inlined callers) of any
///   surviving instruction or [`Terminator::Deopt`],
/// - never appears in any phi argument or block terminator,
/// - is only used inside blocks dominated by its defining block as the receiver
///   of `CheckShape`, `CheckShapeWritable`, `LoadField`, `StoreField`,
///   `SetPropTransition { define_own: true }`, `GetProp`, or `GetPropPoly`
///   (never as a stored value), and
/// - every `LoadField { obj, slot }` and `GetProp`/`GetPropPoly` on
///   `(obj, name_idx)` has a known dominating store value or a sound merge
///   [`Phi`] where all predecessor paths supply a known value (with no
///   unhandled loop-carried store),
///
/// replaces each load with the dominating value or inserted [`Phi`] and turns
/// the dead allocation, guards, stores, and loads into [`Op::Nop`].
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
    fuse_new_object_with_shape(graph);
    fuse_concat_n(graph);
    detect_uneliminated_loop_virtual_objects(graph);
}

fn detect_uneliminated_loop_virtual_objects(graph: &mut OptGraph) {
    if graph.needs_virtual_deopt_materialization {
        return;
    }
    let dom = DomTree::compute(graph);
    let loop_info = super::LoopInfo::find_loops(graph, &dom);
    if loop_info.loops.is_empty() {
        return;
    }
    let mut loop_objs: HashSet<ValId> = HashSet::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        let bb = BlockId(bi as u32);
        if !loop_info.loops.iter().any(|lp| lp.body_set.contains(&bb)) {
            continue;
        }
        for inst in &b.insts {
            if matches!(
                inst.op,
                Op::NewObject { .. } | Op::NewObjectWithShape { .. } | Op::AllocObject { .. }
            ) {
                loop_objs.insert(inst.id);
            }
        }
    }
    if loop_objs.is_empty() {
        return;
    }
    for b in &graph.blocks {
        match b.term {
            Terminator::Return(v) => {
                loop_objs.remove(&v);
            }
            Terminator::Branch { cond, .. } => {
                loop_objs.remove(&cond);
            }
            Terminator::Jump(_) | Terminator::Deopt { .. } | Terminator::Unreachable => {}
        }
        for inst in &b.insts {
            match &inst.op {
                Op::CheckShape { .. }
                | Op::CheckShapeWritable { .. }
                | Op::LoadField { .. }
                | Op::GetProp { .. }
                | Op::GetPropPoly { .. }
                | Op::GetPropMega { .. } => {}
                Op::StoreField { val, .. }
                | Op::SetProp { val, .. }
                | Op::SetPropPoly { val, .. }
                | Op::SetPropMega { val, .. }
                | Op::SetPropTransition { val, .. } => {
                    loop_objs.remove(val);
                }
                _ => {
                    visit_op_operands(&inst.op, |v| {
                        loop_objs.remove(&v);
                    });
                }
            }
        }
    }
    if !loop_objs.is_empty() {
        graph.needs_virtual_deopt_materialization = true;
    }
}

fn run_escape_iter(graph: &mut OptGraph) -> bool {
    let mut candidates: HashMap<ValId, (usize, AllocKind)> = HashMap::new();
    let mut preinit_slots: HashMap<ValId, Vec<(u32, ValId)>> = HashMap::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        for inst in &b.insts {
            match &inst.op {
                Op::AllocObject { .. } | Op::NewObject { .. } => {
                    candidates.insert(inst.id, (bi, AllocKind::Object));
                }
                Op::NewObjectWithShape { fields, .. } => {
                    candidates.insert(inst.id, (bi, AllocKind::Object));
                    preinit_slots.insert(inst.id, fields.to_vec());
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

    let dom = DomTree::compute(graph);
    let mut escaped: HashSet<ValId> = HashSet::new();
    for (bi, b) in graph.blocks.iter().enumerate() {
        let bi_id = BlockId(bi as u32);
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
                        && (kind != AllocKind::Object
                            || !dom.dominates(BlockId(def_bi as u32), bi_id))
                    {
                        escaped.insert(*obj);
                    }
                }
                Op::StoreField { obj, val, .. } => {
                    if let Some(&(def_bi, kind)) = candidates.get(obj)
                        && (kind != AllocKind::Object
                            || val == obj
                            || !dom.dominates(BlockId(def_bi as u32), bi_id))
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
                        && (kind != AllocKind::Object
                            || val == obj
                            || !dom.dominates(BlockId(def_bi as u32), bi_id))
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

    // Collect store sites for object candidates (needed for loop-header soundness).
    let obj_cands: Vec<(ValId, usize)> = candidates
        .iter()
        .filter_map(|(&id, &(def_bi, kind))| (kind == AllocKind::Object).then_some((id, def_bi)))
        .collect();
    let obj_def_block: HashMap<ValId, usize> = obj_cands.iter().copied().collect();

    let mut slot_store_blocks: HashMap<(ValId, u32), Vec<usize>> = HashMap::new();
    let mut name_store_blocks: HashMap<(ValId, u16), Vec<usize>> = HashMap::new();
    let mut any_store_field_blocks: HashMap<ValId, Vec<usize>> = HashMap::new();
    if !obj_def_block.is_empty() {
        for (bi, b) in graph.blocks.iter().enumerate() {
            for inst in &b.insts {
                match inst.op {
                    Op::StoreField { obj, slot, .. } if obj_def_block.contains_key(&obj) => {
                        slot_store_blocks.entry((obj, slot)).or_default().push(bi);
                        any_store_field_blocks.entry(obj).or_default().push(bi);
                    }
                    Op::SetPropTransition {
                        obj,
                        name_idx,
                        slot,
                        define_own: true,
                        ..
                    } if obj_def_block.contains_key(&obj) => {
                        slot_store_blocks.entry((obj, slot)).or_default().push(bi);
                        name_store_blocks
                            .entry((obj, name_idx))
                            .or_default()
                            .push(bi);
                    }
                    _ => {}
                }
            }
        }
    }

    // Cross-block RPO dataflow for object candidates.
    // Every load must see a known stored value (or a sound diamond Phi where all
    // predecessor paths are known). Unprocessed predecessors (loop backedges)
    // invalidate any slot/name that has a store not strictly dominating the block.
    let nblocks = graph.blocks.len();
    let mut processed = vec![false; nblocks];
    let mut out_states: Vec<HashMap<ValId, ObjState>> = vec![HashMap::new(); nblocks];
    let mut planned_phis: Vec<PlannedPhi> = Vec::new();
    let mut load_replacements: Vec<(usize, usize, ValId, SlotVal)> = Vec::new();
    let mut bad_loads: HashSet<ValId> = HashSet::new();

    if !obj_def_block.is_empty() {
        for &bb in &dom.rpo {
            let bi = bb.idx();
            let b = &graph.blocks[bi];
            let mut cur_states: HashMap<ValId, ObjState> = HashMap::new();

            for &(obj, def_bi) in &obj_cands {
                if bad_loads.contains(&obj) {
                    continue;
                }
                let def_bb = BlockId(def_bi as u32);
                if !dom.dominates(def_bb, bb) {
                    continue;
                }
                if bi == def_bi {
                    let mut st = ObjState::default();
                    if let Some(fields) = preinit_slots.get(&obj) {
                        for &(slot, val) in fields {
                            st.slots.insert(slot, SlotVal::Val(val));
                        }
                    }
                    cur_states.insert(obj, st);
                    continue;
                }
                let preds = &b.preds;
                if preds.is_empty() {
                    continue;
                }
                let all_preds_ready = preds
                    .iter()
                    .all(|&p| processed[p.idx()] && dom.dominates(def_bb, p));
                if all_preds_ready {
                    let state = if preds.len() == 1 {
                        out_states[preds[0].idx()]
                            .get(&obj)
                            .cloned()
                            .unwrap_or_default()
                    } else {
                        merge_obj_states(bi, obj, preds, &out_states, &mut planned_phis)
                    };
                    cur_states.insert(obj, state);
                } else {
                    // Loop header or backedge: inherit only slots/names whose stores
                    // all strictly dominate `bb` (so no backedge can mutate them).
                    let mut state = ObjState::default();
                    if let Some(idom) = dom.idom[bi]
                        && processed[idom.idx()]
                        && let Some(dom_state) = out_states[idom.idx()].get(&obj)
                    {
                        let all_sf_strict = any_store_field_blocks.get(&obj).is_none_or(|blocks| {
                            blocks
                                .iter()
                                .all(|&sb| sb != bi && dom.dominates(BlockId(sb as u32), bb))
                        });
                        for (&slot, &sv) in &dom_state.slots {
                            let ok = slot_store_blocks.get(&(obj, slot)).is_none_or(|blocks| {
                                blocks
                                    .iter()
                                    .all(|&sb| sb != bi && dom.dominates(BlockId(sb as u32), bb))
                            });
                            if ok {
                                state.slots.insert(slot, sv);
                            }
                        }
                        if all_sf_strict {
                            for (&name_idx, &sv) in &dom_state.names {
                                let ok =
                                    name_store_blocks
                                        .get(&(obj, name_idx))
                                        .is_none_or(|blocks| {
                                            blocks.iter().all(|&sb| {
                                                sb != bi && dom.dominates(BlockId(sb as u32), bb)
                                            })
                                        });
                                if ok {
                                    state.names.insert(name_idx, sv);
                                }
                            }
                        }
                        for (&slot, &name_idx) in &dom_state.slot_names {
                            if state.slots.contains_key(&slot)
                                && state.names.contains_key(&name_idx)
                            {
                                state.slot_names.insert(slot, name_idx);
                            }
                        }
                    }
                    cur_states.insert(obj, state);
                }
            }

            for (ii, inst) in b.insts.iter().enumerate() {
                match inst.op {
                    Op::StoreField { obj, slot, val } => {
                        if let Some(st) = cur_states.get_mut(&obj) {
                            st.slots.insert(slot, SlotVal::Val(val));
                            st.names.clear();
                            st.slot_names.clear();
                        }
                    }
                    Op::SetPropTransition {
                        obj,
                        name_idx,
                        slot,
                        val,
                        define_own: true,
                        ..
                    } => {
                        if let Some(st) = cur_states.get_mut(&obj) {
                            if let Some(old_name) = st.slot_names.insert(slot, name_idx)
                                && old_name != name_idx
                            {
                                st.names.remove(&old_name);
                            }
                            st.names.insert(name_idx, SlotVal::Val(val));
                            st.slots.insert(slot, SlotVal::Val(val));
                        }
                    }
                    Op::LoadField { obj, slot } if obj_def_block.contains_key(&obj) => {
                        if let Some(&sv) = cur_states.get(&obj).and_then(|st| st.slots.get(&slot)) {
                            load_replacements.push((bi, ii, obj, sv));
                        } else {
                            bad_loads.insert(obj);
                        }
                    }
                    Op::GetProp { obj, name_idx, .. } | Op::GetPropPoly { obj, name_idx, .. }
                        if obj_def_block.contains_key(&obj) =>
                    {
                        if let Some(&sv) =
                            cur_states.get(&obj).and_then(|st| st.names.get(&name_idx))
                        {
                            load_replacements.push((bi, ii, obj, sv));
                        } else {
                            bad_loads.insert(obj);
                        }
                    }
                    _ => {}
                }
            }

            out_states[bi] = cur_states;
            processed[bi] = true;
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
        let mut frame_escaped_objs: Vec<(ValId, usize)> = Vec::new();
        loop {
            let mut surviving_frames: HashSet<u32> = HashSet::new();
            for (bi, b) in graph.blocks.iter().enumerate() {
                if let Terminator::Deopt { frame } = b.term {
                    surviving_frames.insert(frame);
                }
                for inst in &b.insts {
                    if is_eliminated_for_candidate(inst, bi, &candidates, &dom) {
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
                        if let Some(&(def_bi, kind)) = candidates.get(&c) {
                            if kind == AllocKind::Object {
                                frame_escaped_objs.push((c, def_bi));
                            }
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
                break;
            }
        }
        if !frame_escaped_objs.is_empty() {
            let loop_info = super::LoopInfo::find_loops(graph, &dom);
            if frame_escaped_objs.iter().any(|&(_, def_bi)| {
                let def_bb = BlockId(def_bi as u32);
                loop_info
                    .loops
                    .iter()
                    .any(|lp| lp.body_set.contains(&def_bb))
            }) {
                graph.needs_virtual_deopt_materialization = true;
            }
        }
        if candidates.is_empty() {
            return false;
        }
    }

    // Materialize only the PlannedPhis actually referenced by surviving loads.
    let mut needed_phis = vec![false; planned_phis.len()];
    for &(_, _, obj, sv) in &load_replacements {
        if candidates.contains_key(&obj)
            && let SlotVal::Phi(pi) = sv
        {
            needed_phis[pi] = true;
        }
    }
    for pi in (0..planned_phis.len()).rev() {
        if !needed_phis[pi] {
            continue;
        }
        for &(_, arg_sv) in &planned_phis[pi].args {
            if let SlotVal::Phi(dep) = arg_sv {
                needed_phis[dep] = true;
            }
        }
    }

    let mut phi_ids: Vec<Option<ValId>> = vec![None; planned_phis.len()];
    let mut val_info: HashMap<ValId, (Repr, Facts)> = HashMap::new();
    if needed_phis.iter().any(|&n| n) {
        for b in &graph.blocks {
            for phi in &b.phis {
                val_info.insert(phi.id, (phi.repr, phi.facts));
            }
            for inst in &b.insts {
                val_info.insert(inst.id, (inst.repr, inst.facts));
            }
        }
        for (pi, pp) in planned_phis.iter().enumerate() {
            if !needed_phis[pi] || !candidates.contains_key(&pp.obj) {
                continue;
            }
            let phi_id = graph.fresh_val();
            phi_ids[pi] = Some(phi_id);
            let mut args: Vec<(BlockId, ValId)> = Vec::with_capacity(pp.args.len());
            let mut repr: Option<Repr> = None;
            let mut facts: Option<Facts> = None;
            for &(pred, arg_sv) in &pp.args {
                let arg_val = match arg_sv {
                    SlotVal::Val(v) => v,
                    SlotVal::Phi(dep) => match phi_ids[dep] {
                        Some(id) => id,
                        None => continue,
                    },
                };
                let (ar, af) = val_info
                    .get(&arg_val)
                    .copied()
                    .unwrap_or((Repr::Boxed, Facts::unknown()));
                repr = Some(match repr {
                    Some(r) => r.join(ar),
                    None => ar,
                });
                facts = Some(match facts {
                    Some(f) => f.join(&af),
                    None => af,
                });
                args.push((pred, arg_val));
            }
            let final_repr = repr.unwrap_or(Repr::Boxed);
            let final_facts = facts.unwrap_or_else(Facts::unknown);
            val_info.insert(phi_id, (final_repr, final_facts));
            graph.blocks[pp.bi].phis.push(Phi {
                id: phi_id,
                reg: u16::MAX,
                repr: final_repr,
                facts: final_facts,
                args,
            });
        }
    }

    let mut replacements: HashMap<ValId, ValId> = HashMap::new();
    let mut eliminated_any = false;

    for &(bi, ii, obj, sv) in &load_replacements {
        if !candidates.contains_key(&obj) {
            continue;
        }
        let target = match sv {
            SlotVal::Val(v) => v,
            SlotVal::Phi(pi) => match phi_ids[pi] {
                Some(id) => id,
                None => continue,
            },
        };
        let inst = &mut graph.blocks[bi].insts[ii];
        replacements.insert(inst.id, target);
        inst.op = Op::Nop;
    }

    for (bi, b) in graph.blocks.iter_mut().enumerate() {
        let bi_id = BlockId(bi as u32);
        for inst in &mut b.insts {
            if candidates.contains_key(&inst.id) {
                inst.op = Op::Nop;
                eliminated_any = true;
                continue;
            }
            match inst.op {
                Op::CheckShape { obj, .. } | Op::CheckShapeWritable { obj, .. } if matches!(candidates.get(&obj), Some(&(def_bi, AllocKind::Object)) if dom.dominates(BlockId(def_bi as u32), bi_id)) =>
                {
                    inst.op = Op::Nop;
                }
                Op::StoreField { obj, val, .. }
                    if val != obj
                        && matches!(candidates.get(&obj), Some(&(def_bi, AllocKind::Object)) if dom.dominates(BlockId(def_bi as u32), bi_id)) =>
                {
                    inst.op = Op::Nop;
                }
                Op::SetPropTransition {
                    obj,
                    val,
                    define_own: true,
                    ..
                } if val != obj
                    && matches!(candidates.get(&obj), Some(&(def_bi, AllocKind::Object)) if dom.dominates(BlockId(def_bi as u32), bi_id)) =>
                {
                    inst.op = Op::Nop;
                }
                Op::CheckSeq { obj, .. } | Op::CheckDenseVecArray { obj, .. } if matches!(candidates.get(&obj), Some(&(def_bi, AllocKind::Array(_))) if def_bi == bi) =>
                {
                    inst.op = Op::Nop;
                }
                Op::LoadSeqLen { obj, .. } | Op::LoadDenseVecLen { obj, .. } => {
                    if let Some(&(def_bi, AllocKind::Array(len))) = candidates.get(&obj)
                        && def_bi == bi
                    {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SlotVal {
    Val(ValId),
    Phi(usize),
}

#[derive(Clone, Default)]
struct ObjState {
    slots: HashMap<u32, SlotVal>,
    names: HashMap<u16, SlotVal>,
    slot_names: HashMap<u32, u16>,
}

struct PlannedPhi {
    bi: usize,
    obj: ValId,
    args: Vec<(BlockId, SlotVal)>,
}

fn merge_obj_states(
    bi: usize,
    obj: ValId,
    preds: &[BlockId],
    out_states: &[HashMap<ValId, ObjState>],
    planned_phis: &mut Vec<PlannedPhi>,
) -> ObjState {
    let mut merged = ObjState::default();
    let Some(first) = out_states[preds[0].idx()].get(&obj) else {
        return merged;
    };

    // Merge slots.
    for (&slot, &first_sv) in &first.slots {
        let mut args = Vec::with_capacity(preds.len());
        let mut all_present = true;
        let mut all_same = true;
        for &p in preds {
            let Some(&sv) = out_states[p.idx()]
                .get(&obj)
                .and_then(|s| s.slots.get(&slot))
            else {
                all_present = false;
                break;
            };
            if sv != first_sv {
                all_same = false;
            }
            args.push((p, sv));
        }
        if !all_present {
            continue;
        }
        if all_same {
            merged.slots.insert(slot, first_sv);
        } else {
            let pi = planned_phis.len();
            planned_phis.push(PlannedPhi { bi, obj, args });
            merged.slots.insert(slot, SlotVal::Phi(pi));
        }
    }

    // Track conflicting slot->name mappings across predecessors so invalidated
    // names are never exposed after the merge.
    let mut conflicting_names: HashSet<u16> = HashSet::new();
    for (&slot, &first_name) in &first.slot_names {
        let mut same_name = true;
        for &p in &preds[1..] {
            match out_states[p.idx()]
                .get(&obj)
                .and_then(|s| s.slot_names.get(&slot))
            {
                Some(&n) if n == first_name => {}
                Some(&n) => {
                    conflicting_names.insert(first_name);
                    conflicting_names.insert(n);
                    same_name = false;
                }
                None => {
                    same_name = false;
                }
            }
        }
        if same_name {
            merged.slot_names.insert(slot, first_name);
        }
    }

    // Merge names.
    for (&name_idx, &first_sv) in &first.names {
        if conflicting_names.contains(&name_idx) {
            continue;
        }
        let mut args = Vec::with_capacity(preds.len());
        let mut all_present = true;
        let mut all_same = true;
        for &p in preds {
            let Some(&sv) = out_states[p.idx()]
                .get(&obj)
                .and_then(|s| s.names.get(&name_idx))
            else {
                all_present = false;
                break;
            };
            if sv != first_sv {
                all_same = false;
            }
            args.push((p, sv));
        }
        if !all_present {
            continue;
        }
        if all_same {
            merged.names.insert(name_idx, first_sv);
        } else {
            let pi = planned_phis.len();
            planned_phis.push(PlannedPhi { bi, obj, args });
            merged.names.insert(name_idx, SlotVal::Phi(pi));
        }
    }

    merged
}

#[inline]
fn is_eliminated_for_candidate(
    inst: &Inst,
    bi: usize,
    candidates: &HashMap<ValId, (usize, AllocKind)>,
    dom: &DomTree,
) -> bool {
    if candidates.contains_key(&inst.id) {
        return true;
    }
    let bi_id = BlockId(bi as u32);
    match &inst.op {
        Op::CheckShape { obj, .. }
        | Op::CheckShapeWritable { obj, .. }
        | Op::LoadField { obj, .. }
        | Op::GetProp { obj, .. }
        | Op::GetPropPoly { obj, .. } => {
            matches!(candidates.get(obj), Some(&(def_bi, AllocKind::Object)) if dom.dominates(BlockId(def_bi as u32), bi_id))
        }
        Op::StoreField { obj, val, .. }
        | Op::SetPropTransition {
            obj,
            val,
            define_own: true,
            ..
        } => {
            val != obj
                && matches!(candidates.get(obj), Some(&(def_bi, AllocKind::Object)) if dom.dominates(BlockId(def_bi as u32), bi_id))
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
        | Op::ColdThrow { frame, .. }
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
        | Op::CheckFnApplyIntact { frame, .. }
        | Op::CheckArrayMethod { frame, .. }
        | Op::CheckArrayProtoMethod { frame, .. }
        | Op::CheckCollectionProtoMethod { frame, .. }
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
        | Op::GetGlobalDirect { frame, .. }
        | Op::SetGlobal { frame, .. }
        | Op::LoadCtx { frame, .. }
        | Op::LoadCtxFrom { frame, .. }
        | Op::GetProp { frame, .. }
        | Op::GetPropPoly { frame, .. }
        | Op::GetSuperProp { frame, .. }
        | Op::GetPropMega { frame, .. }
        | Op::GetArrayProtoProp { frame, .. }
        | Op::GetPropProxy { frame, .. }
        | Op::ConcatN { frame, .. }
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
        | Op::NewObjectWithShape { frame, .. }
        | Op::NewArray { frame, .. }
        | Op::ArrayNewDense { frame, .. }
        | Op::ArrayPushOne { frame, .. }
        | Op::CollectionCall { frame, .. }
        | Op::StoreCtx { frame, .. }
        | Op::StoreCtxChecked { frame, .. }
        | Op::StoreCtxFrom { frame, .. }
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
        | Op::LoadFnCtx { .. }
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

fn frame_references_val(frame: &FrameState, target: ValId) -> bool {
    let mut cur = Some(frame);
    while let Some(f) = cur {
        if f.live_regs.iter().any(|&(_, v)| v == target) {
            return true;
        }
        cur = f.caller.as_deref();
    }
    false
}

/// Fuses `obj = NewObject` followed within the same basic block by 1..=`INLINE_PROP_SLOTS`
/// contiguous `SetPropTransition { obj, define_own: true, slot: 0.. }` ops whose shapes chain
/// cleanly from `ShapeId::ROOT` into a single `Op::NewObjectWithShape` placed at the last fused
/// `SetPropTransition` (preserving `obj`'s original `ValId` so all field values dominate it).
fn fuse_new_object_with_shape(graph: &mut OptGraph) {
    let root_shape = crate::shape::ShapeId::ROOT.0;
    let frames = &graph.frames;

    for b in &mut graph.blocks {
        let len = b.insts.len();
        let mut i = 0;
        while i < len {
            let (obj_id, obj_pc, obj_repr, obj_facts) = match b.insts[i].op {
                Op::NewObject { .. } => (
                    b.insts[i].id,
                    b.insts[i].pc,
                    b.insts[i].repr,
                    b.insts[i].facts,
                ),
                _ => {
                    i += 1;
                    continue;
                }
            };

            let mut cur_shape = root_shape;
            let mut expected_slot = 0u32;
            let mut last_frame = 0u32;
            let mut fields: Vec<(u32, ValId)> = Vec::new();
            let mut fused_indices: Vec<usize> = Vec::new();

            for (j, inst) in b.insts.iter().enumerate().take(len).skip(i + 1) {
                if matches!(inst.op, Op::Nop) {
                    continue;
                }
                if let Op::SetPropTransition {
                    obj: t_obj,
                    val: t_val,
                    old_shape,
                    new_shape,
                    slot,
                    define_own: true,
                    frame: t_frame,
                    ..
                } = inst.op
                    && t_obj == obj_id
                    && t_val != obj_id
                    && old_shape == cur_shape
                    && slot == expected_slot
                    && (slot as usize) < crate::heap::INLINE_PROP_SLOTS
                    && crate::shape::ShapeId(new_shape).is_plain()
                {
                    fields.push((slot, t_val));
                    fused_indices.push(j);
                    cur_shape = new_shape;
                    expected_slot += 1;
                    last_frame = t_frame;
                    if fields.len() == crate::heap::INLINE_PROP_SLOTS {
                        break;
                    }
                    continue;
                }

                let mut uses_obj = false;
                visit_op_operands(&inst.op, |v| {
                    if v == obj_id {
                        uses_obj = true;
                    }
                });
                if uses_obj || !super::op_effects(&inst.op).is_empty() {
                    break;
                }
                if let Some(f) = op_frame(&inst.op)
                    && let Some(fs) = frames.get(f as usize)
                    && frame_references_val(fs, obj_id)
                {
                    break;
                }
            }

            if !fields.is_empty() {
                let last_idx = fused_indices[fused_indices.len() - 1];
                b.insts[i].op = Op::Nop;
                for &idx in &fused_indices[..fused_indices.len() - 1] {
                    b.insts[idx].op = Op::Nop;
                }
                b.insts[last_idx] = Inst {
                    id: obj_id,
                    pc: obj_pc,
                    op: Op::NewObjectWithShape {
                        final_shape: cur_shape,
                        fields: fields.into_boxed_slice(),
                        frame: last_frame,
                    },
                    repr: obj_repr,
                    facts: obj_facts,
                };
                i = last_idx + 1;
            } else {
                i += 1;
            }
        }
    }
}

const MIN_CONCAT_N_PARTS: usize = 3;
const MAX_CONCAT_N_PARTS: usize = 8;

/// Collapses left-associated chains of 3..=8 string `Op::GenericArith { op: ArithOp::Add }`
/// instructions in the same basic block into a single `Op::ConcatN`.
fn fuse_concat_n(graph: &mut OptGraph) {
    // Count data-flow (non-frame) uses for every ValId across the whole graph.
    let mut use_count: HashMap<ValId, usize> = HashMap::new();
    let mut facts_map: HashMap<ValId, Facts> = HashMap::new();
    for b in &graph.blocks {
        for inst in &b.insts {
            facts_map.insert(inst.id, inst.facts);
            visit_op_operands(&inst.op, |v| {
                *use_count.entry(v).or_insert(0) += 1;
            });
        }
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                *use_count.entry(v).or_insert(0) += 1;
            }
        }
        match &b.term {
            Terminator::Branch { cond, .. } => {
                *use_count.entry(*cond).or_insert(0) += 1;
            }
            Terminator::Return(v) => {
                *use_count.entry(*v).or_insert(0) += 1;
            }
            Terminator::Deopt { frame } => {
                if let Some(fs) = graph.frames.get(*frame as usize) {
                    mark_frame_uses(fs, &mut use_count);
                }
            }
            _ => {}
        }
    }

    // Track which ValIds appear in any FrameState across the graph (outside a chain).
    let mut frame_refs: HashMap<ValId, Vec<ValId>> = HashMap::new();
    for b in &graph.blocks {
        for inst in &b.insts {
            if let Some(f) = op_frame(&inst.op)
                && let Some(fs) = graph.frames.get(f as usize)
            {
                record_frame_vals(fs, inst.id, &mut frame_refs);
            }
        }
    }

    let frames = &graph.frames;
    for b in &mut graph.blocks {
        let len = b.insts.len();
        let mut i = 0;
        while i < len {
            let Inst {
                id: first_id,
                pc: first_pc,
                op:
                    Op::GenericArith {
                        op: super::ArithOp::Add,
                        lhs,
                        rhs: Some(rhs),
                        frame: first_frame,
                    },
                ..
            } = b.insts[i]
            else {
                i += 1;
                continue;
            };

            let lhs_is_str = facts_map
                .get(&lhs)
                .is_some_and(|f| f.ty == super::ValueType::String);
            let rhs_is_str = facts_map
                .get(&rhs)
                .is_some_and(|f| f.ty == super::ValueType::String);
            if !lhs_is_str && !rhs_is_str {
                i += 1;
                continue;
            }

            let mut parts: Vec<ValId> = vec![lhs, rhs];
            let mut chain_indices: Vec<usize> = vec![i];
            let mut chain_ids: Vec<ValId> = vec![first_id];
            let mut cur_id = first_id;
            let mut j = i + 1;

            while j < len && parts.len() < MAX_CONCAT_N_PARTS {
                if use_count.get(&cur_id).copied().unwrap_or(0) != 1 {
                    break;
                }
                let inst = &b.insts[j];
                if let Op::GenericArith {
                    op: super::ArithOp::Add,
                    lhs: next_lhs,
                    rhs: Some(next_rhs),
                    ..
                } = inst.op
                    && next_lhs == cur_id
                    && next_rhs != cur_id
                {
                    parts.push(next_rhs);
                    chain_indices.push(j);
                    cur_id = inst.id;
                    chain_ids.push(cur_id);
                    j += 1;
                    continue;
                }
                if !super::op_effects(&inst.op).is_empty() {
                    break;
                }
                if let Some(f) = op_frame(&inst.op)
                    && let Some(fs) = frames.get(f as usize)
                    && chain_ids.iter().any(|&cid| frame_references_val(fs, cid))
                {
                    break;
                }
                j += 1;
            }

            if parts.len() < MIN_CONCAT_N_PARTS {
                i += 1;
                continue;
            }

            // Ensure no intermediate ValId is referenced by any frame outside the collapsed chain.
            let intermediates = &chain_ids[..chain_ids.len() - 1];
            let last_idx = chain_indices[chain_indices.len() - 1];
            let last_id = chain_ids[chain_ids.len() - 1];
            let chain_set: HashSet<ValId> = chain_ids.iter().copied().collect();
            let escaped_to_frame = intermediates.iter().any(|mid| {
                frame_refs
                    .get(mid)
                    .is_some_and(|owners| owners.iter().any(|owner| !chain_set.contains(owner)))
            });
            if escaped_to_frame {
                i += 1;
                continue;
            }

            for &idx in &chain_indices[..chain_indices.len() - 1] {
                b.insts[idx].op = Op::Nop;
            }
            b.insts[last_idx] = Inst {
                id: last_id,
                pc: first_pc,
                op: Op::ConcatN {
                    parts: parts.into_boxed_slice(),
                    frame: first_frame,
                },
                repr: Repr::Boxed,
                facts: Facts::string(),
            };
            i = last_idx + 1;
        }
    }
}

fn mark_frame_uses(fs: &FrameState, out: &mut HashMap<ValId, usize>) {
    for &(_, v) in &fs.live_regs {
        *out.entry(v).or_insert(0) += 1;
    }
    if let Some(caller) = fs.caller.as_deref() {
        mark_frame_uses(caller, out);
    }
}

fn record_frame_vals(fs: &FrameState, owner: ValId, out: &mut HashMap<ValId, Vec<ValId>>) {
    for &(_, v) in &fs.live_regs {
        out.entry(v).or_default().push(owner);
    }
    if let Some(caller) = fs.caller.as_deref() {
        record_frame_vals(caller, owner, out);
    }
}
