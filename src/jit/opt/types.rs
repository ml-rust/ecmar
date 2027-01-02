//! Pass 2: Forward fixed-point type/representation inference and boundary insertion.
//!
//! Selects unboxed representations (`I32`, `F64`, `Bool`) for arithmetic, bitwise ops,
//! comparisons, and phis, then inserts `CheckInt`/`CheckNumber`/`Unbox*`/`Box*` ops at
//! representation boundaries. Sites listed in [`OptGraph::deopted_pcs`] keep their
//! boxed/joining path so functions never enter a compile–deopt loop.

use std::collections::HashMap;

use super::{
    ArithOp, BitOp, BlockId, DomTree, Facts, FrameState, Inst, Op, OptGraph, Repr, ValId, ValueType,
};

/// Maximum fixed-point iterations before stopping.
const MAX_FIXPOINT_ITERS: usize = 8;

/// Runs type/representation inference and boundary insertion on `graph`.
pub fn run_types(graph: &mut OptGraph) {
    let dom = DomTree::compute(graph);
    let rpo = dom.rpo.clone();

    // 1. Forward fixed-point inference of `repr` and `facts`, including phis.
    // Record original deopt FrameStates before ops are specialized (e.g. GenericArith -> ArithF64)
    // so inserted CheckNumber/CheckInt guards preserve multi-frame inlined deopt stacks.
    let mut orig_frames: HashMap<ValId, u32> = HashMap::new();
    for bb in &graph.blocks {
        for inst in &bb.insts {
            match inst.op {
                Op::GenericArith { frame, .. }
                | Op::GenericBit { frame, .. }
                | Op::GenericToNumeric { frame, .. }
                | Op::CmpBoxed { frame, .. }
                | Op::ArithI32 { frame, .. } => {
                    orig_frames.insert(inst.id, frame);
                }
                _ => {}
            }
        }
    }
    let phi_args_map: HashMap<ValId, Vec<ValId>> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.phis)
        .map(|phi| (phi.id, phi.args.iter().map(|&(_, arg)| arg).collect()))
        .collect();
    let mut reprs: HashMap<ValId, Repr> = graph.repr_map();
    let mut facts: HashMap<ValId, Facts> = graph.facts_map();

    for _ in 0..MAX_FIXPOINT_ITERS {
        let mut changed = false;

        for &bb in &rpo {
            let bi = bb.idx();

            // Infer phi repr & facts while ignoring self-edges.
            let phi_updates: Vec<(usize, Repr, Facts)> = graph.blocks[bi]
                .phis
                .iter()
                .enumerate()
                .filter_map(|(pi, phi)| {
                    let mut joined_repr: Option<Repr> = None;
                    let mut joined_facts: Option<Facts> = None;
                    for &(_, arg) in &phi.args {
                        if arg == phi.id {
                            continue;
                        }
                        let r = reprs.get(&arg).copied().unwrap_or(Repr::Boxed);
                        let f = facts.get(&arg).copied().unwrap_or_else(Facts::unknown);
                        joined_repr = Some(match joined_repr {
                            None => r,
                            Some(cur) => cur.join(r),
                        });
                        joined_facts = Some(match joined_facts {
                            None => f,
                            Some(cur) => cur.join(&f),
                        });
                    }
                    let new_r = joined_repr.unwrap_or(Repr::Boxed);
                    let new_f = joined_facts.unwrap_or_else(Facts::unknown);
                    if new_r != phi.repr || new_f != phi.facts {
                        Some((pi, new_r, new_f))
                    } else {
                        None
                    }
                })
                .collect();

            for (pi, new_r, new_f) in phi_updates {
                let phi = &mut graph.blocks[bi].phis[pi];
                phi.repr = new_r;
                phi.facts = new_f;
                reprs.insert(phi.id, new_r);
                facts.insert(phi.id, new_f);
                changed = true;
            }

            // Infer instruction repr & facts and specialize generic numeric ops when safe.
            let no_deopt = graph.blocks[bi].no_deopt_speculation;
            for inst in &mut graph.blocks[bi].insts {
                let can_speculate = !no_deopt && !graph.deopted_pcs.contains(&inst.pc);
                let (new_op, new_r, new_f) = infer_inst(
                    inst.id,
                    &inst.op,
                    inst.repr,
                    inst.facts,
                    can_speculate,
                    &reprs,
                    &facts,
                    &phi_args_map,
                );
                if let Some(op) = new_op {
                    inst.op = op;
                    changed = true;
                }
                if new_r != inst.repr || new_f != inst.facts {
                    inst.repr = new_r;
                    inst.facts = new_f;
                    reprs.insert(inst.id, new_r);
                    facts.insert(inst.id, new_f);
                    changed = true;
                }
            }
        }

        if !changed {
            break;
        }
    }

    // 2. Insert check/unbox/box conversions at representation boundaries.
    insert_boundary_conversions(graph, &dom, &rpo, &mut reprs, &orig_frames);
}

#[allow(clippy::too_many_arguments)]
fn infer_inst(
    inst_id: ValId,
    op: &Op,
    cur_repr: Repr,
    cur_facts: Facts,
    can_speculate: bool,
    reprs: &HashMap<ValId, Repr>,
    facts: &HashMap<ValId, Facts>,
    phi_args_map: &HashMap<ValId, Vec<ValId>>,
) -> (Option<Op>, Repr, Facts) {
    let r_of = |v: ValId| reprs.get(&v).copied().unwrap_or(Repr::Boxed);
    let f_of = |v: ValId| facts.get(&v).copied().unwrap_or_else(Facts::unknown);
    // Returns true when `v` is a phi whose incoming edges (excluding self and `inst_id`)
    // are all known to be `Repr::I32`, allowing `s += i32` loops to stay in GPRs instead
    // of prematurely widening to `ArithF64` on the first fixpoint iteration.
    let phi_entry_is_i32 = |v: ValId| -> bool {
        let Some(args) = phi_args_map.get(&v) else {
            return false;
        };
        let mut saw_any = false;
        for &arg in args {
            if arg == v || arg == inst_id {
                continue;
            }
            if r_of(arg) != Repr::I32 {
                return false;
            }
            saw_any = true;
        }
        saw_any
    };

    match *op {
        Op::ConstI32(v) => (None, Repr::I32, Facts::int32(Some((v as i64, v as i64)))),
        Op::ConstF64(_) => (None, Repr::F64, Facts::number()),
        Op::ConstBool(_) => (None, Repr::Bool, Facts::boolean()),
        Op::ConstUndef => (None, Repr::Boxed, Facts::undef()),
        Op::ConstNull => (None, Repr::Boxed, Facts::null()),
        Op::LoadConstStr { .. } => (None, Repr::Boxed, Facts::string()),
        Op::BytecodeOp { .. }
        | Op::ColdThrow { .. }
        | Op::GetSuperProp { .. }
        | Op::Call { .. }
        | Op::LoadReg { .. } => (None, Repr::Boxed, Facts::unknown()),
        Op::ArithI32Wrap { .. } => (None, Repr::I32, Facts::int32(None)),
        Op::BitI32 { op: bit_op, .. } => {
            if bit_op == BitOp::UShr {
                (None, Repr::U32, Facts::number())
            } else {
                (None, Repr::I32, Facts::int32(None))
            }
        }
        Op::ArithI32 { .. } => (None, Repr::I32, Facts::int32(None)),
        Op::ArithF64 { .. } => (None, Repr::F64, Facts::number()),
        Op::CmpI32 { .. } | Op::CmpF64 { .. } | Op::Truthy(_) | Op::NotBool(_) => {
            (None, Repr::Bool, Facts::boolean())
        }
        Op::UnboxI32(_) => (None, Repr::I32, Facts::int32(None)),
        Op::UnboxF64(_) => (None, Repr::F64, Facts::number()),
        Op::UnboxBool(_) => (None, Repr::Bool, Facts::boolean()),
        Op::BoxI32(_) => (None, Repr::Boxed, Facts::int32(None)),
        Op::BoxF64(_) => (None, Repr::Boxed, Facts::number()),
        Op::BoxBool(_) => (None, Repr::Boxed, Facts::boolean()),
        Op::I32ToF64(_) => (None, Repr::F64, Facts::number()),
        Op::F64ToI32(_) | Op::TruncF64ToI32 { .. } => (None, Repr::I32, Facts::int32(None)),
        Op::LoadSeqLen { .. }
        | Op::LoadDenseVecLen { .. }
        | Op::ArrayLen { .. }
        | Op::TypedArrayLen { .. } => (None, Repr::I32, Facts::int32(Some((0, i32::MAX as i64)))),
        Op::LoadDenseVecElem { .. } | Op::LoadFnCtx { .. } => (None, Repr::I32, Facts::int32(None)),
        Op::Copy(v) => (None, r_of(v), f_of(v)),
        Op::GenericArith {
            op: arith_op,
            lhs,
            rhs,
            frame,
        } => {
            if !can_speculate {
                return (None, Repr::Boxed, Facts::unknown());
            }
            let lr = r_of(lhs);
            let rr = rhs.map(r_of);
            let both_i32 = lr == Repr::I32 && matches!(rr, None | Some(Repr::I32));
            let both_num = matches!(lr, Repr::I32 | Repr::U32 | Repr::F64)
                && matches!(rr, None | Some(Repr::I32 | Repr::U32 | Repr::F64));
            let one_num_one_boxed = (matches!(lr, Repr::I32 | Repr::U32 | Repr::F64)
                && matches!(rr, Some(Repr::Boxed)))
                || (lr == Repr::Boxed && matches!(rr, Some(Repr::I32 | Repr::U32 | Repr::F64)));
            let opt_phi_i32 = matches!(arith_op, ArithOp::Add | ArithOp::Sub | ArithOp::Mul)
                && ((lr == Repr::Boxed && rr == Some(Repr::I32) && phi_entry_is_i32(lhs))
                    || (lr == Repr::I32
                        && rr == Some(Repr::Boxed)
                        && rhs.is_some_and(phi_entry_is_i32)));
            if (both_i32 || opt_phi_i32)
                && matches!(
                    arith_op,
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Mod | ArithOp::Neg
                )
            {
                (
                    Some(Op::ArithI32 {
                        op: arith_op,
                        lhs,
                        rhs,
                        no_overflow: false,
                        frame,
                    }),
                    Repr::I32,
                    Facts::int32(None),
                )
            } else if both_num || one_num_one_boxed {
                (
                    Some(Op::ArithF64 {
                        op: arith_op,
                        lhs,
                        rhs,
                    }),
                    Repr::F64,
                    Facts::number(),
                )
            } else {
                (None, Repr::Boxed, cur_facts)
            }
        }
        Op::GenericBit {
            op: bit_op,
            lhs,
            rhs,
            ..
        } => {
            let (out_repr, out_facts) = if bit_op == BitOp::UShr {
                (Repr::U32, Facts::number())
            } else {
                (Repr::I32, Facts::int32(None))
            };
            if !can_speculate {
                return (None, out_repr, out_facts);
            }
            let lr = r_of(lhs);
            let rr = rhs.map(r_of);
            let can_specialize = matches!(lr, Repr::I32 | Repr::U32 | Repr::F64 | Repr::Boxed)
                && matches!(
                    rr,
                    None | Some(Repr::I32 | Repr::U32 | Repr::F64 | Repr::Boxed)
                );
            if can_specialize {
                (
                    Some(Op::BitI32 {
                        op: bit_op,
                        lhs,
                        rhs,
                    }),
                    out_repr,
                    out_facts,
                )
            } else {
                (None, out_repr, out_facts)
            }
        }
        Op::CmpBoxed { kind, lhs, rhs, .. } => {
            if !can_speculate {
                return (None, Repr::Bool, Facts::boolean());
            }
            let lr = r_of(lhs);
            let rr = r_of(rhs);
            let is_rel = matches!(
                kind,
                super::CmpKind::Lt | super::CmpKind::Le | super::CmpKind::Gt | super::CmpKind::Ge
            );
            let one_str = f_of(lhs).ty == ValueType::String || f_of(rhs).ty == ValueType::String;
            let one_num_one_boxed = !one_str
                && ((matches!(lr, Repr::I32 | Repr::U32 | Repr::F64) && rr == Repr::Boxed)
                    || (lr == Repr::Boxed && matches!(rr, Repr::I32 | Repr::U32 | Repr::F64)));
            if one_str {
                (None, Repr::Bool, Facts::boolean())
            } else if lr == Repr::I32 && rr == Repr::I32 {
                (
                    Some(Op::CmpI32 { kind, lhs, rhs }),
                    Repr::Bool,
                    Facts::boolean(),
                )
            } else if matches!(lr, Repr::I32 | Repr::U32 | Repr::F64)
                && matches!(rr, Repr::I32 | Repr::U32 | Repr::F64)
                || (one_num_one_boxed && is_rel)
                || (is_rel && lr == Repr::Boxed && rr == Repr::Boxed)
            {
                (
                    Some(Op::CmpF64 { kind, lhs, rhs }),
                    Repr::Bool,
                    Facts::boolean(),
                )
            } else {
                (None, Repr::Bool, Facts::boolean())
            }
        }
        Op::CheckInt { val, .. } => {
            let f = f_of(val);
            let nf = if f.ty == ValueType::Int32 {
                f
            } else {
                Facts::int32(None)
            };
            (None, cur_repr, nf)
        }
        Op::CheckNumber { .. } => (None, cur_repr, Facts::number()),
        Op::CheckBool { .. } => (None, cur_repr, Facts::boolean()),
        _ => (None, cur_repr, cur_facts),
    }
}

fn frame_dominates(
    frame: &FrameState,
    dom: &DomTree,
    def_pos: &HashMap<ValId, (BlockId, usize)>,
    use_bb: BlockId,
    use_pos: usize,
) -> bool {
    let mut cur = Some(frame);
    while let Some(f) = cur {
        for &(_, v) in &f.live_regs {
            let Some(&(def_bb, def_p)) = def_pos.get(&v) else {
                return false;
            };
            if !dom.dominates(def_bb, use_bb) {
                return false;
            }
            if def_bb == use_bb && def_p > use_pos {
                return false;
            }
        }
        cur = f.caller.as_deref();
    }
    true
}

fn resolve_fallback_frame(
    graph: &mut OptGraph,
    dom: &DomTree,
    def_pos: &HashMap<ValId, (BlockId, usize)>,
    use_bb: BlockId,
    use_pos: usize,
    pc: u32,
    frame_opt: Option<u32>,
) -> u32 {
    if let Some(f) = frame_opt {
        return f;
    }
    if let Some(idx) = graph.frames.iter().rposition(|f| {
        f.proto_id == graph.proto_id
            && f.pc == pc
            && !f.live_regs.is_empty()
            && frame_dominates(f, dom, def_pos, use_bb, use_pos)
    }) {
        return idx as u32;
    }
    graph.add_frame(FrameState {
        proto_id: graph.proto_id,
        pc,
        live_regs: Vec::new(),
        caller: None,
    })
}

fn insert_boundary_conversions(
    graph: &mut OptGraph,
    dom: &DomTree,
    rpo: &[BlockId],
    reprs: &mut HashMap<ValId, Repr>,
    orig_frames: &HashMap<ValId, u32>,
) {
    // Map original ValIds to (block, pos) with phi=0, inst[i]=1+i so fallback
    // FrameState lookups only reuse snapshots whose live_regs dominate the use.
    let mut def_pos: HashMap<ValId, (BlockId, usize)> = HashMap::new();
    for &bb in rpo {
        let block = &graph.blocks[bb.idx()];
        for phi in &block.phis {
            def_pos.insert(phi.id, (bb, 0));
        }
        for (idx, inst) in block.insts.iter().enumerate() {
            def_pos.insert(inst.id, (bb, 1 + idx));
        }
    }

    for &bb in rpo {
        let bi = bb.idx();
        let old_insts = std::mem::take(&mut graph.blocks[bi].insts);
        let mut new_insts: Vec<Inst> = Vec::with_capacity(old_insts.len());

        let no_deopt = graph.blocks[bi].no_deopt_speculation;
        for (orig_idx, mut inst) in old_insts.into_iter().enumerate() {
            let use_pos = 1 + orig_idx;
            let pc = inst.pc;
            let orig_frame = orig_frames.get(&inst.id).copied();
            let can_speculate = !no_deopt && !graph.deopted_pcs.contains(&pc);

            let coerce_for = |graph: &mut OptGraph,
                              out: &mut Vec<Inst>,
                              reprs: &mut HashMap<ValId, Repr>,
                              v: ValId,
                              want: Repr,
                              frame_opt: Option<u32>|
             -> ValId {
                let have = reprs.get(&v).copied().unwrap_or(Repr::Boxed);
                if have == want {
                    return v;
                }
                match (have, want) {
                    (Repr::I32, Repr::F64) | (Repr::U32, Repr::F64) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::I32ToF64(v),
                            repr: Repr::F64,
                            facts: Facts::number(),
                            pc,
                        });
                        reprs.insert(id, Repr::F64);
                        id
                    }
                    (Repr::U32, Repr::I32) | (Repr::I32, Repr::U32) => v,
                    (Repr::F64, Repr::I32) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::F64ToI32(v),
                            repr: Repr::I32,
                            facts: Facts::int32(None),
                            pc,
                        });
                        reprs.insert(id, Repr::I32);
                        id
                    }
                    (Repr::Boxed, Repr::I32) if can_speculate => {
                        let frame = resolve_fallback_frame(
                            graph, dom, &def_pos, bb, use_pos, pc, frame_opt,
                        );
                        let chk = graph.fresh_val();
                        out.push(Inst {
                            id: chk,
                            op: Op::CheckInt { val: v, frame },
                            repr: Repr::Boxed,
                            facts: Facts::int32(None),
                            pc,
                        });
                        let unb = graph.fresh_val();
                        out.push(Inst {
                            id: unb,
                            op: Op::UnboxI32(v),
                            repr: Repr::I32,
                            facts: Facts::int32(None),
                            pc,
                        });
                        reprs.insert(unb, Repr::I32);
                        unb
                    }
                    (Repr::Boxed, Repr::F64) if can_speculate => {
                        let frame = resolve_fallback_frame(
                            graph, dom, &def_pos, bb, use_pos, pc, frame_opt,
                        );
                        let chk = graph.fresh_val();
                        out.push(Inst {
                            id: chk,
                            op: Op::CheckNumber { val: v, frame },
                            repr: Repr::Boxed,
                            facts: Facts::number(),
                            pc,
                        });
                        let unb = graph.fresh_val();
                        out.push(Inst {
                            id: unb,
                            op: Op::UnboxF64(v),
                            repr: Repr::F64,
                            facts: Facts::number(),
                            pc,
                        });
                        reprs.insert(unb, Repr::F64);
                        unb
                    }
                    (Repr::Boxed, Repr::Bool) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::Truthy(v),
                            repr: Repr::Bool,
                            facts: Facts::boolean(),
                            pc,
                        });
                        reprs.insert(id, Repr::Bool);
                        id
                    }
                    (Repr::I32, Repr::Boxed) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::BoxI32(v),
                            repr: Repr::Boxed,
                            facts: Facts::int32(None),
                            pc,
                        });
                        reprs.insert(id, Repr::Boxed);
                        id
                    }
                    (Repr::F64, Repr::Boxed) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::BoxF64(v),
                            repr: Repr::Boxed,
                            facts: Facts::number(),
                            pc,
                        });
                        reprs.insert(id, Repr::Boxed);
                        id
                    }
                    (Repr::Bool, Repr::Boxed) => {
                        let id = graph.fresh_val();
                        out.push(Inst {
                            id,
                            op: Op::BoxBool(v),
                            repr: Repr::Boxed,
                            facts: Facts::boolean(),
                            pc,
                        });
                        reprs.insert(id, Repr::Boxed);
                        id
                    }
                    _ => v,
                }
            };

            match &mut inst.op {
                Op::ArithI32 {
                    lhs, rhs, frame, ..
                } => {
                    let f = Some(*frame);
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::I32, f);
                    if let Some(r) = rhs {
                        *r = coerce_for(graph, &mut new_insts, reprs, *r, Repr::I32, f);
                    }
                }
                Op::ArithI32Wrap { lhs, rhs, .. } => {
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::I32, orig_frame);
                    if let Some(r) = rhs {
                        *r = coerce_for(graph, &mut new_insts, reprs, *r, Repr::I32, orig_frame);
                    }
                }
                Op::BitI32 { lhs, rhs, .. } => {
                    let coerce_bit = |graph: &mut OptGraph,
                                      out: &mut Vec<Inst>,
                                      reprs: &mut HashMap<ValId, Repr>,
                                      v: ValId|
                     -> ValId {
                        match reprs.get(&v).copied().unwrap_or(Repr::Boxed) {
                            Repr::I32 | Repr::U32 => v,
                            Repr::F64 | Repr::Boxed => {
                                let frame = resolve_fallback_frame(
                                    graph, dom, &def_pos, bb, use_pos, pc, orig_frame,
                                );
                                let id = graph.fresh_val();
                                out.push(Inst {
                                    id,
                                    op: Op::TruncF64ToI32 { val: v, frame },
                                    repr: Repr::I32,
                                    facts: Facts::int32(None),
                                    pc,
                                });
                                reprs.insert(id, Repr::I32);
                                id
                            }
                            _ => coerce_for(graph, out, reprs, v, Repr::I32, orig_frame),
                        }
                    };
                    *lhs = coerce_bit(graph, &mut new_insts, reprs, *lhs);
                    if let Some(r) = rhs {
                        *r = coerce_bit(graph, &mut new_insts, reprs, *r);
                    }
                }
                Op::ArithF64 { lhs, rhs, .. } => {
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::F64, orig_frame);
                    if let Some(r) = rhs {
                        *r = coerce_for(graph, &mut new_insts, reprs, *r, Repr::F64, orig_frame);
                    }
                }
                Op::CmpI32 { lhs, rhs, .. } => {
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::I32, orig_frame);
                    *rhs = coerce_for(graph, &mut new_insts, reprs, *rhs, Repr::I32, orig_frame);
                }
                Op::CmpF64 { lhs, rhs, .. } => {
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::F64, orig_frame);
                    *rhs = coerce_for(graph, &mut new_insts, reprs, *rhs, Repr::F64, orig_frame);
                }
                Op::GenericArith {
                    lhs, rhs, frame, ..
                } => {
                    let f = Some(*frame);
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::Boxed, f);
                    if let Some(r) = rhs {
                        *r = coerce_for(graph, &mut new_insts, reprs, *r, Repr::Boxed, f);
                    }
                }
                Op::GenericBit { lhs, rhs, .. } => {
                    // Keep operand reprs unboxed so `lower.rs` runs `emit_to_i32_inline` directly
                    // without boxing or deopting on null/undefined/bool/f64.
                    let _ = (lhs, rhs);
                }
                Op::GenericToNumeric { src, frame } => {
                    let f = Some(*frame);
                    *src = coerce_for(graph, &mut new_insts, reprs, *src, Repr::Boxed, f);
                }
                Op::CmpBoxed {
                    lhs, rhs, frame, ..
                } => {
                    let f = Some(*frame);
                    *lhs = coerce_for(graph, &mut new_insts, reprs, *lhs, Repr::Boxed, f);
                    *rhs = coerce_for(graph, &mut new_insts, reprs, *rhs, Repr::Boxed, f);
                }
                Op::NotBool(v) => {
                    *v = coerce_for(graph, &mut new_insts, reprs, *v, Repr::Bool, None);
                }
                Op::CheckBounds { idx, len, frame } => {
                    let f = Some(*frame);
                    *idx = coerce_for(graph, &mut new_insts, reprs, *idx, Repr::I32, f);
                    *len = coerce_for(graph, &mut new_insts, reprs, *len, Repr::I32, f);
                }
                Op::CheckShape { obj, frame, .. }
                | Op::CheckShapeWritable { obj, frame, .. }
                | Op::CheckSeq { obj, frame }
                | Op::CheckDenseVecArray { obj, frame }
                | Op::LoadSeqLen { obj, frame }
                | Op::LoadSeqDataPtr { obj, frame }
                | Op::LoadDenseVecLen { obj, frame }
                | Op::LoadDenseVecDataPtr { obj, frame } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                }
                Op::LoadDenseVecElem { idx, frame, .. } => {
                    let f = Some(*frame);
                    *idx = coerce_for(graph, &mut new_insts, reprs, *idx, Repr::I32, f);
                }
                Op::LoadSeqTag { obj } | Op::LoadField { obj, .. } => {
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, None);
                }
                Op::GetProp { obj, frame, .. }
                | Op::GetPropPoly { obj, frame, .. }
                | Op::GetPrivate { obj, frame, .. } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                }
                Op::GetIndexSlow { obj, key, frame } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                    *key = coerce_for(graph, &mut new_insts, reprs, *key, Repr::Boxed, f);
                }
                Op::LoadSeqElement {
                    obj, idx, frame, ..
                } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                    *idx = coerce_for(graph, &mut new_insts, reprs, *idx, Repr::I32, f);
                }
                Op::StoreSeqElement {
                    obj,
                    idx,
                    val,
                    frame,
                    ..
                } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                    *idx = coerce_for(graph, &mut new_insts, reprs, *idx, Repr::I32, f);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::StoreField { obj, val, .. } => {
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, None);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, None);
                }
                Op::SetProp {
                    obj, val, frame, ..
                }
                | Op::SetPropPoly {
                    obj, val, frame, ..
                }
                | Op::SetPropTransition {
                    obj, val, frame, ..
                }
                | Op::SetPrivate {
                    obj, val, frame, ..
                } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::CheckCallee { callee, frame, .. }
                | Op::CheckFnApplyIntact { callee, frame, .. }
                | Op::CheckArrayMethod { callee, frame, .. } => {
                    let f = Some(*frame);
                    *callee = coerce_for(graph, &mut new_insts, reprs, *callee, Repr::Boxed, f);
                }
                Op::CheckArraySpeciesOk { arr, frame }
                | Op::CheckArrayProtoMethod { arr, frame, .. } => {
                    let f = Some(*frame);
                    *arr = coerce_for(graph, &mut new_insts, reprs, *arr, Repr::Boxed, f);
                }
                Op::CheckCollectionProtoMethod { recv, frame, .. } => {
                    let f = Some(*frame);
                    *recv = coerce_for(graph, &mut new_insts, reprs, *recv, Repr::Boxed, f);
                }
                Op::ArrayNewDense { cap, frame } => {
                    let f = Some(*frame);
                    *cap = coerce_for(graph, &mut new_insts, reprs, *cap, Repr::I32, f);
                }
                Op::ArrayPushOne { arr, val, frame } => {
                    let f = Some(*frame);
                    *arr = coerce_for(graph, &mut new_insts, reprs, *arr, Repr::Boxed, f);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::CollectionCall {
                    recv,
                    arg0,
                    arg1,
                    frame,
                    ..
                } => {
                    let f = Some(*frame);
                    *recv = coerce_for(graph, &mut new_insts, reprs, *recv, Repr::Boxed, f);
                    *arg0 = coerce_for(graph, &mut new_insts, reprs, *arg0, Repr::Boxed, f);
                    if let Some(a1) = arg1 {
                        *a1 = coerce_for(graph, &mut new_insts, reprs, *a1, Repr::Boxed, f);
                    }
                }
                Op::StoreCtx { val, frame, .. } => {
                    let f = Some(*frame);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::StoreCtxChecked { val, frame, .. } => {
                    let f = Some(*frame);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::LoadCtxFrom { ctx_id, frame, .. } => {
                    let f = Some(*frame);
                    *ctx_id = coerce_for(graph, &mut new_insts, reprs, *ctx_id, Repr::I32, f);
                }
                Op::StoreCtxFrom {
                    ctx_id, val, frame, ..
                } => {
                    let f = Some(*frame);
                    *ctx_id = coerce_for(graph, &mut new_insts, reprs, *ctx_id, Repr::I32, f);
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, f);
                }
                Op::GetSuperProp { home, frame, .. } => {
                    let f = Some(*frame);
                    *home = coerce_for(graph, &mut new_insts, reprs, *home, Repr::Boxed, f);
                }
                Op::NewArray { elems, frame } => {
                    let f = Some(*frame);
                    for e in elems.iter_mut() {
                        *e = coerce_for(graph, &mut new_insts, reprs, *e, Repr::Boxed, f);
                    }
                }
                Op::ConcatN { parts, frame } => {
                    let f = Some(*frame);
                    for p in parts.iter_mut() {
                        *p = coerce_for(graph, &mut new_insts, reprs, *p, Repr::Boxed, f);
                    }
                }
                Op::GetArrayProtoProp { obj, frame, .. } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                }
                Op::GetPropProxy { obj, frame, .. } => {
                    let f = Some(*frame);
                    *obj = coerce_for(graph, &mut new_insts, reprs, *obj, Repr::Boxed, f);
                }
                Op::Typeof { val } => {
                    *val = coerce_for(graph, &mut new_insts, reprs, *val, Repr::Boxed, None);
                }
                _ => {}
            }

            new_insts.push(inst);
        }

        graph.blocks[bi].insts = new_insts;
    }
}
