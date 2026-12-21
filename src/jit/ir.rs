//! Typed loop analysis and sole-consumer wrapping `i32` fusion passes for the JIT.
//!
//! Runs directly over [`FunctionProto::code`] and backward liveness bitmasks before
//! Cranelift IR lowering, enabling single-body unboxed `Int32`/`Float64` loop phis
//! and branchless wrapping `(a ± b) | 0` lowering without duplicating loop bodies.

use std::collections::HashSet;

use crate::bytecode::{Constant, FunctionProto, OpCode};

/// Kind of wrapping `i32` binary operation fused with `| 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrappingOp {
    /// Two's-complement wrapping `i32` addition.
    Add,
    /// Two's-complement wrapping `i32` subtraction.
    Sub,
}

/// Describes a fused `(a ± b) | 0` bytecode sequence starting at `pc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrappingFusion {
    /// Wrapping operation (`Add` or `Sub`).
    pub op: WrappingOp,
    /// Destination register of the final `BitOr`.
    pub dst: u16,
    /// Left operand register of the `Add`/`Sub`.
    pub a: u16,
    /// Right operand register of the `Add`/`Sub`.
    pub b: u16,
    /// Exclusive end PC (`bitor_pc + 1`); instructions in `(pc + 1)..end_pc` are skipped.
    pub end_pc: usize,
}

/// Unboxed register classification for a single call-free natural loop `[header..=back_pc]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypedLoop {
    /// First PC of the loop body (target of the single `LoopBack`).
    pub header: usize,
    /// PC of the single `LoopBack { target: header }`.
    pub back_pc: usize,
    /// Registers kept unboxed as `i32` inside the loop (includes loop-invariant `i32`s).
    pub i32_mask: u64,
    /// Subset of `i32_mask` modified inside the loop body (must be re-boxed on loop exits).
    pub modified_i32_mask: u64,
    /// Registers kept unboxed as `f64` inside the loop (includes loop-invariant `f64`s).
    pub f64_mask: u64,
    /// Subset of `f64_mask` modified inside the loop body (must be re-boxed on loop exits).
    pub modified_f64_mask: u64,
    /// Registers in `i32_mask` that are live entering `header` and need a pre-header guard.
    pub guard_i32_mask: u64,
    /// Registers in `f64_mask` that are live entering `header` and need a pre-header guard.
    pub guard_f64_mask: u64,
}

/// Combined analysis result consumed by the Cranelift IR builder.
#[derive(Debug, Clone)]
pub struct JitIrAnalysis {
    /// Per-PC wrapping `(a ± b) | 0` fusion descriptor, indexed by `pc`.
    pub wrapping_i32_ops: Vec<Option<WrappingFusion>>,
    /// Non-overlapping innermost call-free loops with at least one unboxed modified phi.
    pub typed_loops: Vec<TypedLoop>,
    /// Union of `i32_mask` across all [`TypedLoop`]s.
    pub any_i32_mask: u64,
    /// Union of `f64_mask` across all [`TypedLoop`]s.
    pub any_f64_mask: u64,
}

#[inline]
fn reg_bit(reg: u16) -> u64 {
    if (reg as usize) < 64 { 1u64 << reg } else { 0 }
}

/// Collects every bytecode PC targeted by a jump, branch, exception handler, or OSR entry.
fn collect_jump_targets(code: &[OpCode], osr_entry: Option<usize>) -> HashSet<usize> {
    let mut targets = HashSet::new();
    if let Some(pc) = osr_entry {
        targets.insert(pc);
    }
    for &op in code {
        match op {
            OpCode::Jump { target }
            | OpCode::LoopBack { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                targets.insert(target as usize);
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if catch_target != u32::MAX {
                    targets.insert(catch_target as usize);
                }
                if finally_target != u32::MAX {
                    targets.insert(finally_target as usize);
                }
            }
            _ => {}
        }
    }
    targets
}

fn is_boxed(boxed_mask: &[bool], reg: u16) -> bool {
    boxed_mask.get(reg as usize).copied().unwrap_or(false)
}

/// Scans `proto.code` for sole-consumer `(a ± b) | 0` patterns using `live_at`.
///
/// Matches:
/// 1. 3-op: `Add|AddInt|Sub { dst: tmp, a, b }; LoadSmi { dst: z, val: 0 }; BitOr { dst, tmp, z }`
/// 2. 2-op: `Add|AddInt|Sub { dst: tmp, a, b }; BitOr { dst, tmp, z }` where `z` is a known zero
///    register set by an earlier `LoadSmi { dst: z, val: 0 }` in the same straight-line run.
fn find_wrapping_fusions(
    code: &[OpCode],
    live_at: &[u64],
    boxed_mask: &[bool],
    jump_targets: &HashSet<usize>,
) -> Vec<Option<WrappingFusion>> {
    let n = code.len();
    let mut fusions = vec![None; n];
    let mut known_zero: u64 = 0;

    let mut pc = 0usize;
    while pc < n {
        if jump_targets.contains(&pc) {
            known_zero = 0;
        }
        let op = code[pc];
        let add_sub = match op {
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                Some((WrappingOp::Add, dst, a, b))
            }
            OpCode::Sub { dst, a, b } => Some((WrappingOp::Sub, dst, a, b)),
            _ => None,
        };

        if let Some((wop, tmp, a, b)) = add_sub
            && tmp < 64
            && a < 64
            && b < 64
            && !is_boxed(boxed_mask, tmp)
        {
            // Try 3-op pattern: Add/Sub; LoadSmi 0; BitOr
            if pc + 2 < n
                && !jump_targets.contains(&(pc + 1))
                && !jump_targets.contains(&(pc + 2))
                && let OpCode::LoadSmi { dst: z, val: 0 } = code[pc + 1]
                && z < 64
                && z != tmp
                && !is_boxed(boxed_mask, z)
                && let OpCode::BitOr { dst, a: oa, b: ob } = code[pc + 2]
                && dst < 64
                && !is_boxed(boxed_mask, dst)
                && ((oa == tmp && ob == z) || (oa == z && ob == tmp))
            {
                let live_after = live_at.get(pc + 3).copied().unwrap_or(0);
                let tmp_dead = tmp == dst || (live_after & reg_bit(tmp)) == 0;
                let z_dead = z == dst || (live_after & reg_bit(z)) == 0;
                if tmp_dead && z_dead {
                    fusions[pc] = Some(WrappingFusion {
                        op: wop,
                        dst,
                        a,
                        b,
                        end_pc: pc + 3,
                    });
                    known_zero &= !reg_bit(tmp);
                    known_zero &= !reg_bit(dst);
                    if z != dst {
                        known_zero |= reg_bit(z);
                    }
                    pc += 3;
                    continue;
                }
            }

            // Try 2-op pattern: Add/Sub; BitOr with known-zero reg
            if pc + 1 < n
                && !jump_targets.contains(&(pc + 1))
                && let OpCode::BitOr { dst, a: oa, b: ob } = code[pc + 1]
                && dst < 64
                && !is_boxed(boxed_mask, dst)
            {
                let is_tmp_and_zero =
                    (oa == tmp && ob < 64 && ob != tmp && (known_zero & reg_bit(ob)) != 0)
                        || (ob == tmp && oa < 64 && oa != tmp && (known_zero & reg_bit(oa)) != 0);
                if is_tmp_and_zero {
                    let live_after = live_at.get(pc + 2).copied().unwrap_or(0);
                    let tmp_dead = tmp == dst || (live_after & reg_bit(tmp)) == 0;
                    if tmp_dead {
                        fusions[pc] = Some(WrappingFusion {
                            op: wop,
                            dst,
                            a,
                            b,
                            end_pc: pc + 2,
                        });
                        known_zero &= !reg_bit(tmp);
                        known_zero &= !reg_bit(dst);
                        pc += 2;
                        continue;
                    }
                }
            }
        }

        // Maintain `known_zero` across straight-line ops.
        match op {
            OpCode::LoadSmi { dst, val: 0 } => {
                known_zero |= reg_bit(dst);
            }
            OpCode::Jump { .. }
            | OpCode::LoopBack { .. }
            | OpCode::Return { .. }
            | OpCode::Throw { .. }
            | OpCode::EndFinally { .. } => {
                known_zero = 0;
            }
            _ => {
                if let Some(dst) = op_simple_def(op) {
                    known_zero &= !reg_bit(dst);
                } else {
                    known_zero = 0;
                }
            }
        }
        pc += 1;
    }

    fusions
}

/// Returns the sole overwritten destination register for common non-branching ops,
/// or `None` for complex/call/control-flow ops (causing `known_zero` to reset).
fn op_simple_def(op: OpCode) -> Option<u16> {
    match op {
        OpCode::Nop
        | OpCode::JumpIfFalse { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfNullish { .. }
        | OpCode::JumpIfUndef { .. }
        | OpCode::SetGlobal { .. }
        | OpCode::SetUpvalue { .. }
        | OpCode::SetPropIc { .. }
        | OpCode::SetIndex { .. } => None,
        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadThis { dst }
        | OpCode::Move { dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::Add { dst, .. }
        | OpCode::AddInt { dst, .. }
        | OpCode::Sub { dst, .. }
        | OpCode::Mul { dst, .. }
        | OpCode::Div { dst, .. }
        | OpCode::Mod { dst, .. }
        | OpCode::BitAnd { dst, .. }
        | OpCode::BitOr { dst, .. }
        | OpCode::BitXor { dst, .. }
        | OpCode::Shl { dst, .. }
        | OpCode::Shr { dst, .. }
        | OpCode::UShr { dst, .. }
        | OpCode::Neg { dst, .. }
        | OpCode::Pos { dst, .. }
        | OpCode::Not { dst, .. }
        | OpCode::BitNot { dst, .. }
        | OpCode::Typeof { dst, .. }
        | OpCode::Lt { dst, .. }
        | OpCode::LessInt { dst, .. }
        | OpCode::LtEq { dst, .. }
        | OpCode::Gt { dst, .. }
        | OpCode::GtEq { dst, .. }
        | OpCode::StrictEq { dst, .. }
        | OpCode::StrictNe { dst, .. }
        | OpCode::EqEq { dst, .. }
        | OpCode::BangEq { dst, .. }
        | OpCode::GetPropIc { dst, .. }
        | OpCode::GetIndex { dst, .. }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::GetUpvalue { dst, .. }
        | OpCode::NewObject { dst }
        | OpCode::NewArray { dst, .. }
        | OpCode::In { dst, .. }
        | OpCode::Instanceof { dst, .. }
        | OpCode::ObjectKeys { dst, .. }
        | OpCode::MakeClosure { dst, .. }
        | OpCode::New { dst, .. }
        | OpCode::NewRegExp { dst, .. }
        | OpCode::DeleteProp { dst, .. }
        | OpCode::ArraySlice { dst, .. }
        | OpCode::ObjectRest { dst, .. }
        | OpCode::Pow { dst, .. }
        | OpCode::LoadNewTarget { dst }
        | OpCode::CallSpread { dst, .. }
        | OpCode::CallMethodSpread { dst, .. }
        | OpCode::NewSpread { dst, .. }
        | OpCode::GetTemplateObject { dst, .. }
        | OpCode::GetPrivate { dst, .. }
        | OpCode::HasPrivate { dst, .. }
        | OpCode::GetIterator { dst, .. }
        | OpCode::IteratorNext { dst, .. } => Some(dst),
        _ => None,
    }
}

fn is_disallowed_loop_op(op: OpCode) -> bool {
    matches!(
        op,
        OpCode::Call { .. }
            | OpCode::CallMethod { .. }
            | OpCode::New { .. }
            | OpCode::CallSpread { .. }
            | OpCode::CallMethodSpread { .. }
            | OpCode::NewSpread { .. }
            | OpCode::PushTry { .. }
            | OpCode::EndFinally { .. }
            | OpCode::BoxLocal { .. }
            | OpCode::CloseLocal { .. }
    )
}

fn has_external_jump_into_body(
    code: &[OpCode],
    header: usize,
    back_pc: usize,
    osr_entry: Option<usize>,
) -> bool {
    if let Some(osr) = osr_entry
        && osr > header
        && osr <= back_pc
    {
        return true;
    }
    for (pc, &op) in code.iter().enumerate() {
        let inside = pc >= header && pc <= back_pc;
        let check_target = |t: u32| {
            let ti = t as usize;
            ti > header && ti <= back_pc && !inside
        };
        match op {
            OpCode::LoopBack { target } => {
                let ti = target as usize;
                // Multiple back-edges targeting `header` disqualify this loop.
                if pc != back_pc && ti == header {
                    return true;
                }
                if check_target(target) {
                    return true;
                }
            }
            OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                if check_target(target) {
                    return true;
                }
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } if (catch_target != u32::MAX && check_target(catch_target))
                || (finally_target != u32::MAX && check_target(finally_target)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Analyzes `proto` to detect wrapping `(a ± b) | 0` fusions and innermost call-free typed loops.
pub fn analyze(
    proto: &FunctionProto,
    live_at: &[u64],
    boxed_mask: &[bool],
    osr_entry: Option<usize>,
) -> JitIrAnalysis {
    let code = &proto.code;
    let jump_targets = collect_jump_targets(code, osr_entry);
    let wrapping_i32_ops = find_wrapping_fusions(code, live_at, boxed_mask, &jump_targets);

    let mut non_boxed_64: u64 = 0;
    for r in 0..proto.reg_count.min(64) {
        if !is_boxed(boxed_mask, r) {
            non_boxed_64 |= 1u64 << r;
        }
    }

    let mut typed_loops = Vec::new();
    let mut any_i32_mask: u64 = 0;
    let mut any_f64_mask: u64 = 0;

    for (back_pc, &op) in code.iter().enumerate() {
        let OpCode::LoopBack { target } = op else {
            continue;
        };
        let header = target as usize;
        if header >= back_pc || back_pc >= code.len() {
            continue;
        }
        // Innermost loops only: no other LoopBack strictly inside `header..back_pc`.
        if code[header..back_pc]
            .iter()
            .any(|inner| matches!(inner, OpCode::LoopBack { .. }))
        {
            continue;
        }
        // Single-entry natural loop, no external jumps into `(header + 1)..=back_pc`.
        if has_external_jump_into_body(code, header, back_pc, osr_entry) {
            continue;
        }
        // Call-free, exception-free, unboxed-closure-free body.
        if code[header..=back_pc]
            .iter()
            .any(|inner| is_disallowed_loop_op(*inner))
        {
            continue;
        }

        let mut writes_i32: u64 = 0;
        let mut writes_f64: u64 = 0;
        let mut writes_other: u64 = 0;
        let mut reads_i32_ctx: u64 = 0;
        let mut reads_f64_ctx: u64 = 0;
        let mut reads_other_ctx: u64 = 0;

        let mut pc = header;
        while pc <= back_pc {
            if let Some(fusion) = wrapping_i32_ops.get(pc).copied().flatten()
                && fusion.end_pc <= back_pc + 1
            {
                writes_i32 |= reg_bit(fusion.dst);
                reads_i32_ctx |= reg_bit(fusion.a) | reg_bit(fusion.b);
                pc = fusion.end_pc;
                continue;
            }
            match code[pc] {
                OpCode::Nop | OpCode::Jump { .. } | OpCode::LoopBack { .. } => {}
                OpCode::IncLocal { dst } => {
                    writes_i32 |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(dst);
                }
                OpCode::LoadSmi { dst, .. } => {
                    writes_i32 |= reg_bit(dst);
                }
                OpCode::BitAnd { dst, a, b }
                | OpCode::BitOr { dst, a, b }
                | OpCode::BitXor { dst, a, b }
                | OpCode::Shl { dst, a, b }
                | OpCode::Shr { dst, a, b } => {
                    writes_i32 |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(a) | reg_bit(b);
                }
                OpCode::BitNot { dst, src } => {
                    writes_i32 |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(src);
                }
                OpCode::UShr { dst, a, b } => {
                    writes_other |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(a) | reg_bit(b);
                }
                OpCode::Add { dst, a, b }
                | OpCode::AddInt { dst, a, b }
                | OpCode::Sub { dst, a, b }
                | OpCode::Mul { dst, a, b }
                | OpCode::Div { dst, a, b } => {
                    writes_f64 |= reg_bit(dst);
                    reads_f64_ctx |= reg_bit(a) | reg_bit(b);
                }
                OpCode::Neg { dst, src } | OpCode::Pos { dst, src } => {
                    writes_f64 |= reg_bit(dst);
                    reads_f64_ctx |= reg_bit(src);
                }
                OpCode::LoadConst { dst, idx } => {
                    if matches!(proto.constants.get(idx as usize), Some(Constant::Number(_))) {
                        writes_f64 |= reg_bit(dst);
                    } else {
                        writes_other |= reg_bit(dst);
                    }
                }
                OpCode::LessInt { dst, a, b }
                | OpCode::Lt { dst, a, b }
                | OpCode::LtEq { dst, a, b }
                | OpCode::Gt { dst, a, b }
                | OpCode::GtEq { dst, a, b } => {
                    writes_other |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(a) | reg_bit(b);
                }
                OpCode::StrictEq { dst, a, b }
                | OpCode::StrictNe { dst, a, b }
                | OpCode::EqEq { dst, a, b }
                | OpCode::BangEq { dst, a, b }
                | OpCode::Mod { dst, a, b } => {
                    writes_other |= reg_bit(dst);
                    reads_other_ctx |= reg_bit(a) | reg_bit(b);
                }
                OpCode::JumpIfFalse { cond, .. } | OpCode::JumpIfTrue { cond, .. } => {
                    reads_other_ctx |= reg_bit(cond);
                }
                OpCode::JumpIfNullish { val, .. } | OpCode::JumpIfUndef { val, .. } => {
                    reads_other_ctx |= reg_bit(val);
                }
                OpCode::Move { dst, src }
                | OpCode::Not { dst, src }
                | OpCode::Typeof { dst, src }
                | OpCode::GetPropIc { dst, obj: src, .. } => {
                    writes_other |= reg_bit(dst);
                    reads_other_ctx |= reg_bit(src);
                }
                OpCode::GetIndex { dst, obj, key } => {
                    writes_other |= reg_bit(dst);
                    reads_other_ctx |= reg_bit(obj) | reg_bit(key);
                }
                OpCode::SetPropIc { obj, val, .. } => {
                    reads_other_ctx |= reg_bit(obj) | reg_bit(val);
                }
                OpCode::SetIndex { obj, key, val } => {
                    reads_other_ctx |= reg_bit(obj) | reg_bit(key) | reg_bit(val);
                }
                OpCode::Return { src }
                | OpCode::SetGlobal { src, .. }
                | OpCode::SetUpvalue { src, .. } => {
                    reads_other_ctx |= reg_bit(src);
                }
                other => {
                    if let Some(dst) = op_simple_def(other) {
                        writes_other |= reg_bit(dst);
                    }
                    // Conservative: any unknown op could read any register via `read_reg`,
                    // which lazily boxes active unboxed regs.
                }
            }
            pc += 1;
        }

        let writes_all = writes_i32 | writes_f64 | writes_other;
        let live_header = live_at.get(header).copied().unwrap_or(0);

        let modified_i32_mask = writes_i32 & !writes_f64 & !writes_other & non_boxed_64;
        let modified_f64_mask = writes_f64 & !writes_i32 & !writes_other & non_boxed_64;

        let inv_i32 = (!writes_all)
            & reads_i32_ctx
            & !reads_f64_ctx
            & !reads_other_ctx
            & non_boxed_64
            & live_header;
        let inv_f64 = (!writes_all)
            & reads_f64_ctx
            & !reads_i32_ctx
            & !reads_other_ctx
            & non_boxed_64
            & live_header;

        // Disjoint invariant.
        let i32_mask = (modified_i32_mask | inv_i32) & !(modified_f64_mask | inv_f64);
        let f64_mask = (modified_f64_mask | inv_f64) & !i32_mask;
        let modified_i32_mask = modified_i32_mask & i32_mask;
        let modified_f64_mask = modified_f64_mask & f64_mask;

        if modified_i32_mask == 0 && modified_f64_mask == 0 {
            continue;
        }

        let guard_i32_mask = i32_mask & live_header;
        let guard_f64_mask = f64_mask & live_header;

        any_i32_mask |= i32_mask;
        any_f64_mask |= f64_mask;
        typed_loops.push(TypedLoop {
            header,
            back_pc,
            i32_mask,
            modified_i32_mask,
            f64_mask,
            modified_f64_mask,
            guard_i32_mask,
            guard_f64_mask,
        });
    }

    JitIrAnalysis {
        wrapping_i32_ops,
        typed_loops,
        any_i32_mask,
        any_f64_mask,
    }
}
