//! Typed loop analysis and sole-consumer wrapping `i32` fusion passes for the JIT.
//!
//! Runs directly over [`FunctionProto::code`] and backward liveness bitmasks before
//! Cranelift IR lowering, enabling single-body unboxed `Int32`/`Float64` loop phis
//! and branchless wrapping `(a ± b) | 0` lowering without duplicating loop bodies.

use std::collections::HashSet;

use crate::bytecode::{
    Constant, FunctionProto, IDX_FB_TA_F32, IDX_FB_TA_F64, IDX_FB_TA_I8, IDX_FB_TA_I16,
    IDX_FB_TA_I32, IDX_FB_TA_U8, IDX_FB_TA_U8C, IDX_FB_TA_U16, IDX_FB_TA_U32, OpCode,
};
use crate::heap::{
    FAST_META_TA_F32, FAST_META_TA_F64, FAST_META_TA_I8, FAST_META_TA_I16, FAST_META_TA_I32,
    FAST_META_TA_U8, FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32,
};
use crate::ic::{BuiltinId, CallTarget};

/// Kind of wrapping `i32` binary operation fused with `| 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrappingOp {
    /// Two's-complement wrapping `i32` addition.
    Add,
    /// Two's-complement wrapping `i32` subtraction.
    Sub,
    /// Wrapping `i32` multiplication with `f64` `ToInt32` semantics on overflow.
    Mul,
}

/// Describes a fused `(a ± b) | 0`, `(a ± b) >>> 0`, `(a * b) | 0`, or `(a * b) >>> 0`
/// bytecode sequence starting at `pc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrappingFusion {
    /// Wrapping operation (`Add`, `Sub`, or `Mul`).
    pub op: WrappingOp,
    /// Destination register of the final `BitOr` or `UShr`.
    pub dst: u16,
    /// Left operand register of the `Add`/`Sub`/`Mul`.
    pub a: u16,
    /// Right operand register of the `Add`/`Sub`/`Mul`.
    pub b: u16,
    /// Exclusive end PC (`bitor_or_ushr_pc + 1`); instructions in `(pc + 1)..end_pc` are skipped.
    pub end_pc: usize,
    /// `true` for `>>> 0` (produces `u32` in `0..=4294967295`); `false` for `| 0` (produces `i32`).
    pub unsigned: bool,
}

/// Maximum number of loop-invariant TypedArrays hoisted per `TypedLoop`.
pub const MAX_HOISTED_TAS: usize = 6;

/// A loop-invariant `TypedArray` register whose backing pointer and length
/// are hoisted into the loop preheader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HoistedTypedArray {
    /// Register holding the loop-invariant `TypedArray` handle.
    pub reg: u16,
    /// Expected `FastSlotMeta::shape_or_tag` (`FAST_META_TA_*`).
    pub ta_tag: u32,
    /// Whether the loop performs any `SetIndex` into this register (requires `proto_index != 0` dirty guard in preheader).
    pub has_store: bool,
    /// Whether every `GetIndex`/`SetIndex` on `reg` in the loop uses the loop's proven bounded `bce_iv` index.
    pub bce_exclusive_iv: bool,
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
    /// Registers kept unboxed as `u32` (`0..=4294967295`) inside the loop (includes loop-invariant `u32`s).
    pub u32_mask: u64,
    /// Subset of `u32_mask` modified inside the loop body (must be re-boxed on loop exits).
    pub modified_u32_mask: u64,
    /// Registers kept unboxed as `f64` inside the loop (includes loop-invariant `f64`s).
    pub f64_mask: u64,
    /// Subset of `f64_mask` modified inside the loop body (must be re-boxed on loop exits).
    pub modified_f64_mask: u64,
    /// Registers in `i32_mask` that are live entering `header` and need a pre-header guard.
    pub guard_i32_mask: u64,
    /// Registers in `u32_mask` that are live entering `header` and need a pre-header guard.
    pub guard_u32_mask: u64,
    /// Registers in `f64_mask` that are live entering `header` and need a pre-header guard.
    pub guard_f64_mask: u64,
    /// Subset of `modified_i32_mask` induction registers proven `< i32::MAX` before their sole `IncLocal`.
    pub no_overflow_inc_mask: u64,
    /// Bounded induction variable `(idx_reg, bound_reg)` proven for preheader TypedArray BCE.
    pub bce_iv: Option<(u16, u16)>,
    /// Loop-invariant `TypedArray` handles hoisted into the loop preheader.
    pub hoisted_tas: Vec<HoistedTypedArray>,
}

/// Maximum number of scalarized property/element slots per virtual allocation.
const MAX_VIRTUAL_SLOTS: usize = 8;

/// Kind of scalar-replaced virtual heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VirtualAllocKind {
    /// Virtual plain object (`NewObject`) with `key_count` scalarized named slots.
    Object {
        /// Destination register holding the virtual object (never materialized).
        reg: u16,
        /// Number of distinct string property keys accessed on this virtual object (`<= 8`).
        key_count: u8,
    },
    /// Virtual dense array (`NewArray`) with `count` scalarized element slots.
    Array {
        /// Destination register holding the virtual array (never materialized).
        reg: u16,
        /// First source register copied into slot 0 at allocation time.
        start: u16,
        /// Number of elements (`<= 8`).
        count: u8,
    },
}

/// Scalar-replaced allocation descriptor for a single `NewObject` or `NewArray` PC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualAlloc {
    /// Dense virtual allocation index (`0..allocs.len()`).
    pub id: u16,
    /// Bytecode PC of the `NewObject` or `NewArray`.
    pub alloc_pc: usize,
    /// Inclusive last bytecode PC referencing this virtual allocation.
    pub last_use_pc: usize,
    /// Allocation kind and slot count.
    pub kind: VirtualAllocKind,
    /// Offset into the flat virtual slot `Variable` array in `IrState`.
    pub slot_base: u16,
}

/// Scalar-replaced property or index access targeting a [`VirtualAlloc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VirtualAccess {
    /// Index into `VirtualAllocPlan::allocs`.
    pub alloc_id: u16,
    /// Slot index within that virtual allocation (`0..key_count` or `0..count`).
    pub slot_idx: u8,
    /// `true` for `SetPropIc`/`SetIndex`, `false` for `GetPropIc`/`GetIndex`.
    pub is_store: bool,
    /// Value register for stores, or destination register for loads.
    pub reg: u16,
}

/// Per-PC virtual allocation plan consumed by the Cranelift IR builder.
#[derive(Debug, Clone, Default)]
pub struct VirtualAllocPlan {
    /// All accepted non-escaping virtual allocations.
    pub allocs: Vec<VirtualAlloc>,
    /// Total number of scalar slot `Variable`s (`I64`) to declare.
    pub total_slots: usize,
    /// Indexed by `pc`: `Some(alloc_id)` if `pc` is a scalar-replaced `NewObject`/`NewArray`.
    pub alloc_at: Vec<Option<u16>>,
    /// Indexed by `pc`: `Some(access)` if `pc` is a scalar-replaced get/set on a virtual alloc.
    pub access_at: Vec<Option<VirtualAccess>>,
    /// Indexed by `pc`: `true` if `pc` is a `Move` aliasing a virtual alloc that should be skipped.
    pub skip_at: Vec<bool>,
    /// Indexed by `pc`: earliest live virtual allocation PC whose lifetime covers `pc`.
    /// When a deopt occurs at `pc` while a virtual allocation is live, it rewinds to this PC.
    pub deopt_rewind_pc: Vec<Option<u32>>,
}

/// Maximum number of properties fused in a final-shape object literal init (`1..=8`).
pub const MAX_FUSED_LITERAL_SLOTS: usize = 8;

/// Action to emit at a bytecode PC belonging to a fused final-shape object literal init.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectLiteralInitAction {
    /// Skip the `NewObject` allocation; the object will be allocated at `EmitFinal`.
    SkipNewObject,
    /// Capture `val_reg` into `slot_idx` of the reusable literal buffer and skip `SetPropIc`.
    CaptureSlot {
        /// Property slot index (`0..MAX_FUSED_LITERAL_SLOTS`).
        slot_idx: u8,
        /// Bytecode register holding the property value.
        val_reg: u16,
    },
    /// Capture `val_reg` into `slot_idx`, allocate the object directly in `final_shape` with
    /// `count` slots, bail out to `new_pc` on `TAG_EMPTY`, and store into `dst`.
    EmitFinal {
        /// Property slot index of the final property (`count - 1`).
        slot_idx: u8,
        /// Bytecode register holding the final property value.
        val_reg: u16,
        /// Destination register of the original `NewObject`.
        dst: u16,
        /// Final `ShapeId` raw value after all `count` transitions.
        final_shape: u32,
        /// Number of properties initialized (`1..=MAX_FUSED_LITERAL_SLOTS`).
        count: u8,
        /// Bytecode PC of the skipped `NewObject` (bailout rewind target).
        new_pc: u32,
    },
}

/// Fused final-shape `NewObject` + consecutive `SetPropIc` literal initialization plan.
#[derive(Debug, Clone)]
pub struct ObjectLiteralInitPlan {
    /// Indexed by `pc`: action to emit if `pc` belongs to a fused object literal init.
    pub action_at: Vec<Option<ObjectLiteralInitAction>>,
    /// Indexed by `pc`: rewind target (`new_pc`) for intervening ops whose bailout must
    /// re-execute the skipped `NewObject`.
    pub deopt_rewind_pc: Vec<Option<u32>>,
    /// True if at least one fused object literal init was found.
    pub has_any: bool,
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
    /// Union of `u32_mask` across all [`TypedLoop`]s.
    pub any_u32_mask: u64,
    /// Union of `f64_mask` across all [`TypedLoop`]s.
    pub any_f64_mask: u64,
    /// Intra-block escape analysis & scalar replacement plan.
    pub virtual_allocs: VirtualAllocPlan,
    /// Fused final-shape object literal initialization plan.
    pub object_literal_inits: ObjectLiteralInitPlan,
}

#[inline]
fn reg_bit(reg: u16) -> u64 {
    if (reg as usize) < 64 { 1u64 << reg } else { 0 }
}

/// Returns `Some(u)` if `n` is an exact integer in `0x8000_0000..=0xffff_ffff`.
#[inline]
pub fn u32_const_value(n: f64) -> Option<u32> {
    if (2_147_483_648.0..=4_294_967_295.0).contains(&n) && n.trunc() == n {
        Some(n as u32)
    } else {
        None
    }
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

/// Scans `proto.code` for sole-consumer `(a ± b) | 0` and `(a * b) | 0` patterns using `live_at`.
///
/// Matches:
/// 1. 3-op: `Add|AddInt|Sub|Mul { dst: tmp, a, b }; LoadSmi { dst: z, val: 0 }; BitOr { dst, tmp, z }`
/// 2. 2-op: `Add|AddInt|Sub|Mul { dst: tmp, a, b }; BitOr { dst, tmp, z }` where `z` is a known zero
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
        let arith = match op {
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                Some((WrappingOp::Add, dst, a, b))
            }
            OpCode::Sub { dst, a, b } => Some((WrappingOp::Sub, dst, a, b)),
            OpCode::Mul { dst, a, b } => Some((WrappingOp::Mul, dst, a, b)),
            _ => None,
        };

        if let Some((wop, tmp, a, b)) = arith
            && tmp < 64
            && a < 64
            && b < 64
            && !is_boxed(boxed_mask, tmp)
        {
            // Try 3-op pattern: Add/Sub/Mul; LoadSmi 0; BitOr|UShr
            if pc + 2 < n
                && !jump_targets.contains(&(pc + 1))
                && !jump_targets.contains(&(pc + 2))
                && let OpCode::LoadSmi { dst: z, val: 0 } = code[pc + 1]
                && z < 64
                && z != tmp
                && !is_boxed(boxed_mask, z)
                && let Some((dst, unsigned)) = match code[pc + 2] {
                    OpCode::BitOr { dst, a: oa, b: ob }
                        if (oa == tmp && ob == z) || (oa == z && ob == tmp) =>
                    {
                        Some((dst, false))
                    }
                    OpCode::UShr { dst, a: oa, b: ob } if oa == tmp && ob == z => Some((dst, true)),
                    _ => None,
                }
                && dst < 64
                && !is_boxed(boxed_mask, dst)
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
                        unsigned,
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

            // Try 2-op pattern: Add/Sub/Mul; BitOr|UShr with known-zero reg
            if pc + 1 < n
                && !jump_targets.contains(&(pc + 1))
                && let Some((dst, unsigned)) = match code[pc + 1] {
                    OpCode::BitOr { dst, a: oa, b: ob }
                        if (oa == tmp
                            && ob < 64
                            && ob != tmp
                            && (known_zero & reg_bit(ob)) != 0)
                            || (ob == tmp
                                && oa < 64
                                && oa != tmp
                                && (known_zero & reg_bit(oa)) != 0) =>
                    {
                        Some((dst, false))
                    }
                    OpCode::UShr { dst, a: oa, b: ob }
                        if oa == tmp && ob < 64 && ob != tmp && (known_zero & reg_bit(ob)) != 0 =>
                    {
                        Some((dst, true))
                    }
                    _ => None,
                }
                && dst < 64
                && !is_boxed(boxed_mask, dst)
            {
                let live_after = live_at.get(pc + 2).copied().unwrap_or(0);
                let tmp_dead = tmp == dst || (live_after & reg_bit(tmp)) == 0;
                if tmp_dead {
                    fusions[pc] = Some(WrappingFusion {
                        op: wop,
                        dst,
                        a,
                        b,
                        end_pc: pc + 2,
                        unsigned,
                    });
                    known_zero &= !reg_bit(tmp);
                    known_zero &= !reg_bit(dst);
                    pc += 2;
                    continue;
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
        | OpCode::StoreCtx { .. }
        | OpCode::StoreCtxChecked { .. }
        | OpCode::SetPropIc { .. }
        | OpCode::DefineOwnPropIc { .. }
        | OpCode::SetIndex { .. }
        | OpCode::DefineOwnIndex { .. } => None,
        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadThis { dst }
        | OpCode::Move { dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::DecLocal { dst }
        | OpCode::ToNumeric { dst, .. }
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
        | OpCode::ToString { dst, .. }
        | OpCode::ConcatN { dst, .. }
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
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::NewObject { dst }
        | OpCode::NewArray { dst, .. }
        | OpCode::In { dst, .. }
        | OpCode::Instanceof { dst, .. }
        | OpCode::ObjectKeys { dst, .. }
        | OpCode::ForInHasKey { dst, .. }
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

fn pure_math_call_builtin(op: OpCode, proto: &FunctionProto) -> Option<BuiltinId> {
    let OpCode::CallMethod {
        argc, call_ic_idx, ..
    } = op
    else {
        return None;
    };
    let ic = proto.call_ics.get(call_ic_idx as usize)?;
    let CallTarget::NativeBuiltin { id } = ic.target else {
        return None;
    };
    match (id, argc) {
        (
            BuiltinId::MathAbs
            | BuiltinId::MathFloor
            | BuiltinId::MathSqrt
            | BuiltinId::MathSin
            | BuiltinId::MathCos,
            1,
        )
        | (BuiltinId::MathMin | BuiltinId::MathMax | BuiltinId::MathImul, 2) => Some(id),
        _ => None,
    }
}

fn is_disallowed_loop_op(op: OpCode, proto: &FunctionProto) -> bool {
    if pure_math_call_builtin(op, proto).is_some() {
        return false;
    }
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
            | OpCode::PushContext { .. }
            | OpCode::PopContext
            | OpCode::CopyContext
            | OpCode::LoadCtxChecked { .. }
            | OpCode::StoreCtxChecked { .. }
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

#[derive(Clone)]
struct VirtualCandidate {
    alloc_pc: usize,
    last_use_pc: usize,
    kind: VirtualAllocKind,
    accesses: Vec<(usize, u8, bool, u16)>,
    skip_pcs: Vec<usize>,
}

/// Returns `Some((can_deopt, use_mask, def_mask))` for a straight-line op inside
/// a virtual allocation window. Non-listed ops terminate the window scan.
fn classify_virtual_window_op(op: OpCode, constants: &[Constant]) -> Option<(bool, u64, u64)> {
    let (can_deopt, use_mask, def_mask) = match op {
        OpCode::Nop => (false, 0, 0),
        OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadSmi { dst, .. } => (false, 0, reg_bit(dst)),
        OpCode::LoadConst { dst, idx } => {
            if !matches!(constants.get(idx as usize), Some(Constant::Number(_))) {
                return None;
            }
            (false, 0, reg_bit(dst))
        }
        OpCode::Move { dst, src } => (false, reg_bit(src), reg_bit(dst)),
        OpCode::IncLocal { dst } => (true, reg_bit(dst), reg_bit(dst)),
        OpCode::DecLocal { dst } => (true, reg_bit(dst), reg_bit(dst)),
        OpCode::ToNumeric { dst, src } => (true, reg_bit(src), reg_bit(dst)),
        OpCode::Add { dst, a, b }
        | OpCode::AddInt { dst, a, b }
        | OpCode::Sub { dst, a, b }
        | OpCode::Mul { dst, a, b }
        | OpCode::Div { dst, a, b }
        | OpCode::Mod { dst, a, b }
        | OpCode::BitAnd { dst, a, b }
        | OpCode::BitOr { dst, a, b }
        | OpCode::BitXor { dst, a, b }
        | OpCode::Shl { dst, a, b }
        | OpCode::Shr { dst, a, b }
        | OpCode::UShr { dst, a, b }
        | OpCode::Lt { dst, a, b }
        | OpCode::LessInt { dst, a, b }
        | OpCode::LtEq { dst, a, b }
        | OpCode::Gt { dst, a, b }
        | OpCode::GtEq { dst, a, b }
        | OpCode::StrictEq { dst, a, b }
        | OpCode::StrictNe { dst, a, b }
        | OpCode::EqEq { dst, a, b }
        | OpCode::BangEq { dst, a, b } => (true, reg_bit(a) | reg_bit(b), reg_bit(dst)),
        OpCode::Neg { dst, src }
        | OpCode::Pos { dst, src }
        | OpCode::BitNot { dst, src }
        | OpCode::Not { dst, src } => (true, reg_bit(src), reg_bit(dst)),
        OpCode::NewObject { dst } => (true, 0, reg_bit(dst)),
        OpCode::NewArray { dst, start, count } => {
            let mut um = 0u64;
            for k in 0..count {
                um |= reg_bit(start.saturating_add(k));
            }
            (true, um, reg_bit(dst))
        }
        OpCode::SetPropIc { obj, val, .. } | OpCode::DefineOwnPropIc { obj, val, .. } => {
            (false, reg_bit(obj) | reg_bit(val), 0)
        }
        OpCode::GetPropIc { dst, obj, .. } => (false, reg_bit(obj), reg_bit(dst)),
        OpCode::SetIndex { obj, key, val } | OpCode::DefineOwnIndex { obj, key, val } => {
            (false, reg_bit(obj) | reg_bit(key) | reg_bit(val), 0)
        }
        OpCode::GetIndex { dst, obj, key } => (false, reg_bit(obj) | reg_bit(key), reg_bit(dst)),
        OpCode::Jump { .. } => (false, 0, 0),
        OpCode::JumpIfFalse { cond, .. } | OpCode::JumpIfTrue { cond, .. } => {
            (false, reg_bit(cond), 0)
        }
        _ => return None,
    };
    Some((can_deopt, use_mask, def_mask))
}

/// Scans `proto.code` for acyclic single-entry (intra-block and cross-block diamond)
/// non-escaping `NewObject` and `NewArray` allocations eligible for scalar replacement.
fn find_virtual_allocs(
    proto: &FunctionProto,
    live_at: &[u64],
    boxed_mask: &[bool],
    jump_targets: &HashSet<usize>,
    wrapping_i32_ops: &[Option<WrappingFusion>],
) -> VirtualAllocPlan {
    let code = &proto.code;
    let n = code.len();
    let reg_count = proto.reg_count as usize;
    let mut plan = VirtualAllocPlan {
        allocs: Vec::new(),
        total_slots: 0,
        alloc_at: vec![None; n],
        access_at: vec![None; n],
        skip_at: vec![false; n],
        deopt_rewind_pc: vec![None; n],
    };

    // Track known constant Smi values within each straight-line basic block for array indices.
    let mut smi_at_pc: Vec<[Option<i32>; 64]> = Vec::with_capacity(n);
    let mut cur_smi: [Option<i32>; 64] = [None; 64];
    for (pc, &op) in code.iter().enumerate() {
        if jump_targets.contains(&pc) {
            cur_smi = [None; 64];
        }
        smi_at_pc.push(cur_smi);
        match op {
            OpCode::LoadSmi { dst, val } if (dst as usize) < 64 => {
                cur_smi[dst as usize] = Some(val);
            }
            OpCode::Jump { .. }
            | OpCode::LoopBack { .. }
            | OpCode::Return { .. }
            | OpCode::Throw { .. }
            | OpCode::EndFinally { .. } => {
                cur_smi = [None; 64];
            }
            _ => {
                if let Some(dst) = op_simple_def(op) {
                    if (dst as usize) < 64 {
                        cur_smi[dst as usize] = None;
                    }
                } else if !matches!(
                    op,
                    OpCode::Nop
                        | OpCode::SetPropIc { .. }
                        | OpCode::DefineOwnPropIc { .. }
                        | OpCode::SetIndex { .. }
                        | OpCode::DefineOwnIndex { .. }
                        | OpCode::SetGlobal { .. }
                        | OpCode::StoreCtx { .. }
                        | OpCode::StoreCtxChecked { .. }
                        | OpCode::JumpIfFalse { .. }
                        | OpCode::JumpIfTrue { .. }
                        | OpCode::JumpIfNullish { .. }
                        | OpCode::JumpIfUndef { .. }
                ) {
                    cur_smi = [None; 64];
                }
            }
        }
    }

    // Precompute backward-edge targets and predecessor PC bounds for every jump target
    // so cross-block diamond regions stay strictly acyclic and single-entry.
    let mut back_edge_targets = vec![false; n];
    let mut min_pred_pc = vec![usize::MAX; n];
    let mut max_pred_pc = vec![0usize; n];
    let mut record_edge = |src_pc: usize, target: u32, force_back: bool| {
        let t = target as usize;
        if t < n {
            if force_back || t <= src_pc {
                back_edge_targets[t] = true;
            }
            if src_pc < min_pred_pc[t] {
                min_pred_pc[t] = src_pc;
            }
            if src_pc > max_pred_pc[t] {
                max_pred_pc[t] = src_pc;
            }
        }
    };
    for (pc, &op) in code.iter().enumerate() {
        match op {
            OpCode::LoopBack { target } => record_edge(pc, target, true),
            OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => record_edge(pc, target, false),
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if catch_target != u32::MAX {
                    record_edge(pc, catch_target, false);
                }
                if finally_target != u32::MAX {
                    record_edge(pc, finally_target, false);
                }
            }
            _ => {}
        }
    }

    let mut candidates: Vec<VirtualCandidate> = Vec::new();
    for alloc_pc in 0..n {
        let (is_object, r, arr_start, arr_count) = match code[alloc_pc] {
            OpCode::NewObject { dst } => (true, dst, 0u16, 0u16),
            OpCode::NewArray { dst, start, count } => {
                if (count as usize) > MAX_VIRTUAL_SLOTS
                    || (start as usize).saturating_add(count as usize) > reg_count
                {
                    continue;
                }
                (false, dst, start, count)
            }
            _ => continue,
        };
        if r >= 64 || is_boxed(boxed_mask, r) {
            continue;
        }
        let mut alias_mask: u64 = reg_bit(r);
        let mut keys: Vec<&str> = Vec::new();
        let mut dom_written_mask: u8 = 0;
        let mut accesses: Vec<(usize, u8, bool, u16)> = Vec::new();
        let mut skip_pcs: Vec<usize> = Vec::new();
        let mut last_use_pc = alloc_pc;
        let mut max_branch_target = 0usize;
        let mut branch_aliases: u64 = 0;
        let mut valid = true;

        // If dead immediately after allocation with no uses, skip (trivial dead alloc).
        let live_after_alloc = live_at.get(alloc_pc + 1).copied().unwrap_or(0);
        if (live_after_alloc & alias_mask) == 0 {
            continue;
        }

        let mut scan_pc = alloc_pc + 1;
        while scan_pc < n {
            if back_edge_targets[scan_pc] {
                valid = false;
                break;
            }
            if jump_targets.contains(&scan_pc)
                && (min_pred_pc[scan_pc] < alloc_pc || max_pred_pc[scan_pc] >= scan_pc)
            {
                // External or backward edge enters the region.
                valid = false;
                break;
            }
            let in_branch = scan_pc < max_branch_target;
            if !in_branch {
                let live_here = live_at.get(scan_pc).copied().unwrap_or(0);
                alias_mask &= live_here;
                if alias_mask == 0 {
                    break;
                }
            }
            if let Some(fusion) = wrapping_i32_ops.get(scan_pc).copied().flatten() {
                if ((reg_bit(fusion.a) | reg_bit(fusion.b)) & alias_mask) != 0 {
                    valid = false;
                    break;
                }
                if in_branch && (reg_bit(fusion.dst) & alias_mask) != 0 {
                    valid = false;
                    break;
                }
                if !in_branch {
                    alias_mask &= !reg_bit(fusion.dst);
                    if fusion.end_pc >= max_branch_target {
                        let live_after = live_at.get(fusion.end_pc).copied().unwrap_or(0);
                        alias_mask &= live_after;
                        if alias_mask == 0 {
                            break;
                        }
                    }
                }
                scan_pc = fusion.end_pc;
                continue;
            }
            let op = code[scan_pc];
            let Some((_can_deopt, use_mask, def_mask)) =
                classify_virtual_window_op(op, &proto.constants)
            else {
                valid = false;
                break;
            };

            if let OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. } = op
            {
                let t = target as usize;
                if t <= scan_pc || t >= n || (use_mask & alias_mask) != 0 {
                    valid = false;
                    break;
                }
                if t > max_branch_target {
                    if branch_aliases != 0
                        && (live_at.get(t).copied().unwrap_or(0) & branch_aliases) != 0
                    {
                        valid = false;
                        break;
                    }
                    max_branch_target = t;
                } else if branch_aliases != 0
                    && matches!(op, OpCode::JumpIfFalse { .. } | OpCode::JumpIfTrue { .. })
                    && (live_at.get(t).copied().unwrap_or(0) & branch_aliases) != 0
                {
                    valid = false;
                    break;
                }
                // Leaving the current arm via unconditional forward jump: arm-local
                // Move aliases must be dead at the target and must not leak into sibling arms.
                if matches!(op, OpCode::Jump { .. }) && branch_aliases != 0 {
                    let live_at_target = live_at.get(t).copied().unwrap_or(0);
                    if (live_at_target & branch_aliases) != 0 {
                        valid = false;
                        break;
                    }
                    alias_mask &= !branch_aliases;
                    branch_aliases = 0;
                }
                scan_pc += 1;
                continue;
            }

            let mut handled_virtual = false;
            if let OpCode::Move { dst: new_r, src } = op {
                if (alias_mask & reg_bit(src)) != 0 {
                    if (new_r as usize) >= 64 || is_boxed(boxed_mask, new_r) {
                        valid = false;
                        break;
                    }
                    if in_branch {
                        if (alias_mask & reg_bit(new_r)) != 0 {
                            valid = false;
                            break;
                        }
                        let live_at_end = live_at.get(max_branch_target).copied().unwrap_or(0);
                        if (live_at_end & reg_bit(new_r)) != 0 {
                            valid = false;
                            break;
                        }
                        branch_aliases |= reg_bit(new_r);
                    }
                    skip_pcs.push(scan_pc);
                    alias_mask |= reg_bit(new_r);
                    handled_virtual = true;
                } else if (alias_mask & reg_bit(new_r)) != 0 {
                    if in_branch {
                        valid = false;
                        break;
                    }
                    alias_mask &= !reg_bit(new_r);
                }
            } else if is_object {
                match op {
                    OpCode::SetPropIc {
                        obj, name_idx, val, ..
                    }
                    | OpCode::DefineOwnPropIc {
                        obj, name_idx, val, ..
                    } if (alias_mask & reg_bit(obj)) != 0 => {
                        if (alias_mask & reg_bit(val)) != 0 {
                            valid = false;
                            break;
                        }
                        let Some(Constant::String(key)) = proto.constants.get(name_idx as usize)
                        else {
                            valid = false;
                            break;
                        };
                        if key.as_ref() == "__proto__" {
                            valid = false;
                            break;
                        }
                        let slot_idx =
                            if let Some(pos) = keys.iter().position(|k| *k == key.as_ref()) {
                                pos as u8
                            } else if keys.len() < MAX_VIRTUAL_SLOTS {
                                let pos = keys.len() as u8;
                                keys.push(key.as_ref());
                                pos
                            } else {
                                valid = false;
                                break;
                            };
                        if !in_branch {
                            dom_written_mask |= 1u8 << slot_idx;
                        }
                        accesses.push((scan_pc, slot_idx, true, val));
                        last_use_pc = scan_pc;
                        handled_virtual = true;
                    }
                    OpCode::GetPropIc {
                        dst, obj, name_idx, ..
                    } if (alias_mask & reg_bit(obj)) != 0 => {
                        let Some(Constant::String(key)) = proto.constants.get(name_idx as usize)
                        else {
                            valid = false;
                            break;
                        };
                        let Some(pos) = keys.iter().position(|k| *k == key.as_ref()) else {
                            valid = false;
                            break;
                        };
                        let slot_idx = pos as u8;
                        if (dom_written_mask & (1u8 << slot_idx)) == 0 {
                            valid = false;
                            break;
                        }
                        if in_branch && (alias_mask & reg_bit(dst)) != 0 {
                            valid = false;
                            break;
                        }
                        accesses.push((scan_pc, slot_idx, false, dst));
                        if !in_branch {
                            alias_mask &= !reg_bit(dst);
                        }
                        last_use_pc = scan_pc;
                        handled_virtual = true;
                    }
                    _ => {}
                }
            } else {
                match op {
                    OpCode::SetIndex { obj, key, val } if (alias_mask & reg_bit(obj)) != 0 => {
                        if ((reg_bit(val) | reg_bit(key)) & alias_mask) != 0 || (key as usize) >= 64
                        {
                            valid = false;
                            break;
                        }
                        let Some(k) = smi_at_pc[scan_pc][key as usize] else {
                            valid = false;
                            break;
                        };
                        if k < 0 || k >= i32::from(arr_count) {
                            valid = false;
                            break;
                        }
                        accesses.push((scan_pc, k as u8, true, val));
                        last_use_pc = scan_pc;
                        handled_virtual = true;
                    }
                    OpCode::GetIndex { dst, obj, key } if (alias_mask & reg_bit(obj)) != 0 => {
                        if (reg_bit(key) & alias_mask) != 0 || (key as usize) >= 64 {
                            valid = false;
                            break;
                        }
                        let Some(k) = smi_at_pc[scan_pc][key as usize] else {
                            valid = false;
                            break;
                        };
                        if k < 0 || k >= i32::from(arr_count) {
                            valid = false;
                            break;
                        }
                        if in_branch && (alias_mask & reg_bit(dst)) != 0 {
                            valid = false;
                            break;
                        }
                        accesses.push((scan_pc, k as u8, false, dst));
                        if !in_branch {
                            alias_mask &= !reg_bit(dst);
                        }
                        last_use_pc = scan_pc;
                        handled_virtual = true;
                    }
                    _ => {}
                }
            }

            if !handled_virtual {
                if (use_mask & alias_mask) != 0 {
                    valid = false;
                    break;
                }
                if in_branch && (def_mask & alias_mask) != 0 {
                    valid = false;
                    break;
                }
                if !in_branch {
                    alias_mask &= !def_mask;
                }
            }

            if scan_pc + 1 >= max_branch_target {
                let live_after = live_at.get(scan_pc + 1).copied().unwrap_or(0);
                if branch_aliases != 0 {
                    if (live_after & branch_aliases) != 0 {
                        valid = false;
                        break;
                    }
                    alias_mask &= !branch_aliases;
                    branch_aliases = 0;
                }
                alias_mask &= live_after;
                if alias_mask == 0 {
                    break;
                }
            }
            scan_pc += 1;
        }

        if !valid || scan_pc >= n || accesses.is_empty() || alias_mask != 0 {
            continue;
        }
        skip_pcs.retain(|&spc| spc <= last_use_pc);
        let kind = if is_object {
            if keys.is_empty() {
                continue;
            }
            VirtualAllocKind::Object {
                reg: r,
                key_count: keys.len() as u8,
            }
        } else {
            VirtualAllocKind::Array {
                reg: r,
                start: arr_start,
                count: arr_count as u8,
            }
        };
        candidates.push(VirtualCandidate {
            alloc_pc,
            last_use_pc,
            kind,
            accesses,
            skip_pcs,
        });
    }

    // Fixed-point prune: inside every surviving candidate's `(alloc_pc + 1)..=last_use_pc`,
    // any `NewObject`/`NewArray` must itself be a surviving virtual alloc, and any
    // `GetPropIc`/`SetPropIc`/`GetIndex`/`SetIndex` must target a surviving virtual alloc.
    let mut alive = vec![true; candidates.len()];
    loop {
        let mut alloc_pcs = HashSet::new();
        let mut access_pcs = HashSet::new();
        for (i, cand) in candidates.iter().enumerate() {
            if alive[i] {
                alloc_pcs.insert(cand.alloc_pc);
                for &(apc, _, _, _) in &cand.accesses {
                    access_pcs.insert(apc);
                }
            }
        }
        let mut changed = false;
        for (i, cand) in candidates.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            let mut pc = cand.alloc_pc + 1;
            while pc <= cand.last_use_pc {
                if let Some(fusion) = wrapping_i32_ops.get(pc).copied().flatten() {
                    pc = fusion.end_pc;
                    continue;
                }
                match code[pc] {
                    OpCode::NewObject { .. } | OpCode::NewArray { .. } => {
                        if !alloc_pcs.contains(&pc) {
                            alive[i] = false;
                            changed = true;
                            break;
                        }
                    }
                    OpCode::GetPropIc { .. }
                    | OpCode::SetPropIc { .. }
                    | OpCode::DefineOwnPropIc { .. }
                    | OpCode::GetIndex { .. }
                    | OpCode::SetIndex { .. }
                    | OpCode::DefineOwnIndex { .. }
                        if !access_pcs.contains(&pc) =>
                    {
                        alive[i] = false;
                        changed = true;
                        break;
                    }
                    _ => {}
                }
                pc += 1;
            }
        }
        if !changed {
            break;
        }
    }

    // Deopt-rewind safety check on merged overlapping intervals `[group_start..=group_end]`.
    let mut intervals: Vec<(usize, usize, Vec<usize>)> = Vec::new();
    for (i, cand) in candidates.iter().enumerate() {
        if !alive[i] {
            continue;
        }
        if let Some(last) = intervals.last_mut()
            && cand.alloc_pc <= last.1
        {
            if cand.last_use_pc > last.1 {
                last.1 = cand.last_use_pc;
            }
            last.2.push(i);
        } else {
            intervals.push((cand.alloc_pc, cand.last_use_pc, vec![i]));
        }
    }

    let mut boxed_64: u64 = 0;
    for r in 0..boxed_mask.len().min(64) {
        if is_boxed(boxed_mask, r as u16) {
            boxed_64 |= reg_bit(r as u16);
        }
    }

    for (group_start, group_end, members) in intervals {
        let live_at_start = live_at.get(group_start).copied().unwrap_or(0);
        let mut clobbered: u64 = 0;
        let mut group_ok = true;
        let mut pc = group_start;
        while pc <= group_end {
            if let Some(fusion) = wrapping_i32_ops.get(pc).copied().flatten() {
                if clobbered != 0 || (reg_bit(fusion.dst) & boxed_64) != 0 {
                    group_ok = false;
                    break;
                }
                clobbered |= reg_bit(fusion.dst) & live_at_start;
                pc = fusion.end_pc;
                continue;
            }
            let Some((can_deopt, _use_mask, def_mask)) =
                classify_virtual_window_op(code[pc], &proto.constants)
            else {
                group_ok = false;
                break;
            };
            if clobbered != 0 && can_deopt {
                group_ok = false;
                break;
            }
            let is_virtual_skip_or_alloc = members.iter().any(|&idx| {
                candidates[idx].alloc_pc == pc || candidates[idx].skip_pcs.contains(&pc)
            });
            if !is_virtual_skip_or_alloc
                && !matches!(
                    code[pc],
                    OpCode::SetPropIc { .. }
                        | OpCode::DefineOwnPropIc { .. }
                        | OpCode::SetIndex { .. }
                        | OpCode::DefineOwnIndex { .. }
                )
            {
                if (def_mask & boxed_64) != 0 {
                    group_ok = false;
                    break;
                }
                clobbered |= def_mask & live_at_start;
            }
            pc += 1;
        }
        if !group_ok {
            for idx in members {
                alive[idx] = false;
            }
        } else {
            for slot in &mut plan.deopt_rewind_pc[group_start..=group_end] {
                *slot = Some(slot.map_or(group_start as u32, |prev| prev.min(group_start as u32)));
            }
        }
    }

    for (i, cand) in candidates.into_iter().enumerate() {
        if !alive[i] {
            continue;
        }
        let id = plan.allocs.len() as u16;
        let slot_count = match cand.kind {
            VirtualAllocKind::Object { key_count, .. } => key_count as usize,
            VirtualAllocKind::Array { count, .. } => count as usize,
        };
        let slot_base = plan.total_slots as u16;
        plan.total_slots += slot_count;
        plan.alloc_at[cand.alloc_pc] = Some(id);
        for (apc, slot_idx, is_store, reg) in cand.accesses {
            plan.access_at[apc] = Some(VirtualAccess {
                alloc_id: id,
                slot_idx,
                is_store,
                reg,
            });
        }
        for spc in cand.skip_pcs {
            plan.skip_at[spc] = true;
        }
        plan.allocs.push(VirtualAlloc {
            id,
            alloc_pc: cand.alloc_pc,
            last_use_pc: cand.last_use_pc,
            kind: cand.kind,
            slot_base,
        });
    }

    plan
}

#[allow(clippy::too_many_arguments)]
fn compute_no_overflow_inc_mask(
    code: &[OpCode],
    proto: &FunctionProto,
    header: usize,
    back_pc: usize,
    i32_mask: u64,
    modified_i32_mask: u64,
    writes_all: u64,
    wrapping_i32_ops: &[Option<WrappingFusion>],
) -> u64 {
    if modified_i32_mask == 0 || header >= back_pc {
        return 0;
    }

    // Match loop header guard:
    // - `header`: `LoadSmi { dst: lim, val }` (0 <= val <= i32::MAX) or
    //   `LoadConst { dst: lim, idx }` (Constant::Number(n), 0.0 <= n <= i32::MAX as f64),
    //   `header + 1`: `LessInt|Lt { dst: c, a: r, b: lim }`,
    //   `header + 2`: `JumpIfFalse { cond: c, target: exit }` (exit > back_pc).
    // - OR `header`: `LessInt|Lt { dst: c, a: r, b: lim }`,
    //   `header + 1`: `JumpIfFalse { cond: c, target: exit }` (exit > back_pc)
    //   where `lim` is loop-invariant and in `i32_mask`.
    let (cond_pc, ind_reg, lim_reg, cond_reg) = match code[header] {
        OpCode::LoadSmi { dst: lim, val } if val >= 0 && header + 2 <= back_pc => {
            match (code[header + 1], code[header + 2]) {
                (
                    OpCode::LessInt { dst: c, a: r, b } | OpCode::Lt { dst: c, a: r, b },
                    OpCode::JumpIfFalse { cond, target: exit },
                ) if b == lim && cond == c && (exit as usize) > back_pc => (header + 2, r, lim, c),
                _ => return 0,
            }
        }
        OpCode::LoadConst { dst: lim, idx }
            if header + 2 <= back_pc
                && matches!(
                    proto.constants.get(idx as usize),
                    Some(Constant::Number(n))
                        if n.is_finite() && (0.0..=i32::MAX as f64).contains(n)
                ) =>
        {
            match (code[header + 1], code[header + 2]) {
                (
                    OpCode::LessInt { dst: c, a: r, b } | OpCode::Lt { dst: c, a: r, b },
                    OpCode::JumpIfFalse { cond, target: exit },
                ) if b == lim && cond == c && (exit as usize) > back_pc => (header + 2, r, lim, c),
                _ => return 0,
            }
        }
        OpCode::LessInt {
            dst: c,
            a: r,
            b: lim,
        }
        | OpCode::Lt {
            dst: c,
            a: r,
            b: lim,
        } if header < back_pc
            && (writes_all & reg_bit(lim)) == 0
            && (i32_mask & reg_bit(lim)) != 0 =>
        {
            match code[header + 1] {
                OpCode::JumpIfFalse { cond, target: exit }
                    if cond == c && (exit as usize) > back_pc =>
                {
                    (header + 1, r, lim, c)
                }
                _ => return 0,
            }
        }
        _ => return 0,
    };

    let ind_bit = reg_bit(ind_reg);
    if ind_bit == 0
        || (modified_i32_mask & ind_bit) == 0
        || ind_reg == lim_reg
        || ind_reg == cond_reg
    {
        return 0;
    }

    // Ensure `ind_reg` is modified ONLY by a single `IncLocal` strictly after the guard.
    let mut inc_pc: Option<usize> = None;
    let mut pc = header;
    while pc <= back_pc {
        if let Some(fusion) = wrapping_i32_ops.get(pc).copied().flatten()
            && fusion.end_pc <= back_pc + 1
        {
            if fusion.dst == ind_reg {
                return 0;
            }
            pc = fusion.end_pc;
            continue;
        }
        match code[pc] {
            OpCode::IncLocal { dst } if dst == ind_reg => {
                if inc_pc.is_some() || pc <= cond_pc {
                    return 0;
                }
                inc_pc = Some(pc);
            }
            other => {
                if op_simple_def(other) == Some(ind_reg) {
                    return 0;
                }
            }
        }
        pc += 1;
    }

    let Some(inc_pc) = inc_pc else {
        return 0;
    };

    // Ensure no internal backward jump can re-enter `(cond_pc + 1)..=inc_pc` without
    // re-executing the loop guard.
    for (jpc, &op) in code.iter().enumerate().take(back_pc + 1).skip(header) {
        let target = match op {
            OpCode::Jump { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. }
            | OpCode::LoopBack { target } => target as usize,
            _ => continue,
        };
        if target > header && target <= inc_pc && target <= jpc {
            return 0;
        }
    }

    ind_bit
}

/// Analyzes `proto` to detect wrapping `(a ± b) | 0` fusions, innermost call-free typed loops,
/// and intra-block scalar-replaceable virtual allocations.
pub fn analyze(
    proto: &FunctionProto,
    live_at: &[u64],
    boxed_mask: &[bool],
    osr_entry: Option<usize>,
    enable_virtual_allocs: bool,
) -> JitIrAnalysis {
    let code = &proto.code;
    let jump_targets = collect_jump_targets(code, osr_entry);
    let wrapping_i32_ops = find_wrapping_fusions(code, live_at, boxed_mask, &jump_targets);
    let virtual_allocs = if enable_virtual_allocs {
        find_virtual_allocs(proto, live_at, boxed_mask, &jump_targets, &wrapping_i32_ops)
    } else {
        VirtualAllocPlan {
            allocs: Vec::new(),
            total_slots: 0,
            alloc_at: vec![None; code.len()],
            access_at: vec![None; code.len()],
            deopt_rewind_pc: vec![None; code.len()],
            skip_at: Vec::new(),
        }
    };
    let object_literal_inits = if enable_virtual_allocs {
        find_object_literal_inits(proto, boxed_mask, &jump_targets, &virtual_allocs)
    } else {
        ObjectLiteralInitPlan {
            action_at: vec![None; code.len()],
            deopt_rewind_pc: vec![None; code.len()],
            has_any: false,
        }
    };

    let mut non_boxed_64: u64 = 0;
    for r in 0..proto.reg_count.min(64) {
        if !is_boxed(boxed_mask, r) {
            non_boxed_64 |= 1u64 << r;
        }
    }

    let mut typed_loops = Vec::new();
    let mut any_i32_mask: u64 = 0;
    let mut any_u32_mask: u64 = 0;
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
        // Call-free (except pure Math.* builtins), exception-free, unboxed-closure-free body.
        if code[header..=back_pc]
            .iter()
            .any(|inner| is_disallowed_loop_op(*inner, proto))
        {
            continue;
        }

        let live_header = live_at.get(header).copied().unwrap_or(0);

        fn fb_to_ta_tag(fb: u16) -> Option<u32> {
            match fb {
                IDX_FB_TA_F32 => Some(FAST_META_TA_F32),
                IDX_FB_TA_F64 => Some(FAST_META_TA_F64),
                IDX_FB_TA_I32 => Some(FAST_META_TA_I32),
                IDX_FB_TA_U8 => Some(FAST_META_TA_U8),
                IDX_FB_TA_U32 => Some(FAST_META_TA_U32),
                IDX_FB_TA_I8 => Some(FAST_META_TA_I8),
                IDX_FB_TA_U8C => Some(FAST_META_TA_U8C),
                IDX_FB_TA_I16 => Some(FAST_META_TA_I16),
                IDX_FB_TA_U16 => Some(FAST_META_TA_U16),
                _ => None,
            }
        }

        // Pass 1: collect candidate loop-invariant TypedArray registers with monomorphic
        // IDX_FB_TA_* feedback.
        let mut ta_candidates: Vec<HoistedTypedArray> = Vec::new();
        let mut ta_rejected: u64 = 0;
        let mut ta_written: u64 = 0;
        let mut ta_other_use: u64 = 0;
        let mut p1 = header;
        while p1 <= back_pc {
            let op1 = code[p1];
            match op1 {
                OpCode::GetIndex { dst, obj, key } => {
                    ta_written |= reg_bit(dst);
                    ta_other_use |= reg_bit(dst) | reg_bit(key);
                    let fb = proto.index_feedback.get(p1).copied().unwrap_or(0);
                    let tag = fb_to_ta_tag(fb);
                    if let Some(ta_tag) = tag {
                        if let Some(existing) = ta_candidates.iter_mut().find(|c| c.reg == obj) {
                            if existing.ta_tag != ta_tag {
                                ta_rejected |= reg_bit(obj);
                            }
                        } else if obj < 64 && (non_boxed_64 & reg_bit(obj)) != 0 {
                            ta_candidates.push(HoistedTypedArray {
                                reg: obj,
                                ta_tag,
                                has_store: false,
                                bce_exclusive_iv: false,
                            });
                        }
                    } else {
                        ta_other_use |= reg_bit(obj);
                    }
                }
                OpCode::SetIndex { obj, key, val } => {
                    ta_other_use |= reg_bit(key) | reg_bit(val);
                    let fb = proto.index_feedback.get(p1).copied().unwrap_or(0);
                    let tag = fb_to_ta_tag(fb);
                    if let Some(ta_tag) = tag {
                        if let Some(existing) = ta_candidates.iter_mut().find(|c| c.reg == obj) {
                            if existing.ta_tag != ta_tag {
                                ta_rejected |= reg_bit(obj);
                            } else {
                                existing.has_store = true;
                            }
                        } else if obj < 64 && (non_boxed_64 & reg_bit(obj)) != 0 {
                            ta_candidates.push(HoistedTypedArray {
                                reg: obj,
                                ta_tag,
                                has_store: true,
                                bce_exclusive_iv: false,
                            });
                        }
                    } else {
                        ta_other_use |= reg_bit(obj);
                    }
                }
                OpCode::Nop
                | OpCode::Jump { .. }
                | OpCode::LoopBack { .. }
                | OpCode::PrepareIndexKey { .. } => {}
                other => {
                    if let Some(dst) = op_simple_def(other) {
                        ta_written |= reg_bit(dst);
                    }
                    // Conservatively mark any non-GetIndex/SetIndex operands as other uses.
                    match other {
                        OpCode::IncLocal { dst } => ta_other_use |= reg_bit(dst),
                        OpCode::LoadSmi { dst, .. } | OpCode::LoadConst { dst, .. } => {
                            ta_other_use |= reg_bit(dst);
                        }
                        OpCode::BitAnd { dst, a, b }
                        | OpCode::BitOr { dst, a, b }
                        | OpCode::BitXor { dst, a, b }
                        | OpCode::Shl { dst, a, b }
                        | OpCode::Shr { dst, a, b }
                        | OpCode::UShr { dst, a, b }
                        | OpCode::Add { dst, a, b }
                        | OpCode::AddInt { dst, a, b }
                        | OpCode::Sub { dst, a, b }
                        | OpCode::Mul { dst, a, b }
                        | OpCode::Div { dst, a, b }
                        | OpCode::Mod { dst, a, b }
                        | OpCode::LessInt { dst, a, b }
                        | OpCode::Lt { dst, a, b }
                        | OpCode::LtEq { dst, a, b }
                        | OpCode::Gt { dst, a, b }
                        | OpCode::GtEq { dst, a, b }
                        | OpCode::StrictEq { dst, a, b }
                        | OpCode::StrictNe { dst, a, b }
                        | OpCode::EqEq { dst, a, b }
                        | OpCode::BangEq { dst, a, b } => {
                            ta_other_use |= reg_bit(dst) | reg_bit(a) | reg_bit(b);
                        }
                        OpCode::BitNot { dst, src }
                        | OpCode::Neg { dst, src }
                        | OpCode::Pos { dst, src }
                        | OpCode::Move { dst, src }
                        | OpCode::Not { dst, src }
                        | OpCode::Typeof { dst, src }
                        | OpCode::GetPropIc { dst, obj: src, .. } => {
                            ta_other_use |= reg_bit(dst) | reg_bit(src);
                        }
                        OpCode::SetPropIc { obj, val, .. }
                        | OpCode::DefineOwnPropIc { obj, val, .. } => {
                            ta_other_use |= reg_bit(obj) | reg_bit(val);
                        }
                        OpCode::JumpIfFalse { cond, .. } | OpCode::JumpIfTrue { cond, .. } => {
                            ta_other_use |= reg_bit(cond);
                        }
                        OpCode::JumpIfNullish { val, .. } | OpCode::JumpIfUndef { val, .. } => {
                            ta_other_use |= reg_bit(val);
                        }
                        OpCode::GetGlobal { dst, .. } => {
                            ta_other_use |= reg_bit(dst);
                        }
                        OpCode::CallMethod {
                            dst,
                            this_reg,
                            callee,
                            base,
                            argc,
                            ..
                        } => {
                            ta_written |= reg_bit(dst);
                            ta_other_use |= reg_bit(dst) | reg_bit(this_reg) | reg_bit(callee);
                            for i in 0..argc {
                                ta_other_use |= reg_bit(base + i);
                            }
                        }
                        OpCode::Return { src }
                        | OpCode::SetGlobal { src, .. }
                        | OpCode::StoreCtx { src, .. }
                        | OpCode::StoreCtxChecked { src, .. } => {
                            ta_other_use |= reg_bit(src);
                        }
                        _ => {
                            ta_rejected = u64::MAX;
                        }
                    }
                }
            }
            p1 += 1;
        }
        let mut hoisted_tas: Vec<HoistedTypedArray> = Vec::new();
        for c in ta_candidates {
            let bit = reg_bit(c.reg);
            if (ta_rejected & bit) != 0
                || (ta_written & bit) != 0
                || (ta_other_use & bit) != 0
                || (live_header & bit) == 0
            {
                continue;
            }
            if hoisted_tas.len() >= MAX_HOISTED_TAS {
                break;
            }
            hoisted_tas.push(c);
        }

        let mut writes_i32: u64 = 0;
        let mut writes_u32: u64 = 0;
        let mut writes_f64: u64 = 0;
        let mut writes_other: u64 = 0;
        let mut reads_i32_ctx: u64 = 0;
        let mut reads_u32_ctx: u64 = 0;
        let mut reads_f64_ctx: u64 = 0;
        let mut reads_other_ctx: u64 = 0;
        let mut loop_moves: Vec<(u16, u16)> = Vec::new();

        let mut pc = header;
        while pc <= back_pc {
            if let Some(fusion) = wrapping_i32_ops.get(pc).copied().flatten()
                && fusion.end_pc <= back_pc + 1
            {
                if fusion.unsigned {
                    writes_u32 |= reg_bit(fusion.dst);
                } else {
                    writes_i32 |= reg_bit(fusion.dst);
                }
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
                OpCode::DecLocal { dst } => {
                    writes_i32 |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(dst);
                }
                OpCode::ToNumeric { dst, src } => {
                    writes_i32 |= reg_bit(dst);
                    reads_i32_ctx |= reg_bit(src);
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
                    writes_u32 |= reg_bit(dst);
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
                    if let Some(Constant::Number(n)) = proto.constants.get(idx as usize) {
                        if u32_const_value(*n).is_some() {
                            writes_u32 |= reg_bit(dst);
                        } else {
                            writes_f64 |= reg_bit(dst);
                        }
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
                OpCode::Move { dst, src } => {
                    loop_moves.push((dst, src));
                }
                OpCode::Not { dst, src }
                | OpCode::Typeof { dst, src }
                | OpCode::GetPropIc { dst, obj: src, .. } => {
                    writes_other |= reg_bit(dst);
                    reads_other_ctx |= reg_bit(src);
                }
                OpCode::GetIndex { dst, obj, key } => {
                    if let Some(hta) = hoisted_tas.iter().find(|h| h.reg == obj) {
                        match hta.ta_tag {
                            FAST_META_TA_F32 | FAST_META_TA_F64 => {
                                writes_f64 |= reg_bit(dst);
                                reads_i32_ctx |= reg_bit(key);
                            }
                            FAST_META_TA_I32 | FAST_META_TA_U8 => {
                                writes_i32 |= reg_bit(dst);
                                reads_i32_ctx |= reg_bit(key);
                            }
                            FAST_META_TA_U32 => {
                                writes_u32 |= reg_bit(dst);
                                reads_i32_ctx |= reg_bit(key);
                            }
                            _ => {
                                writes_other |= reg_bit(dst);
                                reads_other_ctx |= reg_bit(obj) | reg_bit(key);
                            }
                        }
                    } else {
                        writes_other |= reg_bit(dst);
                        reads_other_ctx |= reg_bit(obj) | reg_bit(key);
                    }
                }
                OpCode::PrepareIndexKey { obj, key } => {
                    if hoisted_tas.iter().any(|h| h.reg == obj) {
                        reads_i32_ctx |= reg_bit(key);
                    } else {
                        writes_other |= reg_bit(key);
                        reads_other_ctx |= reg_bit(obj) | reg_bit(key);
                    }
                }
                OpCode::SetPropIc { obj, val, .. } | OpCode::DefineOwnPropIc { obj, val, .. } => {
                    reads_other_ctx |= reg_bit(obj) | reg_bit(val);
                }
                OpCode::DefineOwnIndex { obj, key, val } => {
                    reads_other_ctx |= reg_bit(obj) | reg_bit(key) | reg_bit(val);
                }
                OpCode::SetIndex { obj, key, val } => {
                    if let Some(hta) = hoisted_tas.iter().find(|h| h.reg == obj) {
                        match hta.ta_tag {
                            FAST_META_TA_F32 | FAST_META_TA_F64 => {
                                reads_i32_ctx |= reg_bit(key);
                                reads_f64_ctx |= reg_bit(val);
                            }
                            FAST_META_TA_I32 | FAST_META_TA_U8 | FAST_META_TA_U32 => {
                                reads_i32_ctx |= reg_bit(key) | reg_bit(val);
                            }
                            _ => {
                                reads_other_ctx |= reg_bit(obj) | reg_bit(key) | reg_bit(val);
                            }
                        }
                    } else {
                        reads_other_ctx |= reg_bit(obj) | reg_bit(key) | reg_bit(val);
                    }
                }
                OpCode::GetGlobal { dst, .. } => {
                    writes_other |= reg_bit(dst);
                }
                op @ OpCode::CallMethod {
                    dst,
                    this_reg,
                    callee,
                    base,
                    argc,
                    ..
                } => {
                    if let Some(id) = pure_math_call_builtin(op, proto) {
                        reads_other_ctx |= reg_bit(this_reg) | reg_bit(callee);
                        match id {
                            BuiltinId::MathSqrt
                            | BuiltinId::MathSin
                            | BuiltinId::MathCos
                            | BuiltinId::MathMin
                            | BuiltinId::MathMax
                            | BuiltinId::MathAbs
                            | BuiltinId::MathFloor => {
                                writes_f64 |= reg_bit(dst);
                                for i in 0..argc {
                                    reads_f64_ctx |= reg_bit(base + i);
                                }
                            }
                            BuiltinId::MathImul => {
                                writes_i32 |= reg_bit(dst);
                                for i in 0..argc {
                                    reads_other_ctx |= reg_bit(base + i);
                                }
                            }
                            _ => {
                                writes_other |= reg_bit(dst);
                                for i in 0..argc {
                                    reads_other_ctx |= reg_bit(base + i);
                                }
                            }
                        }
                    } else {
                        writes_other |= reg_bit(dst);
                    }
                }
                OpCode::Return { src }
                | OpCode::SetGlobal { src, .. }
                | OpCode::StoreCtx { src, .. }
                | OpCode::StoreCtxChecked { src, .. } => {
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

        if !loop_moves.is_empty() {
            let max_iters = loop_moves.len().min(8);
            for _ in 0..max_iters {
                let mut changed = false;
                let writes_all = writes_i32 | writes_u32 | writes_f64 | writes_other;
                for &(dst, src) in &loop_moves {
                    let dbit = reg_bit(dst);
                    let sbit = reg_bit(src);
                    if dbit == 0 || sbit == 0 {
                        continue;
                    }
                    let src_pure_f64 = ((writes_f64 & sbit) != 0
                        && ((writes_i32 | writes_u32 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_f64_ctx & sbit) != 0
                            && ((reads_i32_ctx | reads_u32_ctx | reads_other_ctx) & sbit) == 0);
                    let src_pure_u32 = ((writes_u32 & sbit) != 0
                        && ((writes_i32 | writes_f64 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_u32_ctx & sbit) != 0
                            && ((reads_i32_ctx | reads_f64_ctx | reads_other_ctx) & sbit) == 0);
                    let src_pure_i32 = ((writes_i32 & sbit) != 0
                        && ((writes_u32 | writes_f64 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_i32_ctx & sbit) != 0
                            && ((reads_u32_ctx | reads_f64_ctx | reads_other_ctx) & sbit) == 0);
                    if src_pure_f64 {
                        if (writes_f64 & dbit) == 0 || (reads_f64_ctx & sbit) == 0 {
                            writes_f64 |= dbit;
                            reads_f64_ctx |= sbit;
                            changed = true;
                        }
                    } else if src_pure_u32 {
                        if (writes_u32 & dbit) == 0 || (reads_u32_ctx & sbit) == 0 {
                            writes_u32 |= dbit;
                            reads_u32_ctx |= sbit;
                            changed = true;
                        }
                    } else if src_pure_i32
                        && ((writes_i32 & dbit) == 0 || (reads_i32_ctx & sbit) == 0)
                    {
                        writes_i32 |= dbit;
                        reads_i32_ctx |= sbit;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for _ in 0..max_iters {
                let mut changed = false;
                let writes_all = writes_i32 | writes_u32 | writes_f64 | writes_other;
                for &(dst, src) in &loop_moves {
                    let dbit = reg_bit(dst);
                    let sbit = reg_bit(src);
                    let src_pure_f64 = ((writes_f64 & sbit) != 0
                        && ((writes_i32 | writes_u32 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_f64_ctx & sbit) != 0
                            && ((reads_i32_ctx | reads_u32_ctx | reads_other_ctx) & sbit) == 0);
                    let src_pure_u32 = ((writes_u32 & sbit) != 0
                        && ((writes_i32 | writes_f64 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_u32_ctx & sbit) != 0
                            && ((reads_i32_ctx | reads_f64_ctx | reads_other_ctx) & sbit) == 0);
                    let src_pure_i32 = ((writes_i32 & sbit) != 0
                        && ((writes_u32 | writes_f64 | writes_other) & sbit) == 0)
                        || ((writes_all & sbit) == 0
                            && (reads_i32_ctx & sbit) != 0
                            && ((reads_u32_ctx | reads_f64_ctx | reads_other_ctx) & sbit) == 0);
                    let conflict = (((writes_i32 & writes_f64)
                        | (writes_u32 & writes_f64)
                        | (writes_i32 & writes_u32))
                        & dbit)
                        != 0
                        || (writes_other & (dbit | sbit)) != 0;
                    if (!src_pure_f64 && !src_pure_u32 && !src_pure_i32) || conflict {
                        let prev_w = writes_other;
                        let prev_r = reads_other_ctx;
                        writes_other |= dbit;
                        reads_other_ctx |= sbit;
                        if writes_other != prev_w || reads_other_ctx != prev_r {
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        // `+` with a string operand yields a string. Unboxing its destination
        // would deopt on the first iteration.
        writes_other |= string_valued_regs(proto, header, back_pc);

        let writes_all = writes_i32 | writes_u32 | writes_f64 | writes_other;

        let modified_i32_mask =
            writes_i32 & !writes_u32 & !writes_f64 & !writes_other & non_boxed_64;
        let modified_u32_mask =
            writes_u32 & !writes_i32 & !writes_f64 & !writes_other & non_boxed_64;
        let modified_f64_mask =
            writes_f64 & !writes_i32 & !writes_u32 & !writes_other & non_boxed_64;

        // Registers marked live at `header` (e.g. by a conservative `EndFinally`
        // handler edge in a `for-of` loop) that have no definition before
        // `header` still hold `TAG_UNDEFINED` on loop entry. Guarding them at
        // the preheader would always deopt.
        let mut defined_before_header: u64 = if proto.param_count >= 64 {
            u64::MAX
        } else {
            (1u64 << proto.param_count) - 1
        };
        let mut u32_const_before_header: u64 = 0;
        for &op in &code[..header] {
            if let OpCode::LoadConst { dst, idx } = op
                && let Some(Constant::Number(n)) = proto.constants.get(idx as usize)
                && u32_const_value(*n).is_some()
            {
                u32_const_before_header |= reg_bit(dst);
                defined_before_header |= reg_bit(dst);
                continue;
            }
            if let Some(d) = op_simple_def(op).or(match op {
                OpCode::Call { dst, .. }
                | OpCode::CallMethod { dst, .. }
                | OpCode::SuperCall { dst, .. }
                | OpCode::SuperCallSpread { dst, .. }
                | OpCode::SuperCallForward { dst }
                | OpCode::ConcatN { dst, .. } => Some(dst),
                _ => None,
            }) {
                u32_const_before_header &= !reg_bit(d);
                defined_before_header |= reg_bit(d);
            }
        }
        let undef_live_at_header = live_header & !defined_before_header;

        let inv_u32 = (!writes_all)
            & (reads_u32_ctx | (reads_i32_ctx & u32_const_before_header))
            & !reads_f64_ctx
            & !reads_other_ctx
            & non_boxed_64
            & live_header;
        let inv_i32 = (!writes_all)
            & reads_i32_ctx
            & !inv_u32
            & !reads_f64_ctx
            & !reads_other_ctx
            & non_boxed_64
            & live_header;
        let inv_f64 = (!writes_all)
            & reads_f64_ctx
            & !reads_i32_ctx
            & !reads_u32_ctx
            & !reads_other_ctx
            & non_boxed_64
            & live_header;

        // Disjoint invariant.
        let i32_mask = (modified_i32_mask | inv_i32)
            & !(modified_u32_mask | inv_u32)
            & !(modified_f64_mask | inv_f64)
            & !undef_live_at_header;
        let u32_mask = (modified_u32_mask | inv_u32)
            & !i32_mask
            & !(modified_f64_mask | inv_f64)
            & !undef_live_at_header;
        let f64_mask =
            (modified_f64_mask | inv_f64) & !i32_mask & !u32_mask & !undef_live_at_header;
        let modified_i32_mask = modified_i32_mask & i32_mask;
        let modified_u32_mask = modified_u32_mask & u32_mask;
        let modified_f64_mask = modified_f64_mask & f64_mask;

        if modified_i32_mask == 0 && modified_u32_mask == 0 && modified_f64_mask == 0 {
            continue;
        }

        let guard_i32_mask = i32_mask & live_header;
        let guard_u32_mask = u32_mask & live_header;
        let guard_f64_mask = f64_mask & live_header;
        let no_overflow_inc_mask = compute_no_overflow_inc_mask(
            code,
            proto,
            header,
            back_pc,
            i32_mask,
            modified_i32_mask,
            writes_all,
            &wrapping_i32_ops,
        );

        let bce_iv = if header < back_pc {
            match (code[header], code[header + 1]) {
                (
                    OpCode::Lt {
                        dst: cmp,
                        a: idx_reg,
                        b: bound_reg,
                    }
                    | OpCode::LessInt {
                        dst: cmp,
                        a: idx_reg,
                        b: bound_reg,
                    },
                    OpCode::JumpIfFalse {
                        cond,
                        target: exit_pc,
                    },
                ) if cond == cmp
                    && (exit_pc as usize) > back_pc
                    && idx_reg < 64
                    && bound_reg < 64
                    && (i32_mask & reg_bit(idx_reg)) != 0
                    && (no_overflow_inc_mask & reg_bit(idx_reg)) != 0
                    && (writes_all & reg_bit(bound_reg)) == 0
                    && !is_boxed(boxed_mask, bound_reg) =>
                {
                    let mut idx_only_inc = true;
                    let mut bce_pc = header;
                    while bce_pc <= back_pc {
                        if let Some(fusion) = wrapping_i32_ops.get(bce_pc).copied().flatten()
                            && fusion.end_pc <= back_pc + 1
                        {
                            if fusion.dst == idx_reg {
                                idx_only_inc = false;
                                break;
                            }
                            bce_pc = fusion.end_pc;
                            continue;
                        }
                        match code[bce_pc] {
                            OpCode::IncLocal { dst } if dst == idx_reg => {}
                            other => {
                                if op_simple_def(other) == Some(idx_reg)
                                    || matches!(
                                        other,
                                        OpCode::CallMethod { dst, .. } if dst == idx_reg
                                    )
                                {
                                    idx_only_inc = false;
                                    break;
                                }
                            }
                        }
                        bce_pc += 1;
                    }
                    if idx_only_inc {
                        Some((idx_reg, bound_reg))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };

        if let Some((idx_reg, _)) = bce_iv {
            for hta in &mut hoisted_tas {
                let mut exclusive = true;
                let mut seen_inc = false;
                let mut seen_access = false;
                for &op in &code[header..=back_pc] {
                    match op {
                        OpCode::IncLocal { dst } if dst == idx_reg => {
                            seen_inc = true;
                        }
                        OpCode::GetIndex { obj, key, .. } | OpCode::SetIndex { obj, key, .. }
                            if obj == hta.reg =>
                        {
                            if key != idx_reg || seen_inc {
                                exclusive = false;
                                break;
                            }
                            seen_access = true;
                        }
                        _ => {}
                    }
                }
                hta.bce_exclusive_iv = exclusive && seen_access;
            }
        }

        any_i32_mask |= i32_mask;
        any_u32_mask |= u32_mask;
        any_f64_mask |= f64_mask;
        typed_loops.push(TypedLoop {
            header,
            back_pc,
            i32_mask,
            modified_i32_mask,
            u32_mask,
            modified_u32_mask,
            f64_mask,
            modified_f64_mask,
            guard_i32_mask,
            guard_u32_mask,
            guard_f64_mask,
            no_overflow_inc_mask,
            bce_iv,
            hoisted_tas,
        });
    }

    JitIrAnalysis {
        wrapping_i32_ops,
        typed_loops,
        any_i32_mask,
        any_u32_mask,
        any_f64_mask,
        virtual_allocs,
        object_literal_inits,
    }
}

/// Registers that receive a statically known string inside `header..=back_pc`.
fn string_valued_regs(proto: &FunctionProto, header: usize, back_pc: usize) -> u64 {
    let Some(body) = proto.code.get(header..=back_pc) else {
        return 0;
    };
    let mut strings = 0u64;
    loop {
        let before = strings;
        for &op in body {
            match op {
                OpCode::LoadConst { dst, idx }
                    if matches!(proto.constants.get(idx as usize), Some(Constant::String(_))) =>
                {
                    strings |= reg_bit(dst);
                }
                OpCode::Typeof { dst, .. }
                | OpCode::ToString { dst, .. }
                | OpCode::ConcatN { dst, .. } => {
                    strings |= reg_bit(dst);
                }
                OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b }
                    if strings & (reg_bit(a) | reg_bit(b)) != 0 =>
                {
                    strings |= reg_bit(dst);
                }
                OpCode::Move { dst, src } if strings & reg_bit(src) != 0 => {
                    strings |= reg_bit(dst);
                }
                _ => {}
            }
        }
        if strings == before {
            return strings;
        }
    }
}

/// Returns `true` for pure, non-throwing ops allowed between `NewObject` and its
/// consecutive `SetPropIc` literal initializers when they do not read or write `dst`.
#[inline]
fn pure_literal_init_op_regs(op: OpCode) -> Option<(Option<u16>, [Option<u16>; 2])> {
    match op {
        OpCode::LoadConst { dst: d, .. }
        | OpCode::LoadSmi { dst: d, .. }
        | OpCode::LoadBool { dst: d, .. }
        | OpCode::LoadUndef { dst: d }
        | OpCode::LoadNull { dst: d } => Some((Some(d), [None, None])),
        OpCode::Move { dst: d, src: s }
        | OpCode::Neg { dst: d, src: s }
        | OpCode::BitNot { dst: d, src: s }
        | OpCode::Not { dst: d, src: s } => Some((Some(d), [Some(s), None])),
        OpCode::Add { dst: d, a, b }
        | OpCode::Sub { dst: d, a, b }
        | OpCode::Mul { dst: d, a, b }
        | OpCode::Div { dst: d, a, b }
        | OpCode::Mod { dst: d, a, b }
        | OpCode::BitAnd { dst: d, a, b }
        | OpCode::BitOr { dst: d, a, b }
        | OpCode::BitXor { dst: d, a, b }
        | OpCode::Shl { dst: d, a, b }
        | OpCode::Shr { dst: d, a, b }
        | OpCode::UShr { dst: d, a, b } => Some((Some(d), [Some(a), Some(b)])),
        _ => None,
    }
}

/// Detects escaping `NewObject { dst }` followed in the same basic block by 1..=`MAX_FUSED_LITERAL_SLOTS`
/// consecutive `SetPropIc` ops whose IC transition entries chain cleanly from `ShapeId::ROOT`.
fn find_object_literal_inits(
    proto: &FunctionProto,
    boxed_mask: &[bool],
    jump_targets: &HashSet<usize>,
    virtual_allocs: &VirtualAllocPlan,
) -> ObjectLiteralInitPlan {
    let code = &proto.code;
    let n = code.len();
    let mut plan = ObjectLiteralInitPlan {
        action_at: vec![None; n],
        deopt_rewind_pc: vec![None; n],
        has_any: false,
    };
    if proto.reg_count > 64 {
        return plan;
    }

    let mut new_pc = 0usize;
    while new_pc < n {
        let OpCode::NewObject { dst } = code[new_pc] else {
            new_pc += 1;
            continue;
        };
        if (dst as usize) >= 64
            || is_boxed(boxed_mask, dst)
            || virtual_allocs
                .alloc_at
                .get(new_pc)
                .copied()
                .flatten()
                .is_some()
        {
            new_pc += 1;
            continue;
        }

        let mut cur_shape = crate::shape::ShapeId::ROOT;
        let mut captures: Vec<(usize, u8, u16)> = Vec::new(); // (pc, slot_idx, val_reg)
        let mut read_mask: u64 = 0;
        let mut safe_to_rewind = true;
        let mut scan_pc = new_pc + 1;

        while scan_pc < n && captures.len() < MAX_FUSED_LITERAL_SLOTS {
            if jump_targets.contains(&scan_pc) {
                break;
            }
            let op = code[scan_pc];
            if let OpCode::SetPropIc {
                obj, val, ic_idx, ..
            }
            | OpCode::DefineOwnPropIc {
                obj, val, ic_idx, ..
            } = op
            {
                if obj != dst || val == dst {
                    break;
                }
                let Some(tr) = proto
                    .ic_slot(ic_idx as usize)
                    .and_then(|ic| ic.transition_entry())
                else {
                    break;
                };
                if tr.old_shape != cur_shape || tr.slot != captures.len() as u32 {
                    break;
                }
                read_mask |= reg_bit(val);
                captures.push((scan_pc, captures.len() as u8, val));
                cur_shape = tr.new_shape;
                scan_pc += 1;
                continue;
            }
            let Some((dst_opt, src_regs)) = pure_literal_init_op_regs(op) else {
                break;
            };
            if dst_opt.is_some_and(|d| d >= 64 || d == dst)
                || src_regs.into_iter().flatten().any(|r| r >= 64 || r == dst)
            {
                break;
            }
            for src in src_regs.into_iter().flatten() {
                read_mask |= reg_bit(src);
            }
            // Reject if dst was read by this op (self-mutation) or any earlier op in the window.
            if let Some(d) = dst_opt
                && (read_mask & reg_bit(d)) != 0
            {
                safe_to_rewind = false;
            }
            scan_pc += 1;
        }

        if !captures.is_empty() && cur_shape != crate::shape::ShapeId::ROOT && safe_to_rewind {
            let count = captures.len() as u8;
            let last_pc = captures[captures.len() - 1].0;
            plan.action_at[new_pc] = Some(ObjectLiteralInitAction::SkipNewObject);
            for &(cap_pc, slot_idx, val_reg) in &captures[..captures.len() - 1] {
                plan.action_at[cap_pc] =
                    Some(ObjectLiteralInitAction::CaptureSlot { slot_idx, val_reg });
            }
            let (final_pc, final_slot, final_val) = captures[captures.len() - 1];
            plan.action_at[final_pc] = Some(ObjectLiteralInitAction::EmitFinal {
                slot_idx: final_slot,
                val_reg: final_val,
                dst,
                final_shape: cur_shape.0,
                count,
                new_pc: new_pc as u32,
            });
            for slot in &mut plan.deopt_rewind_pc[new_pc..=last_pc] {
                *slot = Some(new_pc as u32);
            }
            plan.has_any = true;
            new_pc = last_pc + 1;
            continue;
        }

        new_pc += 1;
    }

    plan
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]
mod tests {
    use super::*;

    fn make_proto(reg_count: u16, code: Vec<OpCode>, constants: Vec<Constant>) -> FunctionProto {
        let mut proto = FunctionProto::default();
        proto.reg_count = reg_count;
        proto.code = std::sync::Arc::new(code);
        proto.constants = std::sync::Arc::new(constants);
        proto
    }

    #[test]
    fn cross_block_diamond_virtual_alloc_and_deopt_rewind() {
        let constants = vec![
            Constant::String(std::sync::Arc::from("x")),
            Constant::String(std::sync::Arc::from("y")),
        ];
        let code = vec![
            OpCode::LoadSmi { dst: 0, val: 10 }, // 0
            OpCode::LoadSmi { dst: 1, val: 20 }, // 1
            OpCode::LoadSmi { dst: 2, val: 1 },  // 2
            OpCode::NewObject { dst: 3 },        // 3: alloc_pc
            OpCode::SetPropIc {
                obj: 3,
                name_idx: 0,
                val: 0,
                ic_idx: 0,
            }, // 4: dom write x
            OpCode::SetPropIc {
                obj: 3,
                name_idx: 1,
                val: 1,
                ic_idx: 1,
            }, // 5: dom write y
            OpCode::JumpIfFalse { cond: 2, target: 9 }, // 6
            OpCode::SetPropIc {
                obj: 3,
                name_idx: 0,
                val: 1,
                ic_idx: 2,
            }, // 7: then write x
            OpCode::Jump { target: 10 },         // 8
            OpCode::SetPropIc {
                obj: 3,
                name_idx: 0,
                val: 0,
                ic_idx: 3,
            }, // 9: else write x
            OpCode::GetPropIc {
                dst: 4,
                obj: 3,
                name_idx: 0,
                ic_idx: 4,
            }, // 10: merge read x
            OpCode::GetPropIc {
                dst: 5,
                obj: 3,
                name_idx: 1,
                ic_idx: 5,
            }, // 11: merge read y
            OpCode::Add { dst: 6, a: 4, b: 5 },  // 12
            OpCode::Return { src: 6 },           // 13
        ];
        let proto = make_proto(7, code, constants);
        let mut live_at = vec![0u64; proto.code.len() + 1];
        // r3 (virtual obj) live from 4..=11
        for slot in &mut live_at[4..=11] {
            *slot |= reg_bit(3);
        }
        let boxed = vec![false; 7];
        let analysis = analyze(&proto, &live_at, &boxed, None, true);
        let plan = &analysis.virtual_allocs;
        assert_eq!(plan.allocs.len(), 1);
        assert_eq!(plan.alloc_at[3], Some(0));
        assert!(plan.access_at[4].is_some());
        assert!(plan.access_at[5].is_some());
        assert!(plan.access_at[7].is_some());
        assert!(plan.access_at[9].is_some());
        assert!(plan.access_at[10].is_some());
        assert!(plan.access_at[11].is_some());
        for (pc, &rewind) in plan.deopt_rewind_pc.iter().enumerate().take(12).skip(3) {
            assert_eq!(rewind, Some(3), "pc={pc}");
        }
    }

    #[test]
    fn cross_block_diamond_rejects_back_edge_and_non_dominating_read() {
        let constants = vec![
            Constant::String(std::sync::Arc::from("x")),
            Constant::String(std::sync::Arc::from("y")),
        ];
        // Case 1: property "x" only assigned inside branches, not dominating path.
        let non_dom_code = vec![
            OpCode::LoadSmi { dst: 0, val: 1 },
            OpCode::LoadSmi { dst: 1, val: 2 },
            OpCode::NewObject { dst: 2 }, // 2
            OpCode::JumpIfFalse { cond: 0, target: 6 },
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 1,
                ic_idx: 0,
            },
            OpCode::Jump { target: 7 },
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 0,
                ic_idx: 1,
            },
            OpCode::GetPropIc {
                dst: 3,
                obj: 2,
                name_idx: 0,
                ic_idx: 2,
            },
            OpCode::Return { src: 3 },
        ];
        let proto1 = make_proto(4, non_dom_code, constants.clone());
        let mut live1 = vec![0u64; proto1.code.len() + 1];
        for slot in &mut live1[3..=7] {
            *slot |= reg_bit(2);
        }
        let a1 = analyze(&proto1, &live1, &[false; 4], None, true);
        assert!(a1.virtual_allocs.allocs.is_empty());

        // Case 2: back-edge targeting inside the diamond region.
        let back_edge_code = vec![
            OpCode::LoadSmi { dst: 0, val: 1 },
            OpCode::LoadSmi { dst: 1, val: 2 },
            OpCode::NewObject { dst: 2 }, // 2
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 1,
                ic_idx: 0,
            },
            OpCode::JumpIfFalse { cond: 0, target: 7 }, // 4
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 0,
                ic_idx: 1,
            },
            OpCode::LoopBack { target: 4 }, // 6: backward edge into (2..=7]
            OpCode::GetPropIc {
                dst: 3,
                obj: 2,
                name_idx: 0,
                ic_idx: 2,
            },
            OpCode::Return { src: 3 },
        ];
        let proto2 = make_proto(4, back_edge_code, constants);
        let mut live2 = vec![0u64; proto2.code.len() + 1];
        for slot in &mut live2[3..=7] {
            *slot |= reg_bit(2);
        }
        let a2 = analyze(&proto2, &live2, &[false; 4], None, true);
        assert!(a2.virtual_allocs.allocs.is_empty());

        // Case 3: Move creating a new alias inside a diamond branch must be rejected.
        let branch_alias_code = vec![
            OpCode::LoadSmi { dst: 0, val: 1 },
            OpCode::LoadSmi { dst: 1, val: 2 },
            OpCode::NewObject { dst: 2 }, // 2
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 1,
                ic_idx: 0,
            }, // 3
            OpCode::JumpIfFalse { cond: 0, target: 6 }, // 4
            OpCode::Move { dst: 3, src: 2 }, // 5: alias inside branch
            OpCode::GetPropIc {
                dst: 4,
                obj: 2,
                name_idx: 0,
                ic_idx: 1,
            }, // 6
            OpCode::Return { src: 4 },
        ];
        let proto3 = make_proto(
            5,
            branch_alias_code,
            vec![Constant::String(std::sync::Arc::from("x"))],
        );
        let mut live3 = vec![0u64; proto3.code.len() + 1];
        for slot in &mut live3[3..=6] {
            *slot |= reg_bit(2);
        }
        // Alias r3 escapes past the branch merge at pc=6.
        live3[6] |= reg_bit(3);
        let a3 = analyze(&proto3, &live3, &[false; 5], None, true);
        assert!(a3.virtual_allocs.allocs.is_empty());

        // Case 4: Nested branch extending max_branch_target while branch_aliases is live
        // at the extended join point must be rejected.
        let nested_branch_code = vec![
            OpCode::LoadSmi { dst: 0, val: 1 },
            OpCode::LoadSmi { dst: 1, val: 2 },
            OpCode::NewObject { dst: 2 }, // 2
            OpCode::SetPropIc {
                obj: 2,
                name_idx: 0,
                val: 1,
                ic_idx: 0,
            }, // 3
            OpCode::JumpIfFalse { cond: 0, target: 7 }, // 4: sets max_branch_target=7
            OpCode::Move { dst: 3, src: 2 }, // 5: alias inside branch (dead at 7)
            OpCode::JumpIfFalse { cond: 1, target: 8 }, // 6: extends max_branch_target to 8
            OpCode::GetPropIc {
                dst: 4,
                obj: 2,
                name_idx: 0,
                ic_idx: 1,
            }, // 7
            OpCode::Return { src: 4 },    // 8: r3 live here
        ];
        let proto4 = make_proto(
            5,
            nested_branch_code,
            vec![Constant::String(std::sync::Arc::from("x"))],
        );
        let mut live4 = vec![0u64; proto4.code.len() + 1];
        for slot in &mut live4[3..=7] {
            *slot |= reg_bit(2);
        }
        // Alias r3 is dead at initial max_branch_target=7, but live at extended target=8.
        live4[8] |= reg_bit(3);
        let a4 = analyze(&proto4, &live4, &[false; 5], None, true);
        assert!(a4.virtual_allocs.allocs.is_empty());
    }
}
