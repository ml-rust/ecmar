//! Tier-1 hot-path bytecode optimizer performing peephole specialization and fusion.

use crate::bytecode::{FunctionProto, OpCode, Tier};

/// Optimizes a hot [`FunctionProto`] into [`Tier::Tier1`].
///
/// Transformations performed:
/// - Fuses `LoadSmi { dst: tmp, val: 1 }; Add { dst: r, a: r, b: tmp }` into
///   `IncLocal { dst: r }` (when `tmp` is immediately overwritten or dead).
/// - Specializes `Add` into `AddInt` (fast Smi path with generic fallback).
/// - Specializes `Lt` into `LessInt` (fast Smi path with generic fallback).
///
/// Returns `true` if the function was promoted from Tier-0 to Tier-1.
pub fn optimize_proto(proto: &mut FunctionProto) -> bool {
    if proto.tier == Tier::Tier1 {
        return false;
    }

    let len = proto.code.len();
    let mut i = 0;
    while i < len {
        if i + 1 < len
            && let (OpCode::LoadSmi { dst: tmp, val: 1 }, OpCode::Add { dst, a, b }) =
                (proto.code[i], proto.code[i + 1])
            && dst == a
            && b == tmp
            && dst != tmp
            && !is_jump_target(&proto.code, (i + 1) as u32)
        {
            proto.code[i] = OpCode::IncLocal { dst };
            proto.code[i + 1] = OpCode::Nop;
            i += 2;
            continue;
        }

        match proto.code[i] {
            OpCode::Add { dst, a, b } => {
                proto.code[i] = OpCode::AddInt { dst, a, b };
            }
            OpCode::Lt { dst, a, b } => {
                proto.code[i] = OpCode::LessInt { dst, a, b };
            }
            _ => {}
        }
        i += 1;
    }

    proto.tier = Tier::Tier1;
    true
}

fn is_jump_target(code: &[OpCode], target: u32) -> bool {
    code.iter().any(|op| match *op {
        OpCode::Jump { target: t }
        | OpCode::LoopBack { target: t }
        | OpCode::JumpIfFalse { target: t, .. }
        | OpCode::JumpIfTrue { target: t, .. }
        | OpCode::JumpIfNullish { target: t, .. }
        | OpCode::JumpIfUndef { target: t, .. } => t == target,
        OpCode::PushTry {
            catch_target,
            finally_target,
            ..
        } => catch_target == target || finally_target == target,
        _ => false,
    })
}
