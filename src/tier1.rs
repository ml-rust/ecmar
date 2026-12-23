//! Tier-1 hot-path bytecode optimizer performing peephole specialization and fusion.

use crate::bytecode::{FunctionProto, OpCode, Tier};

/// Optimizes a hot [`FunctionProto`] into [`Tier::Tier1`].
///
/// Transformations performed:
/// - Fuses `LoadSmi { dst: tmp, val: 1 }; Add { dst: r, a: r, b: tmp }` into
///   `IncLocal { dst: r }` when `tmp` is neither captured by a closure (listed
///   in `captured_locals`) nor observable after the fused pair.
/// - Specializes `Add` into `AddInt` (fast Smi path with generic fallback).
/// - Specializes `Lt` into `LessInt` (fast Smi path with generic fallback).
///
/// Returns `true` if the function was promoted from Tier-0 to Tier-1.
pub fn optimize_proto(proto: &mut FunctionProto, captured_locals: &[u16]) -> bool {
    if proto.tier == Tier::Tier1 {
        return false;
    }

    let code = std::sync::Arc::make_mut(&mut proto.code);
    let len = code.len();
    let is_target = compute_jump_targets(code);
    let has_try = code.iter().any(|op| matches!(op, OpCode::PushTry { .. }));
    let mut i = 0;
    while i < len {
        if i + 1 < len
            && let (OpCode::LoadSmi { dst: tmp, val: 1 }, OpCode::Add { dst, a, b }) =
                (code[i], code[i + 1])
            && dst == a
            && b == tmp
            && dst != tmp
            && !is_target[i + 1]
            && !captured_locals.contains(&tmp)
            && is_reg_dead_after(code, i + 2, tmp, has_try)
        {
            code[i] = OpCode::IncLocal { dst };
            code[i + 1] = OpCode::Nop;
            i += 2;
            continue;
        }

        match code[i] {
            OpCode::Add { dst, a, b } => {
                code[i] = OpCode::AddInt { dst, a, b };
            }
            OpCode::Lt { dst, a, b } => {
                code[i] = OpCode::LessInt { dst, a, b };
            }
            _ => {}
        }
        i += 1;
    }

    proto.tier = Tier::Tier1;
    true
}

fn compute_jump_targets(code: &[OpCode]) -> Vec<bool> {
    let mut targets = vec![false; code.len()];
    for op in code {
        match *op {
            OpCode::Jump { target }
            | OpCode::LoopBack { target }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                if let Some(slot) = targets.get_mut(target as usize) {
                    *slot = true;
                }
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if let Some(slot) = targets.get_mut(catch_target as usize) {
                    *slot = true;
                }
                if let Some(slot) = targets.get_mut(finally_target as usize) {
                    *slot = true;
                }
            }
            _ => {}
        }
    }
    targets
}

fn is_reg_dead_after(code: &[OpCode], start_pc: usize, reg: u16, has_try: bool) -> bool {
    const MAX_STEPS: usize = 32;
    let mut pc = start_pc;
    for _ in 0..MAX_STEPS {
        let Some(op) = code.get(pc) else {
            return false;
        };
        match *op {
            OpCode::LoadConst { dst, .. }
            | OpCode::LoadSmi { dst, .. }
            | OpCode::LoadUndef { dst }
            | OpCode::LoadNull { dst }
            | OpCode::LoadBool { dst, .. }
            | OpCode::LoadThis { dst }
            | OpCode::LoadNewTarget { dst } => {
                if dst == reg {
                    return true;
                }
                pc += 1;
            }
            OpCode::Move { dst, src } | OpCode::Not { dst, src } | OpCode::Typeof { dst, src } => {
                if src == reg {
                    return false;
                }
                if dst == reg {
                    return true;
                }
                pc += 1;
            }
            OpCode::Neg { dst, src } | OpCode::Pos { dst, src } | OpCode::BitNot { dst, src }
                if !has_try =>
            {
                if src == reg {
                    return false;
                }
                if dst == reg {
                    return true;
                }
                pc += 1;
            }
            OpCode::Add { dst, a, b }
            | OpCode::AddInt { dst, a, b }
            | OpCode::Sub { dst, a, b }
            | OpCode::Mul { dst, a, b }
            | OpCode::Div { dst, a, b }
            | OpCode::Mod { dst, a, b }
            | OpCode::Pow { dst, a, b }
            | OpCode::BitAnd { dst, a, b }
            | OpCode::BitOr { dst, a, b }
            | OpCode::BitXor { dst, a, b }
            | OpCode::Shl { dst, a, b }
            | OpCode::Shr { dst, a, b }
            | OpCode::UShr { dst, a, b }
            | OpCode::EqEq { dst, a, b }
            | OpCode::BangEq { dst, a, b }
            | OpCode::StrictEq { dst, a, b }
            | OpCode::StrictNe { dst, a, b }
            | OpCode::Lt { dst, a, b }
            | OpCode::LessInt { dst, a, b }
            | OpCode::LtEq { dst, a, b }
            | OpCode::Gt { dst, a, b }
            | OpCode::GtEq { dst, a, b }
                if !has_try =>
            {
                if a == reg || b == reg {
                    return false;
                }
                if dst == reg {
                    return true;
                }
                pc += 1;
            }
            OpCode::IncLocal { dst } if !has_try => {
                if dst == reg {
                    return false;
                }
                pc += 1;
            }
            OpCode::Nop => {
                pc += 1;
            }
            OpCode::Jump { target } | OpCode::LoopBack { target } => {
                pc = target as usize;
            }
            OpCode::Return { src } => {
                return src != reg;
            }
            _ => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_proto(code: Vec<OpCode>) -> FunctionProto {
        FunctionProto {
            name: None,
            param_count: 0,
            has_rest: false,
            reg_count: 4,
            is_async: false,
            is_generator: false,
            is_arrow: false,
            observes_lexical_this: false,
            is_strict: false,
            is_class_ctor: false,
            arguments_reg: None,
            code: std::sync::Arc::new(code),
            constants: std::sync::Arc::new(Vec::new()),
            const_keys: std::sync::Arc::from(Vec::new()),
            ics: Vec::new(),
            live_proto_ics: Box::new([]),
            call_ics: Vec::new(),
            template_sites: Vec::new(),
            tier: Tier::Tier0,
            hotness: 0,
            ic_epoch: 0,
            index_feedback: Vec::new(),
            has_loop: false,
            lazy_body: None,
            eval_allow_super_property: false,
            eval_allow_super_call: false,
            eval_allow_new_target: false,
            eval_in_class_field_init: false,
            eval_param_names: Vec::new(),
            eval_class_env: None,
        }
    }

    #[test]
    fn inc_local_not_fused_when_tmp_read_later() {
        let mut proto = make_proto(vec![
            OpCode::LoadSmi { dst: 1, val: 1 },
            OpCode::Add { dst: 0, a: 0, b: 1 },
            OpCode::Return { src: 1 },
        ]);
        assert!(optimize_proto(&mut proto, &[]));
        assert_eq!(proto.code[0], OpCode::LoadSmi { dst: 1, val: 1 });
        assert_eq!(proto.code[1], OpCode::AddInt { dst: 0, a: 0, b: 1 });
    }

    #[test]
    fn inc_local_not_fused_when_tmp_captured() {
        let mut proto = make_proto(vec![
            OpCode::LoadSmi { dst: 1, val: 1 },
            OpCode::Add { dst: 0, a: 0, b: 1 },
            OpCode::LoadSmi { dst: 1, val: 0 },
            OpCode::Return { src: 0 },
        ]);
        assert!(optimize_proto(&mut proto, &[1]));
        assert_eq!(proto.code[0], OpCode::LoadSmi { dst: 1, val: 1 });
        assert_eq!(proto.code[1], OpCode::AddInt { dst: 0, a: 0, b: 1 });
    }

    #[test]
    fn inc_local_fused_when_tmp_overwritten_before_read() {
        let mut proto = make_proto(vec![
            OpCode::LoadSmi { dst: 1, val: 1 },
            OpCode::Add { dst: 0, a: 0, b: 1 },
            OpCode::LoadSmi { dst: 1, val: 0 },
            OpCode::Return { src: 0 },
        ]);
        assert!(optimize_proto(&mut proto, &[]));
        assert_eq!(proto.code[0], OpCode::IncLocal { dst: 0 });
        assert_eq!(proto.code[1], OpCode::Nop);
    }

    #[test]
    fn inc_local_fused_when_tmp_dead_before_return() {
        let mut proto = make_proto(vec![
            OpCode::LoadSmi { dst: 1, val: 1 },
            OpCode::Add { dst: 0, a: 0, b: 1 },
            OpCode::Return { src: 0 },
        ]);
        assert!(optimize_proto(&mut proto, &[]));
        assert_eq!(proto.code[0], OpCode::IncLocal { dst: 0 });
        assert_eq!(proto.code[1], OpCode::Nop);
    }

    #[test]
    fn inc_local_fused_across_loop_back_edge() {
        let mut proto = make_proto(vec![
            OpCode::Lt { dst: 1, a: 0, b: 2 },
            OpCode::JumpIfFalse { cond: 1, target: 5 },
            OpCode::LoadSmi { dst: 1, val: 1 },
            OpCode::Add { dst: 0, a: 0, b: 1 },
            OpCode::LoopBack { target: 0 },
            OpCode::Return { src: 0 },
        ]);
        assert!(optimize_proto(&mut proto, &[]));
        assert_eq!(proto.code[0], OpCode::LessInt { dst: 1, a: 0, b: 2 });
        assert_eq!(proto.code[2], OpCode::IncLocal { dst: 0 });
        assert_eq!(proto.code[3], OpCode::Nop);
    }
}
