//! Pass 1: Register bytecode → typed SSA [`OptGraph`].
//!
//! Lowers register bytecode into the typed SSA [`OptGraph`] IR. Functions whose
//! optimized graph retains general-form operations in loops (or too many outside
//! loops) are declined by the quality gate so the baseline/legacy compiler handles
//! them.

use std::collections::{HashMap, HashSet};

use crate::bytecode::{
    CALL_FLAG_HAS_ARGUMENTS, CALL_FLAG_HAS_TRY_OR_WITH, CALL_FLAG_UNESCAPED_ARGS,
    CALL_FLAG_USES_NEW_TARGET, CALL_FLAG_USES_SUPER_CALL, Constant, FunctionProto, OpCode,
};
use crate::ic::{BuiltinId, CallTarget, IcEntry, IcSlot, IcState};
use crate::jit::cranelift::ProtoView;
use crate::value::HeapKind;

/// Maximum number of polymorphic property IC arms emitted inline in `opt`.
const MAX_OPT_POLY_ARMS: usize = 8;

/// Returns the interned string atom id if `name_idx` is a string key usable in the mega cache.
fn mega_prop_atom(proto: &FunctionProto, name_idx: u16) -> Option<u32> {
    if let Some(Some(crate::atom::PropertyKey::String(atom))) =
        proto.const_keys.get(name_idx as usize)
        && atom.0 < u32::MAX
    {
        return Some(atom.0);
    }
    None
}

/// Returns the single monomorphic own-data `(shape, slot)` entry (inline or overflow)
/// if `ic_idx` holds no proto, setter, or transition entries.
fn mono_own_inline_entry(proto: &FunctionProto, ic_idx: u16) -> Option<IcEntry> {
    let slot = proto.ic_slot(ic_idx as usize)?;
    match slot {
        IcSlot::MonoOwn(entry) => Some(*entry),
        IcSlot::Full(ic) => {
            if ic.state() == IcState::Monomorphic
                && ic.entries().len() == 1
                && ic.proto_count() == 0
                && ic.setter_count() == 0
                && ic.transition_count() == 0
            {
                Some(ic.entries()[0])
            } else {
                None
            }
        }
        IcSlot::Empty => None,
    }
}

/// Collects up to [`MAX_OPT_POLY_ARMS`] own (inline/overflow) and 1-hop prototype data entries.
fn collect_poly_get_entries(
    proto: &FunctionProto,
    ic_idx: u16,
    validity_cells: &mut Vec<crate::vm::ValidityCellGuard>,
) -> Vec<super::PropGetEntry> {
    let Some(slot) = proto.ic_slot(ic_idx as usize) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match slot {
        IcSlot::Empty => {}
        IcSlot::MonoOwn(entry) => {
            out.push(super::PropGetEntry::Own {
                shape: entry.shape.0,
                slot: entry.slot,
            });
        }
        IcSlot::Full(ic) => {
            if ic.state() == IcState::Megamorphic {
                return Vec::new();
            }
            for entry in ic.entries() {
                if out.len() >= MAX_OPT_POLY_ARMS {
                    break;
                }
                out.push(super::PropGetEntry::Own {
                    shape: entry.shape.0,
                    slot: entry.slot,
                });
            }
            for p_slot in &ic.proto_entries()[..ic.proto_count()] {
                if out.len() >= MAX_OPT_POLY_ARMS {
                    break;
                }
                if let Some(p) = p_slot.as_ref()
                    && p.receiver_kind == HeapKind::Function
                    && p.proto_shape.is_none()
                    && p.holder_handle.kind() == HeapKind::Function
                    && p.getter.is_none()
                    && p.is_cell_valid()
                {
                    out.push(super::PropGetEntry::Own {
                        shape: p.receiver_shape.0,
                        slot: p.holder_slot,
                    });
                } else if let Some(p) = p_slot.as_ref()
                    && matches!(
                        p.receiver_kind,
                        HeapKind::Object | HeapKind::Map | HeapKind::Set
                    )
                    && p.getter.is_none()
                    && p.is_cell_valid()
                {
                    if p.holder_handle.index() == 0 {
                        out.push(super::PropGetEntry::Missing {
                            shape: p.receiver_shape.0,
                            expected_proto_idx: p.expected_proto.map_or(0, |h| h.index()),
                        });
                    } else if let Some(expected_proto) = p.expected_proto
                        && expected_proto == p.holder_handle
                        && let Some(proto_shape) = p.proto_shape
                    {
                        out.push(super::PropGetEntry::Proto1Hop {
                            shape: p.receiver_shape.0,
                            holder_idx: p.holder_handle.index(),
                            proto_shape: proto_shape.0,
                            slot: p.holder_slot,
                        });
                    } else if let Some(guard) = p.cell.as_ref() {
                        validity_cells.push(guard.clone());
                        out.push(super::PropGetEntry::ProtoChain {
                            shape: p.receiver_shape.0,
                            expected_proto_idx: p.expected_proto.map_or(0, |h| h.index()),
                            holder_idx: p.holder_handle.index(),
                            slot: p.holder_slot,
                            proto_shape: p.proto_shape.map(|s| s.0),
                            validity_cell_ptr: guard.version_ptr() as usize,
                            expected_version: guard.version,
                        });
                    }
                }
            }
        }
    }
    out
}

/// Collects up to [`MAX_OPT_POLY_ARMS`] monomorphic/polymorphic `(shape, slot)` entries
/// for `GetPrivate` / `SetPrivate`.
fn collect_poly_private_entries(proto: &FunctionProto, ic_idx: u16) -> Vec<(u32, u32)> {
    let Some(slot) = proto.ic_slot(ic_idx as usize) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match slot {
        IcSlot::Empty => {}
        IcSlot::MonoOwn(e) => {
            if e.slot != u32::MAX {
                out.push((e.shape.0, e.slot));
            }
        }
        IcSlot::Full(ic) => {
            if ic.state() == IcState::Megamorphic || ic.proto_count() != 0 || ic.setter_count() != 0
            {
                return Vec::new();
            }
            for entry in ic.entries() {
                if out.len() >= MAX_OPT_POLY_ARMS {
                    break;
                }
                if entry.slot != u32::MAX {
                    out.push((entry.shape.0, entry.slot));
                }
            }
        }
    }
    out
}

/// Collects up to [`MAX_OPT_POLY_ARMS`] writable own (inline/overflow) entries for `SetPropIc`.
fn collect_poly_set_entries(proto: &FunctionProto, ic_idx: u16) -> Vec<super::PropSetEntry> {
    let Some(slot) = proto.ic_slot(ic_idx as usize) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    match slot {
        IcSlot::Empty => {}
        IcSlot::MonoOwn(entry) => {
            out.push(super::PropSetEntry {
                shape: entry.shape.0,
                slot: entry.slot,
            });
        }
        IcSlot::Full(ic) => {
            if ic.state() == IcState::Megamorphic || ic.setter_count() > 0 {
                return Vec::new();
            }
            for entry in ic.entries() {
                if out.len() >= MAX_OPT_POLY_ARMS {
                    break;
                }
                out.push(super::PropSetEntry {
                    shape: entry.shape.0,
                    slot: entry.slot,
                });
            }
        }
    }
    out
}

/// Collects up to [`MAX_OPT_POLY_ARMS`] valid shape-transition entries for `SetPropIc` / `DefineOwnPropIc`.
fn collect_poly_set_transitions(
    proto: &FunctionProto,
    ic_idx: u16,
    validity_cells: &mut Vec<crate::vm::ValidityCellGuard>,
    record_cells: bool,
) -> Vec<super::PropTransitionEntry> {
    let Some(ic) = proto.ic_slot(ic_idx as usize).and_then(IcSlot::as_full) else {
        return Vec::new();
    };
    if ic.state() == IcState::Megamorphic || ic.setter_count() > 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for t_slot in &ic.transition_entries()[..ic.transition_count()] {
        if out.len() >= MAX_OPT_POLY_ARMS {
            break;
        }
        let Some(t) = t_slot.as_ref() else {
            continue;
        };
        if !t.is_cell_valid() || !t.old_shape.is_plain() || !t.new_shape.is_plain() {
            continue;
        }
        let (validity_cell_ptr, expected_version) =
            if record_cells && let Some(guard) = t.cell.as_ref() {
                validity_cells.push(guard.clone());
                (guard.version_ptr() as usize, guard.version)
            } else {
                (0, 0)
            };
        out.push(super::PropTransitionEntry {
            old_shape: t.old_shape.0,
            new_shape: t.new_shape.0,
            slot: t.slot,
            expected_proto_idx: t.proto.map_or(0, |h| h.index()),
            validity_cell_ptr,
            expected_version,
        });
    }
    out
}

/// Returns a cached shape-transition entry (null or ordinary prototype).
fn mono_proto_transition(
    proto: &FunctionProto,
    ic_idx: u16,
) -> Option<(u32, u32, u32, u32, Option<crate::vm::ValidityCellGuard>)> {
    let ic = proto.ic_slot(ic_idx as usize)?.as_full()?;
    if ic.setter_count() == 0 && ic.transition_count() == 1 {
        let t = ic.transition_entry()?;
        if t.is_cell_valid() {
            let expected_proto_idx = t.proto.map_or(0, |h| h.index());
            return Some((
                t.old_shape.0,
                t.new_shape.0,
                t.slot,
                expected_proto_idx,
                t.cell.clone(),
            ));
        }
    }
    None
}

/// Returns `true` if `name_idx` refers to the constant string `"call"`.
#[inline]
fn is_call_prop_name(proto: &FunctionProto, name_idx: u16) -> bool {
    matches!(
        proto.constants.get(name_idx as usize),
        Some(Constant::String(s)) if s.as_ref() == "call"
    )
}

/// Detects `obj.hasOwnProperty(key)` (`1`), `hasOwnProperty.call(obj, key)` (`2`),
/// `str.trim()` (`3`), or `arr.indexOf(x[, from])` (`4`) by scanning back for the
/// `GetPropIc` defining `callee`, matching `cranelift.rs`.
fn detect_has_own_prop_kind(proto: &FunctionProto, pc: u32, callee: u16, argc: u16) -> u8 {
    if argc > 2 {
        return 0;
    }
    let look_start = (pc as usize).saturating_sub(8);
    let prev_prop_name =
        proto.code[look_start..pc as usize]
            .iter()
            .rev()
            .find_map(|op| match *op {
                OpCode::GetPropIc {
                    dst: prop_dst,
                    name_idx,
                    ..
                } if prop_dst == callee => match proto.constants.get(name_idx as usize) {
                    Some(Constant::String(s)) => Some(s.as_ref()),
                    _ => None,
                },
                _ => None,
            });
    if argc == 1 && prev_prop_name == Some("hasOwnProperty") {
        1
    } else if argc == 2 && prev_prop_name == Some("call") {
        2
    } else if argc == 0 && prev_prop_name == Some("trim") {
        3
    } else if matches!(argc, 1 | 2) && prev_prop_name == Some("indexOf") {
        4
    } else if argc == 1 && prev_prop_name == Some("get") {
        5
    } else {
        0
    }
}

/// Returns `true` if `GetPropIc` should use sequence `.length` (`Array`/`TypedArray`).
fn is_seq_length_get(proto: &FunctionProto, name_idx: u16, ic_idx: u16) -> bool {
    let is_len = matches!(
        proto.constants.get(name_idx as usize),
        Some(Constant::String(s)) if s.as_ref() == "length"
    );
    if !is_len {
        return false;
    }
    match proto.ic_slot(ic_idx as usize) {
        None | Some(IcSlot::Empty) => true,
        Some(IcSlot::Full(ic)) => {
            ic.entries().is_empty()
                && ic.setter_count() == 0
                && ic.transition_count() == 0
                && ic.proto_count() > 0
        }
        Some(IcSlot::MonoOwn(_)) => false,
    }
}

/// Maximum inlining nesting depth inside `opt::build`.
const MAX_INLINE_DEPTH: usize = 3;

/// Maximum bytecode length of an inlineable callee.
const MAX_INLINE_CALLEE_LEN: usize = 80;
const MAX_INLINE_MULTIBLOCK_LEN: usize = 48;

/// Array higher-order method kind recognized for callback-inlining loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrayCbKind {
    ForEach,
    Reduce,
    Map,
    Filter,
    Some,
    Every,
    Find,
    FindIndex,
}

impl ArrayCbKind {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "forEach" => Some(Self::ForEach),
            "reduce" => Some(Self::Reduce),
            "map" => Some(Self::Map),
            "filter" => Some(Self::Filter),
            "some" => Some(Self::Some),
            "every" => Some(Self::Every),
            "find" => Some(Self::Find),
            "findIndex" => Some(Self::FindIndex),
            _ => None,
        }
    }

    fn builtin_id(self) -> BuiltinId {
        match self {
            Self::ForEach => BuiltinId::ArrayForEach,
            Self::Reduce => BuiltinId::ArrayReduce,
            Self::Map => BuiltinId::ArrayMap,
            Self::Filter => BuiltinId::ArrayFilter,
            Self::Some => BuiltinId::ArraySome,
            Self::Every => BuiltinId::ArrayEvery,
            Self::Find => BuiltinId::ArrayFind,
            Self::FindIndex => BuiltinId::ArrayFindIndex,
        }
    }
}

/// Matched `arr.<method>(cb[, init])` pattern for callback inlining.
#[derive(Debug, Clone, Copy)]
struct ArrayCbSite {
    kind: ArrayCbKind,
    fn_pc: u32,
    fn_reg: u16,
    fn_name_idx: u16,
    fn_ic_idx: u16,
    arr_reg: u16,
    cb_pc: u32,
    cb_reg: u16,
    cb_proto_id: u32,
    call_pc: u32,
    dst_reg: u16,
    init_reg: Option<u16>,
    /// True when the callback `MakeClosure` has no captures and no intervening
    /// side-effecting/branching ops before `call_pc`, so it can be skipped when
    /// the callback is inlined (with pre-loop deopts resuming at `min(cb_pc, fn_pc)`).
    can_skip_closure: bool,
    /// True when `fn_reg` is only used by `call_pc` and the span from `fn_pc` to
    /// `call_pc` is pure, so `GetPropIc` at `fn_pc` is skipped and replaced by
    /// `Op::CheckArrayProtoMethod` inside `emit_array_cb_loop`.
    can_skip_fn: bool,
}

fn proto_has_inline_ctx_ops(proto: &FunctionProto) -> bool {
    proto.code.iter().any(|op| {
        matches!(
            op,
            OpCode::LoadCtx { .. }
                | OpCode::LoadCtxChecked { .. }
                | OpCode::StoreCtx { .. }
                | OpCode::StoreCtxChecked { .. }
        )
    })
}

fn span_pure_for_cb_skip(
    code: &[OpCode],
    start: usize,
    end: usize,
    fn_pc: usize,
    cb_pc: usize,
) -> bool {
    (start..end).all(|k| {
        k == fn_pc
            || k == cb_pc
            || matches!(
                code[k],
                OpCode::Nop
                    | OpCode::Move { .. }
                    | OpCode::LoadSmi { .. }
                    | OpCode::LoadConst { .. }
                    | OpCode::LoadNull { .. }
                    | OpCode::LoadUndef { .. }
                    | OpCode::LoadBool { .. }
                    | OpCode::LoadThis { .. }
            )
    })
}

/// Matched simple dense-array `for (const x of arr) { ... }` loop.
#[derive(Debug, Clone, Copy)]
struct SimpleForOf {
    get_iter_pc: u32,
    arr_reg: u16,
    loop_start: u32,
    body_start: u32,
    update_pc: u32,
    val_reg: u16,
    normal_exit_pc: u32,
}

fn proto_basic_eligible(proto: &FunctionProto) -> bool {
    if proto.is_generator
        || proto.is_async
        || proto.has_rest
        || proto.arguments_reg.is_some()
        || proto.reg_count > MAX_OPT_REGS
        || proto.code.is_empty()
    {
        return false;
    }
    let unsupported_flags = CALL_FLAG_HAS_ARGUMENTS
        | CALL_FLAG_UNESCAPED_ARGS
        | CALL_FLAG_USES_NEW_TARGET
        | CALL_FLAG_USES_SUPER_CALL;
    (proto.call_flags & unsupported_flags) == 0
}

fn supports_inline_callee<'a>(
    proto: &FunctionProto,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> bool {
    if depth > MAX_INLINE_DEPTH
        || proto.code.len() > MAX_INLINE_CALLEE_LEN
        || !proto_basic_eligible(proto)
        || (proto.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) != 0
    {
        return false;
    }
    let len = proto.code.len();
    let mut has_control_flow = false;
    let mut has_store_ctx = false;
    let mut has_return = false;
    let mut i = 0;
    while i < len {
        if let Some(end_pc) = match_private_brand_check(proto, i) {
            has_control_flow = true;
            i = end_pc;
            continue;
        }
        let op = &proto.code[i];
        let is_last = i + 1 == len;
        match op {
            OpCode::Return { .. } => {
                has_return = true;
                if !is_last {
                    has_control_flow = true;
                }
            }
            OpCode::Jump { target }
            | OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                // Only strictly forward branches (no loops).
                let t = *target as usize;
                if t <= i || t >= len {
                    return false;
                }
                has_control_flow = true;
            }
            OpCode::LoopBack { .. }
            | OpCode::PushTry { .. }
            | OpCode::PopTry
            | OpCode::Throw { .. }
            | OpCode::EndFinally { .. }
            | OpCode::GetIterator { .. }
            | OpCode::IteratorNext { .. }
            | OpCode::PushContext { .. }
            | OpCode::PopContext
            | OpCode::CopyContext
            | OpCode::MakeClosure { .. } => return false,
            _ => {
                if matches!(op, OpCode::StoreCtx { .. }) {
                    has_store_ctx = true;
                }
                if !op_supported_in_inline_callee(proto, op, depth, lookup_callee) {
                    return false;
                }
            }
        }
        i += 1;
    }
    if has_control_flow && (len > MAX_INLINE_MULTIBLOCK_LEN || has_store_ctx) {
        return false;
    }
    has_return && matches!(proto.code.last(), Some(OpCode::Return { .. }))
}

/// Matches the non-derived instance private brand check sequence emitted by
/// `emit_check_private_brand`:
/// `GetPrivate(\0brand_i_...)`, `LoadCtx`, `StrictEq`, `JumpIfTrue(i+5)`, `ThrowTypeError`.
///
/// When the `GetPrivate` IC is populated, the shape guard on `obj` uniquely identifies the
/// class evaluation for non-derived classes, so the callee's closure-env `LoadCtx` is skipped.
fn match_private_brand_check(proto: &FunctionProto, i: usize) -> Option<usize> {
    let code = &proto.code;
    if i + 4 >= code.len() {
        return None;
    }
    let OpCode::GetPrivate {
        dst: obj_brand,
        name_idx,
        ic_idx,
        ..
    } = code[i]
    else {
        return None;
    };
    let is_base_brand = matches!(
        proto.constants.get(name_idx as usize),
        Some(Constant::String(s)) if s.starts_with("\0brand_i_")
    );
    if !is_base_brand || collect_poly_private_entries(proto, ic_idx).is_empty() {
        return None;
    }
    let OpCode::LoadCtx { dst: cur_brand, .. } = code[i + 1] else {
        return None;
    };
    let OpCode::StrictEq { dst: eq_reg, a, b } = code[i + 2] else {
        return None;
    };
    if !((a == obj_brand && b == cur_brand) || (a == cur_brand && b == obj_brand)) {
        return None;
    }
    let OpCode::JumpIfTrue { cond, target } = code[i + 3] else {
        return None;
    };
    if cond != eq_reg || target as usize != i + 5 {
        return None;
    }
    if !matches!(code[i + 4], OpCode::ThrowTypeError { .. }) {
        return None;
    }
    Some(i + 5)
}

fn is_direct_native_builtin(builtin_id: BuiltinId, argc: u16, is_method: bool) -> bool {
    (is_method
        && matches!(
            (builtin_id, argc),
            (BuiltinId::MapGet, 1)
                | (BuiltinId::MapSet, 2)
                | (BuiltinId::MapHas, 1)
                | (BuiltinId::SetHas, 1)
                | (BuiltinId::SetAdd, 1)
                | (BuiltinId::ArrayJoin, 0 | 1)
                | (BuiltinId::ArraySlice, 0..=2)
                | (BuiltinId::StringIndexOf, 1)
                | (BuiltinId::StringToLowerCase, 0)
                | (BuiltinId::StringCharCodeAt, 1)
                | (BuiltinId::StringCharAt, 1)
                | (BuiltinId::StringSlice, 1 | 2)
                | (BuiltinId::StringSplit, 1)
                | (BuiltinId::RegExpTest, 1)
                | (BuiltinId::ObjectAssign, 2 | 3)
                | (BuiltinId::ObjectHasOwnProperty, 1)
        ))
        || matches!(
            (builtin_id, argc),
            (BuiltinId::ParseInt, 1 | 2)
                | (BuiltinId::ArrayIsArray, 1)
                | (BuiltinId::StringCtor, 1)
                | (BuiltinId::MathMin | BuiltinId::MathMax, 2)
        )
}

fn lookup_mono_js_callee<'a>(
    proto: &FunctionProto,
    call_ic_idx: u16,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(u32, ProtoView<'a>)> {
    if depth >= MAX_INLINE_DEPTH {
        return None;
    }
    let ic = proto.call_ics.get(call_ic_idx as usize)?;
    let CallTarget::JsProto { proto_id } = ic.target else {
        return None;
    };
    let view = lookup_callee(proto_id)?;
    if !view.proto.is_class_ctor && supports_inline_callee(view.proto, depth + 1, lookup_callee) {
        Some((proto_id, view))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
enum ForwardTargetLoad {
    Ctx {
        depth: u16,
        slot: u16,
        checked: bool,
    },
    Global {
        caller_name_idx: u16,
    },
    GlobalDirect(crate::jit::cranelift::GlobalIcSnapshot),
}

#[derive(Clone, Copy)]
struct SpreadForwardWrapper {
    target: ForwardTargetLoad,
    call_ic_idx: u16,
}

fn find_caller_const_string(
    wrapper: &FunctionProto,
    wrapper_name_idx: u16,
    caller: &FunctionProto,
) -> Option<u16> {
    let Some(Constant::String(name)) = wrapper.constants.get(wrapper_name_idx as usize) else {
        return None;
    };
    caller
        .constants
        .iter()
        .enumerate()
        .find_map(|(i, c)| match c {
            Constant::String(s) if s.as_ref() == name.as_ref() => u16::try_from(i).ok(),
            _ => None,
        })
}

/// Matches a simple rest-forwarding wrapper of the form `function sp(...r) { return fn(...r); }`.
fn match_spread_forward_wrapper(
    wrapper_view: &ProtoView<'_>,
    caller: &FunctionProto,
) -> Option<SpreadForwardWrapper> {
    let wrapper = wrapper_view.proto;
    if wrapper.is_generator
        || wrapper.is_async
        || wrapper.is_class_ctor
        || wrapper.arguments_reg.is_some()
        || wrapper.param_count != 0
        || wrapper.reg_count > MAX_OPT_REGS
        || wrapper.code.is_empty()
        || wrapper.code.len() > 12
    {
        return None;
    }
    let unsupported_flags = CALL_FLAG_HAS_ARGUMENTS
        | CALL_FLAG_USES_NEW_TARGET
        | CALL_FLAG_USES_SUPER_CALL
        | CALL_FLAG_HAS_TRY_OR_WITH;
    if (wrapper.call_flags & unsupported_flags) != 0 {
        return None;
    }
    let mut target: Option<(u16, ForwardTargetLoad)> = None;
    let mut undef_regs: Vec<u16> = Vec::new();
    let mut call_result: Option<(u16, u16)> = None; // (dst_reg, call_ic_idx)
    let mut returned = false;
    for op in wrapper.code.iter() {
        match *op {
            OpCode::Nop => {}
            OpCode::LoadUndef { dst } => {
                if !undef_regs.contains(&dst) {
                    undef_regs.push(dst);
                }
                if target.is_some_and(|(r, _)| r == dst) {
                    target = None;
                }
            }
            OpCode::LoadCtx { dst, depth, slot } if target.is_none() && call_result.is_none() => {
                undef_regs.retain(|&r| r != dst);
                target = Some((
                    dst,
                    ForwardTargetLoad::Ctx {
                        depth,
                        slot,
                        checked: false,
                    },
                ));
            }
            OpCode::LoadCtxChecked {
                dst, depth, slot, ..
            } if target.is_none() && call_result.is_none() => {
                undef_regs.retain(|&r| r != dst);
                target = Some((
                    dst,
                    ForwardTargetLoad::Ctx {
                        depth,
                        slot,
                        checked: true,
                    },
                ));
            }
            OpCode::GetGlobal { dst, name_idx } if target.is_none() && call_result.is_none() => {
                let load = if let Some(caller_name_idx) =
                    find_caller_const_string(wrapper, name_idx, caller)
                {
                    ForwardTargetLoad::Global { caller_name_idx }
                } else {
                    let snap = wrapper_view.global_ic(name_idx)?;
                    let is_lex = snap.lex_slot != u32::MAX;
                    let is_var = snap.var_struct_epoch != 0
                        && (snap.var_slot_idx != u32::MAX || snap.var_dict_idx != u32::MAX);
                    if !is_lex && !is_var {
                        return None;
                    }
                    ForwardTargetLoad::GlobalDirect(snap)
                };
                undef_regs.retain(|&r| r != dst);
                target = Some((dst, load));
            }
            OpCode::Move { dst, src } => {
                if let Some((ret_reg, ic_idx)) = call_result {
                    if src == ret_reg {
                        call_result = Some((dst, ic_idx));
                    } else {
                        return None;
                    }
                } else {
                    undef_regs.retain(|&r| r != dst);
                    if undef_regs.contains(&src) {
                        undef_regs.push(dst);
                    }
                    if let Some((treg, load)) = target {
                        if src == treg {
                            target = Some((dst, load));
                        } else if dst == treg {
                            target = None;
                        }
                    }
                }
            }
            OpCode::CallSpreadArgs {
                dst,
                callee,
                this_arg,
                call_ic_idx,
            } if call_result.is_none() => {
                let (treg, _) = target?;
                if callee != treg || !undef_regs.contains(&this_arg) {
                    return None;
                }
                call_result = Some((dst, call_ic_idx));
            }
            OpCode::Return { src: val } => {
                let (ret_reg, _) = call_result?;
                if val != ret_reg {
                    return None;
                }
                returned = true;
                break;
            }
            _ => return None,
        }
    }
    if !returned {
        return None;
    }
    let (_, load) = target?;
    let (_, call_ic_idx) = call_result?;
    Some(SpreadForwardWrapper {
        target: load,
        call_ic_idx,
    })
}

/// Attempts to inline a monomorphic `CallSpreadArgs` forwarding wrapper (`function sp(...r) { return fn(...r); }`).
///
/// Guards:
/// - `CheckCallee` on the wrapper closure.
/// - `CheckIterationIntact` so any mutation of `Array.prototype[Symbol.iterator]` deopts cleanly.
/// - If the forwarded target is also an inlineable monomorphic JS function, emits `CheckCallee` on
///   the target (rejecting `Proxy`, wrong proto, non-direct, wrong realm) and inlines it directly;
///   otherwise emits a regular `Op::Call` with `this = undefined`.
#[allow(clippy::too_many_arguments)]
fn try_inline_spread_forward_wrapper<'a>(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    caller_proto: &FunctionProto,
    call_ic_idx: u16,
    wrapper_v: ValId,
    args: &[ValId],
    cur_regs: &[ValId],
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(BlockId, ValId)> {
    if depth >= MAX_INLINE_DEPTH {
        return None;
    }
    let ic = caller_proto.call_ics.get(call_ic_idx as usize)?;
    let CallTarget::JsProto {
        proto_id: wrapper_pid,
    } = ic.target
    else {
        return None;
    };
    let wrapper_view = lookup_callee(wrapper_pid)?;
    let fwd = match_spread_forward_wrapper(&wrapper_view, caller_proto)?;

    let caller_frame = push_frame(graph, pc, cur_regs);
    let _ = emit_inst(
        graph,
        bb,
        pc,
        Op::CheckCallee {
            callee: wrapper_v,
            proto_id: wrapper_pid,
            frame: caller_frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    let _ = emit_inst(
        graph,
        bb,
        pc,
        Op::CheckIterationIntact {
            frame: caller_frame,
        },
        Repr::Bool,
        Facts::unknown(),
    );
    let target_v = match fwd.target {
        ForwardTargetLoad::Ctx {
            depth: ctx_depth,
            slot,
            checked,
        } => {
            let ctx_id = emit_inst(
                graph,
                bb,
                pc,
                Op::LoadFnCtx { func: wrapper_v },
                Repr::I32,
                Facts::int32(None),
            );
            emit_inst(
                graph,
                bb,
                pc,
                Op::LoadCtxFrom {
                    ctx_id,
                    depth: ctx_depth,
                    slot,
                    checked,
                    frame: caller_frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            )
        }
        ForwardTargetLoad::Global { caller_name_idx } => emit_inst(
            graph,
            bb,
            pc,
            Op::GetGlobal {
                name_idx: caller_name_idx,
                allow_missing_for_typeof: false,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        ),
        ForwardTargetLoad::GlobalDirect(snap) => emit_inst(
            graph,
            bb,
            pc,
            Op::GetGlobalDirect {
                lex_slot: snap.lex_slot,
                var_slot_idx: snap.var_slot_idx,
                var_struct_epoch: snap.var_struct_epoch,
                var_dict_idx: snap.var_dict_idx,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        ),
    };
    let fwd_this = emit_inst(graph, bb, pc, Op::ConstUndef, Repr::Boxed, Facts::undef());
    let caller_fs = graph.frames[caller_frame as usize].clone();

    if let Some((ad_pid, ad_view)) = lookup_mono_js_callee(
        wrapper_view.proto,
        fwd.call_ic_idx,
        depth + 1,
        lookup_callee,
    ) {
        let ad_saved_blocks = graph.blocks.len();
        let ad_saved_insts = graph.blocks[bb.idx()].insts.len();
        let ad_saved_frames = graph.frames.len();
        let ad_saved_next_val = graph.next_val;
        let _ = emit_inst(
            graph,
            bb,
            pc,
            Op::CheckCallee {
                callee: target_v,
                proto_id: ad_pid,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        );
        if let Some((ret_bb, ret_v)) = inline_straight_line_callee(
            graph,
            bb,
            pc,
            ad_pid,
            ad_view.proto,
            Some(target_v),
            fwd_this,
            args,
            Some(caller_fs),
            None,
            depth + 2,
            lookup_callee,
        ) {
            return Some((ret_bb, ret_v));
        }
        graph.blocks.truncate(ad_saved_blocks);
        graph.blocks[bb.idx()].insts.truncate(ad_saved_insts);
        graph.block_mut(bb).term = Terminator::Unreachable;
        graph.frames.truncate(ad_saved_frames);
        graph.next_val = ad_saved_next_val;
    }

    let expected_proto = match wrapper_view
        .proto
        .call_ics
        .get(fwd.call_ic_idx as usize)
        .map(|ic| ic.target)
    {
        Some(CallTarget::JsProto { proto_id }) => Some(proto_id),
        _ => None,
    };
    let ret_v = emit_inst(
        graph,
        bb,
        pc,
        Op::Call {
            callee: target_v,
            this_val: fwd_this,
            args: args.to_vec().into_boxed_slice(),
            call_ic_idx: None,
            expected_proto,
            has_own_prop_kind: 0,
            pc,
            frame: caller_frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    Some((bb, ret_v))
}

/// Matches a simple `apply`-forwarding wrapper of the form
/// `function ap() { return ad.apply(this, arguments); }`.
fn match_apply_forward_wrapper(
    wrapper_view: &ProtoView<'_>,
    caller: &FunctionProto,
) -> Option<SpreadForwardWrapper> {
    let wrapper = wrapper_view.proto;
    if wrapper.has_rest
        || wrapper.is_arrow
        || wrapper.is_generator
        || wrapper.is_async
        || wrapper.is_class_ctor
        || wrapper.param_count != 0
        || wrapper.reg_count > MAX_OPT_REGS
        || wrapper.code.is_empty()
        || wrapper.code.len() > 12
    {
        return None;
    }
    let unsupported_flags =
        CALL_FLAG_USES_NEW_TARGET | CALL_FLAG_USES_SUPER_CALL | CALL_FLAG_HAS_TRY_OR_WITH;
    if (wrapper.call_flags & unsupported_flags) != 0 {
        return None;
    }
    let mut target: Option<(u16, ForwardTargetLoad)> = None;
    let mut this_regs: Vec<u16> = Vec::new();
    let mut call_result: Option<(u16, u16)> = None; // (dst_reg, call_ic_idx)
    let mut returned = false;
    for op in wrapper.code.iter() {
        match *op {
            OpCode::Nop => {}
            OpCode::LoadThis { dst } if call_result.is_none() => {
                if !this_regs.contains(&dst) {
                    this_regs.push(dst);
                }
                if target.is_some_and(|(r, _)| r == dst) {
                    target = None;
                }
            }
            OpCode::LoadCtx { dst, depth, slot } if target.is_none() && call_result.is_none() => {
                this_regs.retain(|&r| r != dst);
                target = Some((
                    dst,
                    ForwardTargetLoad::Ctx {
                        depth,
                        slot,
                        checked: false,
                    },
                ));
            }
            OpCode::LoadCtxChecked {
                dst, depth, slot, ..
            } if target.is_none() && call_result.is_none() => {
                this_regs.retain(|&r| r != dst);
                target = Some((
                    dst,
                    ForwardTargetLoad::Ctx {
                        depth,
                        slot,
                        checked: true,
                    },
                ));
            }
            OpCode::GetGlobal { dst, name_idx } if target.is_none() && call_result.is_none() => {
                let load = if let Some(caller_name_idx) =
                    find_caller_const_string(wrapper, name_idx, caller)
                {
                    ForwardTargetLoad::Global { caller_name_idx }
                } else {
                    let snap = wrapper_view.global_ic(name_idx)?;
                    let is_lex = snap.lex_slot != u32::MAX;
                    let is_var = snap.var_struct_epoch != 0
                        && (snap.var_slot_idx != u32::MAX || snap.var_dict_idx != u32::MAX);
                    if !is_lex && !is_var {
                        return None;
                    }
                    ForwardTargetLoad::GlobalDirect(snap)
                };
                this_regs.retain(|&r| r != dst);
                target = Some((dst, load));
            }
            OpCode::Move { dst, src } => {
                if let Some((ret_reg, ic_idx)) = call_result {
                    if src == ret_reg {
                        call_result = Some((dst, ic_idx));
                    } else {
                        return None;
                    }
                } else {
                    this_regs.retain(|&r| r != dst);
                    if this_regs.contains(&src) {
                        this_regs.push(dst);
                    }
                    if let Some((treg, load)) = target {
                        if src == treg {
                            target = Some((dst, load));
                        } else if dst == treg {
                            target = None;
                        }
                    }
                }
            }
            OpCode::CallApplyArgs {
                dst,
                callee,
                this_arg,
                call_ic_idx,
            } if call_result.is_none() => {
                let (treg, _) = target?;
                if callee != treg || !this_regs.contains(&this_arg) {
                    return None;
                }
                call_result = Some((dst, call_ic_idx));
            }
            OpCode::Return { src: val } => {
                let (ret_reg, _) = call_result?;
                if val != ret_reg {
                    return None;
                }
                returned = true;
                break;
            }
            _ => return None,
        }
    }
    if !returned {
        return None;
    }
    let (_, load) = target?;
    let (_, call_ic_idx) = call_result?;
    Some(SpreadForwardWrapper {
        target: load,
        call_ic_idx,
    })
}

/// Attempts to inline a monomorphic `CallApplyArgs` forwarding wrapper
/// (`function ap() { return ad.apply(this, arguments); }`).
///
/// Guards:
/// - `CheckCallee` on the wrapper closure.
/// - `CheckFnApplyIntact` on the loaded target function so any override of
///   `Function.prototype.apply`, target `[[Prototype]]`, or own `.apply` deopts cleanly.
/// - If the forwarded target is also an inlineable monomorphic JS function, emits `CheckCallee` on
///   the target (rejecting `Proxy`, wrong proto, non-direct, wrong realm) and inlines it directly;
///   otherwise emits a regular `Op::Call` with `caller_this` (or `undefined` when `None`).
#[allow(clippy::too_many_arguments)]
fn try_inline_apply_forward_wrapper<'a>(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    caller_proto: &FunctionProto,
    call_ic_idx: u16,
    wrapper_v: ValId,
    caller_this: Option<ValId>,
    args: &[ValId],
    cur_regs: &[ValId],
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(BlockId, ValId)> {
    if depth >= MAX_INLINE_DEPTH {
        return None;
    }
    let ic = caller_proto.call_ics.get(call_ic_idx as usize)?;
    let CallTarget::JsProto {
        proto_id: wrapper_pid,
    } = ic.target
    else {
        return None;
    };
    let wrapper_view = lookup_callee(wrapper_pid)?;
    let fwd = match_apply_forward_wrapper(&wrapper_view, caller_proto)?;

    let caller_frame = push_frame(graph, pc, cur_regs);
    let _ = emit_inst(
        graph,
        bb,
        pc,
        Op::CheckCallee {
            callee: wrapper_v,
            proto_id: wrapper_pid,
            frame: caller_frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    let target_v = match fwd.target {
        ForwardTargetLoad::Ctx {
            depth: ctx_depth,
            slot,
            checked,
        } => {
            let ctx_id = emit_inst(
                graph,
                bb,
                pc,
                Op::LoadFnCtx { func: wrapper_v },
                Repr::I32,
                Facts::int32(None),
            );
            emit_inst(
                graph,
                bb,
                pc,
                Op::LoadCtxFrom {
                    ctx_id,
                    depth: ctx_depth,
                    slot,
                    checked,
                    frame: caller_frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            )
        }
        ForwardTargetLoad::Global { caller_name_idx } => emit_inst(
            graph,
            bb,
            pc,
            Op::GetGlobal {
                name_idx: caller_name_idx,
                allow_missing_for_typeof: false,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        ),
        ForwardTargetLoad::GlobalDirect(snap) => emit_inst(
            graph,
            bb,
            pc,
            Op::GetGlobalDirect {
                lex_slot: snap.lex_slot,
                var_slot_idx: snap.var_slot_idx,
                var_struct_epoch: snap.var_struct_epoch,
                var_dict_idx: snap.var_dict_idx,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        ),
    };
    let _ = emit_inst(
        graph,
        bb,
        pc,
        Op::CheckFnApplyIntact {
            callee: target_v,
            frame: caller_frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    let fwd_this = caller_this
        .unwrap_or_else(|| emit_inst(graph, bb, pc, Op::ConstUndef, Repr::Boxed, Facts::undef()));
    let caller_fs = graph.frames[caller_frame as usize].clone();

    if let Some((ad_pid, ad_view)) = lookup_mono_js_callee(
        wrapper_view.proto,
        fwd.call_ic_idx,
        depth + 1,
        lookup_callee,
    ) {
        let ad_saved_blocks = graph.blocks.len();
        let ad_saved_insts = graph.blocks[bb.idx()].insts.len();
        let ad_saved_frames = graph.frames.len();
        let ad_saved_next_val = graph.next_val;
        let _ = emit_inst(
            graph,
            bb,
            pc,
            Op::CheckCallee {
                callee: target_v,
                proto_id: ad_pid,
                frame: caller_frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        );
        if let Some((ret_bb, ret_v)) = inline_straight_line_callee(
            graph,
            bb,
            pc,
            ad_pid,
            ad_view.proto,
            Some(target_v),
            fwd_this,
            args,
            Some(caller_fs),
            None,
            depth + 2,
            lookup_callee,
        ) {
            return Some((ret_bb, ret_v));
        }
        graph.blocks.truncate(ad_saved_blocks);
        graph.blocks[bb.idx()].insts.truncate(ad_saved_insts);
        graph.block_mut(bb).term = Terminator::Unreachable;
        graph.frames.truncate(ad_saved_frames);
        graph.next_val = ad_saved_next_val;
    }

    let expected_proto = match wrapper_view
        .proto
        .call_ics
        .get(fwd.call_ic_idx as usize)
        .map(|ic| ic.target)
    {
        Some(CallTarget::JsProto { proto_id }) => Some(proto_id),
        _ => None,
    };
    let ret_v = emit_inst(
        graph,
        bb,
        pc,
        Op::Call {
            callee: target_v,
            this_val: fwd_this,
            args: args.to_vec().into_boxed_slice(),
            call_ic_idx: None,
            expected_proto,
            has_own_prop_kind: 0,
            pc,
            frame: caller_frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    Some((bb, ret_v))
}

#[derive(Clone, Copy)]
struct ArrayPushSite {
    fn_pc: u32,
    call_pc: u32,
    name_idx: u16,
    ic_idx: u16,
}

#[derive(Clone, Copy)]
struct CollectionMethodSite {
    fn_pc: u32,
    call_pc: u32,
    expected_kind: u8,
    holder_idx: u32,
    proto_shape: u32,
    holder_slot: u32,
    builtin_id: u8,
}

fn mono_collection_proto_entry(
    proto: &FunctionProto,
    ic_idx: u16,
    expected_kind: HeapKind,
) -> Option<(u32, u32, u32)> {
    let Some(IcSlot::Full(ic)) = proto.ic_slot(ic_idx as usize) else {
        return None;
    };
    if ic.state() == IcState::Megamorphic || !ic.entries().is_empty() || ic.proto_count() != 1 {
        return None;
    }
    let p = ic.proto_entries().first()?.as_ref()?;
    if p.receiver_kind != expected_kind
        || p.getter.is_some()
        || p.holder_handle.index() == 0
        || p.expected_proto.is_some_and(|ep| ep != p.holder_handle)
    {
        return None;
    }
    let proto_shape = p.proto_shape?;
    p.holder_slot
        .checked_mul(8)
        .and_then(|v| i32::try_from(v).ok())?;
    Some((p.holder_handle.index(), proto_shape.0, p.holder_slot))
}

fn match_collection_method_sites(
    proto: &FunctionProto,
    cb_sites: &[ArrayCbSite],
    push_sites: &[ArrayPushSite],
) -> Vec<CollectionMethodSite> {
    let mut sites = Vec::new();
    let code = &proto.code;
    for (i, &op) in code.iter().enumerate() {
        let OpCode::CallMethod {
            this_reg,
            callee,
            argc,
            call_ic_idx,
            ..
        } = op
        else {
            continue;
        };
        let (method_name, expected_kind, builtin_id) =
            match proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target) {
                Some(CallTarget::NativeBuiltin { id }) => match (id, argc) {
                    (BuiltinId::MapGet, 1) => ("get", HeapKind::Map, id.index() as u8),
                    (BuiltinId::MapSet, 2) => ("set", HeapKind::Map, id.index() as u8),
                    (BuiltinId::MapHas, 1) => ("has", HeapKind::Map, id.index() as u8),
                    (BuiltinId::SetHas, 1) => ("has", HeapKind::Set, id.index() as u8),
                    (BuiltinId::SetAdd, 1) => ("add", HeapKind::Set, id.index() as u8),
                    _ => continue,
                },
                _ if argc == 1 => ("get", HeapKind::WeakMap, super::WEAKMAP_GET_BUILTIN_ID),
                _ => continue,
            };
        let win_start = i.saturating_sub(8);
        let mut found: Option<(usize, u16)> = None;
        for j in (win_start..i).rev() {
            if let OpCode::GetPropIc {
                dst: fd,
                obj: fo,
                name_idx,
                ic_idx,
            } = code[j]
                && fd == callee
                && fo == this_reg
            {
                let matches_name = matches!(
                    proto.constants.get(name_idx as usize),
                    Some(Constant::String(s)) if s.as_ref() == method_name
                );
                if matches_name {
                    found = Some((j, ic_idx));
                }
                break;
            }
        }
        let Some((fn_pc, ic_idx)) = found else {
            continue;
        };
        let Some((holder_idx, proto_shape, holder_slot)) =
            mono_collection_proto_entry(proto, ic_idx, expected_kind)
        else {
            continue;
        };
        if cb_sites
            .iter()
            .any(|s| s.fn_pc == fn_pc as u32 || s.call_pc == i as u32)
            || push_sites
                .iter()
                .any(|s| s.fn_pc == fn_pc as u32 || s.call_pc == i as u32)
        {
            continue;
        }
        let fn_used_between = ((fn_pc + 1)..i).any(|k| op_uses(code[k]).any(|r| r == callee));
        let mut fn_used_after = false;
        for &kop in &code[(i + 1)..] {
            if op_uses(kop).any(|r| r == callee) {
                fn_used_after = true;
                break;
            }
            if op_defs(kop) == Some(callee) {
                break;
            }
            if matches!(
                kop,
                OpCode::Jump { .. }
                    | OpCode::JumpIfFalse { .. }
                    | OpCode::JumpIfTrue { .. }
                    | OpCode::JumpIfNullish { .. }
                    | OpCode::LoopBack { .. }
                    | OpCode::Return { .. }
                    | OpCode::Throw { .. }
                    | OpCode::ThrowTypeError { .. }
            ) {
                break;
            }
        }
        let recv_overwritten = ((fn_pc + 1)..i).any(|k| op_defs(code[k]) == Some(this_reg));
        let span_ok = ((fn_pc + 1)..i).all(|k| {
            !matches!(
                code[k],
                OpCode::Jump { .. }
                    | OpCode::JumpIfFalse { .. }
                    | OpCode::JumpIfTrue { .. }
                    | OpCode::JumpIfNullish { .. }
                    | OpCode::LoopBack { .. }
                    | OpCode::Return { .. }
                    | OpCode::Throw { .. }
                    | OpCode::ThrowTypeError { .. }
                    | OpCode::Call { .. }
                    | OpCode::CallMethod { .. }
                    | OpCode::New { .. }
            )
        });
        if !fn_used_between && !fn_used_after && !recv_overwritten && span_ok {
            sites.push(CollectionMethodSite {
                fn_pc: fn_pc as u32,
                call_pc: i as u32,
                expected_kind: expected_kind as u8,
                holder_idx,
                proto_shape,
                holder_slot,
                builtin_id,
            });
        }
    }
    sites
}

fn match_array_push_sites(proto: &FunctionProto, cb_sites: &[ArrayCbSite]) -> Vec<ArrayPushSite> {
    let mut sites = Vec::new();
    let code = &proto.code;
    for (i, &op) in code.iter().enumerate() {
        let OpCode::CallMethod {
            this_reg,
            callee,
            argc: 1,
            call_ic_idx,
            ..
        } = op
        else {
            continue;
        };
        let Some(CallTarget::NativeBuiltin {
            id: BuiltinId::ArrayPush,
        }) = proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target)
        else {
            continue;
        };
        let win_start = i.saturating_sub(8);
        let mut found: Option<(usize, u16, u16)> = None;
        for j in (win_start..i).rev() {
            if let OpCode::GetPropIc {
                dst: fd,
                obj: fo,
                name_idx,
                ic_idx,
            } = code[j]
                && fd == callee
                && fo == this_reg
            {
                let is_push = matches!(
                    proto.constants.get(name_idx as usize),
                    Some(Constant::String(s)) if s.as_ref() == "push"
                );
                if is_push {
                    found = Some((j, name_idx, ic_idx));
                }
                break;
            }
        }
        let Some((fn_pc, name_idx, ic_idx)) = found else {
            continue;
        };
        if cb_sites
            .iter()
            .any(|s| s.fn_pc == fn_pc as u32 || s.call_pc == i as u32)
        {
            continue;
        }
        let fn_used_between = ((fn_pc + 1)..i).any(|k| op_uses(code[k]).any(|r| r == callee));
        let mut fn_used_after = false;
        for &kop in &code[(i + 1)..] {
            if op_uses(kop).any(|r| r == callee) {
                fn_used_after = true;
                break;
            }
            if op_defs(kop) == Some(callee) {
                break;
            }
            if matches!(
                kop,
                OpCode::Jump { .. }
                    | OpCode::JumpIfFalse { .. }
                    | OpCode::JumpIfTrue { .. }
                    | OpCode::JumpIfNullish { .. }
                    | OpCode::LoopBack { .. }
                    | OpCode::Return { .. }
                    | OpCode::Throw { .. }
                    | OpCode::ThrowTypeError { .. }
            ) {
                break;
            }
        }
        let arr_overwritten = ((fn_pc + 1)..i).any(|k| op_defs(code[k]) == Some(this_reg));
        if !fn_used_between
            && !fn_used_after
            && !arr_overwritten
            && span_pure_for_cb_skip(code, fn_pc, i, fn_pc, fn_pc)
        {
            sites.push(ArrayPushSite {
                fn_pc: fn_pc as u32,
                call_pc: i as u32,
                name_idx,
                ic_idx,
            });
        }
    }
    sites
}

fn is_array_cb_method_get(
    proto: &FunctionProto,
    name_idx: u16,
    ic_idx: u16,
) -> Option<ArrayCbKind> {
    let name = match proto.constants.get(name_idx as usize) {
        Some(Constant::String(s)) => s.as_ref(),
        _ => return None,
    };
    let kind = ArrayCbKind::from_name(name)?;
    let ok_ic = match proto.ic_slot(ic_idx as usize) {
        None | Some(IcSlot::Empty) => true,
        Some(IcSlot::Full(ic)) => {
            ic.entries().is_empty() && ic.setter_count() == 0 && ic.transition_count() == 0
        }
        Some(IcSlot::MonoOwn(_)) => false,
    };
    ok_ic.then_some(kind)
}

/// Returns `true` when every bytecode in an array-callback body lowers without
/// any mid-loop deopt to the caller's `call_pc` (assuming `types.rs` suppresses
/// deopting speculation via `Block::no_deopt_speculation`).
fn cb_proto_is_loop_deopt_free(proto: &FunctionProto) -> bool {
    proto.code.iter().all(|op| match op {
        OpCode::Nop
        | OpCode::LoadSmi { .. }
        | OpCode::LoadUndef { .. }
        | OpCode::LoadNull { .. }
        | OpCode::LoadBool { .. }
        | OpCode::LoadThis { .. }
        | OpCode::Move { .. }
        | OpCode::GetGlobal { .. }
        | OpCode::LoadCtx { .. }
        | OpCode::LoadCtxChecked { .. }
        | OpCode::StoreCtx { depth: 0, .. }
        | OpCode::Add { .. }
        | OpCode::AddInt { .. }
        | OpCode::IncLocal { .. }
        | OpCode::Not { .. }
        | OpCode::StrictEq { .. }
        | OpCode::StrictNe { .. }
        | OpCode::Jump { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfFalse { .. }
        | OpCode::Return { .. } => true,
        OpCode::LoadConst { idx, .. } => matches!(
            proto.constants.get(*idx as usize),
            Some(Constant::Number(_) | Constant::String(_))
        ),
        _ => false,
    })
}

fn match_array_cb_sites<'a>(
    proto: &FunctionProto,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Vec<ArrayCbSite> {
    let mut sites = Vec::new();
    let code = &proto.code;
    for (i, &op) in code.iter().enumerate() {
        let OpCode::CallMethod {
            dst,
            this_reg,
            callee,
            base,
            argc,
            ..
        } = op
        else {
            continue;
        };
        if argc == 0 || argc > 2 {
            continue;
        }
        // Look back a short window for `MakeClosure { dst: base, proto_id }` and
        // `GetPropIc { dst: callee, obj: this_reg, name_idx, ic_idx }`.
        let win_start = i.saturating_sub(16);
        let mut cb_info: Option<(usize, u32)> = None;
        let mut fn_info: Option<(usize, ArrayCbKind, u16, u16)> = None;
        let mut cur_cb_reg = base;
        let mut cur_this_reg = this_reg;
        for j in (win_start..i).rev() {
            match code[j] {
                OpCode::Move { dst: md, src: ms } if md == cur_cb_reg && cb_info.is_none() => {
                    cur_cb_reg = ms;
                }
                OpCode::Move { dst: md, src: ms } if md == cur_this_reg && fn_info.is_none() => {
                    cur_this_reg = ms;
                }
                OpCode::MakeClosure {
                    dst: cd, proto_id, ..
                } if cd == cur_cb_reg && cb_info.is_none() => {
                    cb_info = Some((j, proto_id));
                }
                OpCode::GetPropIc {
                    dst: fd,
                    obj: fo,
                    name_idx,
                    ic_idx,
                } if fd == callee && fo == cur_this_reg && fn_info.is_none() => {
                    if let Some(kind) = is_array_cb_method_get(proto, name_idx, ic_idx) {
                        fn_info = Some((j, kind, name_idx, ic_idx));
                    }
                }
                _ => {}
            }
        }
        let (Some((cb_pc, cb_proto_id)), Some((fn_pc, kind, fn_name_idx, fn_ic_idx))) =
            (cb_info, fn_info)
        else {
            continue;
        };
        let init_reg = match (kind, argc) {
            (ArrayCbKind::Reduce, 2) => Some(base + 1),
            (ArrayCbKind::Reduce, _) => continue,
            (_, 2) => continue,
            _ => None,
        };
        if let Some(cb_view) = lookup_callee(cb_proto_id)
            && supports_inline_callee(cb_view.proto, 1, lookup_callee)
            && cb_proto_is_loop_deopt_free(cb_view.proto)
        {
            // Ensure callback register is not read between `cb_pc` and `i`, nor read
            // after `i` before being overwritten (chained `.map(...).filter(...)` reuses
            // the same temp register for the next callback).
            let used_between = ((cb_pc + 1)..i).any(|k| op_uses(code[k]).any(|r| r == base));
            let mut used_after = false;
            for &kop in &code[(i + 1)..] {
                if op_uses(kop).any(|r| r == base) {
                    used_after = true;
                    break;
                }
                if op_defs(kop) == Some(base) {
                    break;
                }
                if matches!(
                    kop,
                    OpCode::Jump { .. }
                        | OpCode::JumpIfFalse { .. }
                        | OpCode::JumpIfTrue { .. }
                        | OpCode::JumpIfNullish { .. }
                        | OpCode::LoopBack { .. }
                        | OpCode::Return { .. }
                        | OpCode::Throw { .. }
                        | OpCode::ThrowTypeError { .. }
                ) {
                    break;
                }
            }
            if used_between || used_after {
                continue;
            }
            let span_start = fn_pc.min(cb_pc);
            let can_skip_closure = !proto_has_inline_ctx_ops(cb_view.proto)
                && span_pure_for_cb_skip(code, span_start, i, fn_pc, cb_pc);
            let fn_used_between = ((fn_pc + 1)..i).any(|k| op_uses(code[k]).any(|r| r == callee));
            let mut fn_used_after = false;
            for &kop in &code[(i + 1)..] {
                if op_uses(kop).any(|r| r == callee) {
                    fn_used_after = true;
                    break;
                }
                if op_defs(kop) == Some(callee) {
                    break;
                }
                if matches!(
                    kop,
                    OpCode::Jump { .. }
                        | OpCode::JumpIfFalse { .. }
                        | OpCode::JumpIfTrue { .. }
                        | OpCode::JumpIfNullish { .. }
                        | OpCode::LoopBack { .. }
                        | OpCode::Return { .. }
                        | OpCode::Throw { .. }
                        | OpCode::ThrowTypeError { .. }
                ) {
                    break;
                }
            }
            let arr_overwritten = ((fn_pc + 1)..i).any(|k| op_defs(code[k]) == Some(this_reg));
            let can_skip_fn = !fn_used_between
                && !fn_used_after
                && !arr_overwritten
                && span_pure_for_cb_skip(code, fn_pc, i, fn_pc, cb_pc);
            sites.push(ArrayCbSite {
                kind,
                fn_pc: fn_pc as u32,
                fn_reg: callee,
                fn_name_idx,
                fn_ic_idx,
                arr_reg: this_reg,
                cb_pc: cb_pc as u32,
                cb_reg: base,
                cb_proto_id,
                call_pc: i as u32,
                dst_reg: dst,
                init_reg,
                can_skip_closure,
                can_skip_fn,
            });
        }
    }
    sites
}

/// Matched `MakeClosure { dst: r_cb, proto_id }` immediately invoked by
/// `Call { dst, callee: r_cb, base, argc }` in the same basic block where `r_cb`
/// does not escape or live past the call.
#[derive(Debug, Clone, Copy)]
struct ImmediateClosureCallSite {
    cb_pc: u32,
    cb_reg: u16,
    cb_proto_id: u32,
    call_pc: u32,
    dst_reg: u16,
    base: u16,
    argc: u16,
}

fn match_immediate_closure_call_sites(
    proto: &FunctionProto,
    cb_sites: &[ArrayCbSite],
) -> Vec<ImmediateClosureCallSite> {
    let mut sites = Vec::new();
    let code = &proto.code;
    for (i, &op) in code.iter().enumerate() {
        let OpCode::Call {
            dst,
            callee,
            base,
            argc,
            ..
        } = op
        else {
            continue;
        };
        if cb_sites.iter().any(|s| s.call_pc == i as u32) {
            continue;
        }
        // Reject if closure is also passed as an argument to itself.
        if (base..base.saturating_add(argc)).contains(&callee) {
            continue;
        }
        let win_start = i.saturating_sub(8);
        let mut found: Option<(usize, u32)> = None;
        for j in (win_start..i).rev() {
            if let OpCode::MakeClosure {
                dst: cb_dst,
                proto_id,
            } = code[j]
                && cb_dst == callee
            {
                found = Some((j, proto_id));
                break;
            }
            if op_defs(code[j]) == Some(callee) {
                break;
            }
        }
        let Some((cb_pc, cb_proto_id)) = found else {
            continue;
        };
        if cb_sites.iter().any(|s| s.cb_pc == cb_pc as u32) {
            continue;
        }
        if !span_pure_for_cb_skip(code, cb_pc + 1, i, usize::MAX, cb_pc) {
            continue;
        }
        let cb_used_between = ((cb_pc + 1)..i).any(|k| op_uses(code[k]).any(|r| r == callee));
        if cb_used_between {
            continue;
        }
        let mut cb_used_after = false;
        if dst != callee {
            for &kop in &code[(i + 1)..] {
                if op_uses(kop).any(|r| r == callee) {
                    cb_used_after = true;
                    break;
                }
                if op_defs(kop) == Some(callee) {
                    break;
                }
                if matches!(
                    kop,
                    OpCode::Jump { .. }
                        | OpCode::JumpIfFalse { .. }
                        | OpCode::JumpIfTrue { .. }
                        | OpCode::JumpIfNullish { .. }
                        | OpCode::LoopBack { .. }
                        | OpCode::Return { .. }
                        | OpCode::Throw { .. }
                        | OpCode::ThrowTypeError { .. }
                ) {
                    break;
                }
            }
        }
        if cb_used_after {
            continue;
        }
        sites.push(ImmediateClosureCallSite {
            cb_pc: cb_pc as u32,
            cb_reg: callee,
            cb_proto_id,
            call_pc: i as u32,
            dst_reg: dst,
            base,
            argc,
        });
    }
    sites
}

fn match_scalar_ctx_for_cb(
    proto: &FunctionProto,
    cb_sites: &[ArrayCbSite],
    imm_closure_sites: &[ImmediateClosureCallSite],
) -> Option<(u16, u32)> {
    if cb_sites.len() + imm_closure_sites.len() != 1 {
        return None;
    }
    let mut push_count = 0usize;
    let mut pop_count = 0usize;
    let mut slot_count = 0u16;
    let mut push_pc = None;
    let mut pop_pc = None;
    for (i, op) in proto.code.iter().enumerate() {
        match *op {
            OpCode::PushContext { slots: sc } => {
                push_count += 1;
                slot_count = sc;
                push_pc = Some(i);
            }
            OpCode::PopContext => {
                pop_count += 1;
                pop_pc = Some(i);
            }
            OpCode::CopyContext => return None,
            OpCode::MakeClosure { .. }
                if !cb_sites.iter().any(|s| s.cb_pc == i as u32)
                    && !imm_closure_sites.iter().any(|s| s.cb_pc == i as u32) =>
            {
                return None;
            }
            OpCode::LoadCtx { depth, slot, .. }
            | OpCode::LoadCtxChecked { depth, slot, .. }
            | OpCode::StoreCtx { depth, slot, .. }
                if depth == 0 && slot >= slot_count =>
            {
                return None;
            }
            OpCode::Jump { .. }
            | OpCode::LoopBack { .. }
            | OpCode::JumpIfTrue { .. }
            | OpCode::JumpIfFalse { .. } => return None,
            _ => {}
        }
    }
    if push_count != 1 || pop_count > 1 || slot_count == 0 || slot_count > 8 {
        return None;
    }
    let p_pc = push_pc?;
    let q_pc = pop_pc.unwrap_or(proto.code.len());
    if p_pc >= q_pc {
        return None;
    }
    let (call_pc, fn_pc_opt, cb_pc) = if let Some(s) = cb_sites.first() {
        (s.call_pc as usize, Some(s.fn_pc as usize), s.cb_pc as usize)
    } else {
        let s = imm_closure_sites.first()?;
        (s.call_pc as usize, None, s.cb_pc as usize)
    };
    if call_pc <= p_pc || call_pc >= q_pc {
        return None;
    }
    // Every op between `PushContext` and the callback call must be pure (or a
    // `StoreCtx` into the scalarized depth-0 context, or `fn_pc`/`cb_pc`) so a
    // pre-loop deopt can safely resume at `p_pc` and recreate the VM context.
    let pure_prefix = ((p_pc + 1)..call_pc).all(|k| {
        fn_pc_opt == Some(k)
            || k == cb_pc
            || matches!(
                proto.code[k],
                OpCode::Nop
                    | OpCode::Move { .. }
                    | OpCode::LoadSmi { .. }
                    | OpCode::LoadConst { .. }
                    | OpCode::LoadNull { .. }
                    | OpCode::LoadUndef { .. }
                    | OpCode::LoadBool { .. }
                    | OpCode::LoadThis { .. }
                    | OpCode::StoreCtx { depth: 0, .. }
                    | OpCode::LoadCtx { depth: 0, .. }
            )
    });
    if !pure_prefix {
        return None;
    }
    Some((slot_count, p_pc as u32))
}

fn match_simple_for_of(proto: &FunctionProto) -> Option<SimpleForOf> {
    let code = &proto.code;
    let get_iter_pc = code.iter().position(|op| {
        matches!(
            op,
            OpCode::GetIterator {
                is_async: false,
                ..
            }
        )
    })?;
    let OpCode::GetIterator {
        dst: iter_reg,
        src: arr_reg,
        is_async: false,
    } = code[get_iter_pc]
    else {
        return None;
    };
    if get_iter_pc + 7 >= code.len() {
        return None;
    }
    let OpCode::LoadUndef { dst: undef_reg } = code[get_iter_pc + 1] else {
        return None;
    };
    let (loop_start, has_try, in_body_reg) = match code[get_iter_pc + 2] {
        OpCode::LoadBool {
            dst: ib,
            val: false,
        } if matches!(code.get(get_iter_pc + 3), Some(OpCode::PushTry { .. })) => {
            (get_iter_pc + 4, true, Some(ib))
        }
        OpCode::IteratorNext { .. } => (get_iter_pc + 2, false, None),
        _ => return None,
    };
    if loop_start + 4 >= code.len() {
        return None;
    }
    let OpCode::IteratorNext {
        dst: step_reg,
        iter,
        val,
    } = code[loop_start]
    else {
        return None;
    };
    if iter != iter_reg || val != undef_reg {
        return None;
    }
    let OpCode::GetPropIc {
        dst: done_reg,
        obj: done_obj,
        name_idx: done_name,
        ..
    } = code[loop_start + 1]
    else {
        return None;
    };
    if done_obj != step_reg
        || !matches!(
            proto.constants.get(done_name as usize),
            Some(Constant::String(s)) if s.as_ref() == "done"
        )
    {
        return None;
    }
    let OpCode::JumpIfTrue {
        cond,
        target: normal_exit_pc,
    } = code[loop_start + 2]
    else {
        return None;
    };
    if cond != done_reg || (normal_exit_pc as usize) >= code.len() {
        return None;
    }
    if has_try && !matches!(code[normal_exit_pc as usize], OpCode::PopTry) {
        return None;
    }
    let OpCode::GetPropIc {
        dst: val_reg,
        obj: val_obj,
        name_idx: val_name,
        ..
    } = code[loop_start + 3]
    else {
        return None;
    };
    if val_obj != step_reg
        || !matches!(
            proto.constants.get(val_name as usize),
            Some(Constant::String(s)) if s.as_ref() == "value"
        )
    {
        return None;
    }
    let body_start = if let Some(ib) = in_body_reg {
        if !matches!(
            code[loop_start + 4],
            OpCode::LoadBool {
                dst,
                val: true,
            } if dst == ib
        ) {
            return None;
        }
        loop_start + 5
    } else {
        loop_start + 4
    };
    let update_pc = if let Some(ib) = in_body_reg {
        (body_start..normal_exit_pc as usize).find(|&k| {
            k + 1 < code.len()
                && matches!(
                    code[k],
                    OpCode::LoadBool {
                        dst,
                        val: false,
                    } if dst == ib
                )
                && matches!(
                    code[k + 1],
                    OpCode::LoopBack { target } if target == loop_start as u32
                )
        })?
    } else {
        (body_start..normal_exit_pc as usize).find(|&k| {
            matches!(
                code[k],
                OpCode::LoopBack { target } if target == loop_start as u32
            )
        })?
    };
    // Body must be straight-line, pure of external mutations so hole-deopt to `get_iter_pc`
    // is completely side-effect-free.
    for &op in &code[body_start..update_pc] {
        match op {
            OpCode::LoadSmi { .. }
            | OpCode::LoadConst { .. }
            | OpCode::LoadUndef { .. }
            | OpCode::LoadNull { .. }
            | OpCode::LoadBool { .. }
            | OpCode::Move { .. }
            | OpCode::Add { .. }
            | OpCode::AddInt { .. }
            | OpCode::Sub { .. }
            | OpCode::Mul { .. }
            | OpCode::Div { .. }
            | OpCode::Mod { .. }
            | OpCode::IncLocal { .. }
            | OpCode::DecLocal { .. }
            | OpCode::Neg { .. }
            | OpCode::Pos { .. }
            | OpCode::BitAnd { .. }
            | OpCode::BitOr { .. }
            | OpCode::BitXor { .. }
            | OpCode::Shl { .. }
            | OpCode::Shr { .. }
            | OpCode::UShr { .. }
            | OpCode::BitNot { .. }
            | OpCode::Not { .. }
            | OpCode::Lt { .. }
            | OpCode::LessInt { .. }
            | OpCode::LtEq { .. }
            | OpCode::Gt { .. }
            | OpCode::GtEq { .. }
            | OpCode::EqEq { .. }
            | OpCode::BangEq { .. }
            | OpCode::StrictEq { .. }
            | OpCode::StrictNe { .. }
            | OpCode::Nop => {}
            _ => return None,
        }
    }
    Some(SimpleForOf {
        get_iter_pc: get_iter_pc as u32,
        arr_reg,
        loop_start: loop_start as u32,
        body_start: body_start as u32,
        update_pc: update_pc as u32,
        val_reg,
        normal_exit_pc,
    })
}

/// Returns the monomorphic non-getter prototype IC entry for `GetSuperPropIc` when it is
/// safe to inline with a validity-cell guard.
fn mono_super_proto_entry(proto: &FunctionProto, ic_idx: u16) -> Option<&crate::ic::ProtoIcEntry> {
    proto
        .ic_slot(ic_idx as usize)
        .and_then(|ic| ic.proto_entry())
        .filter(|e| {
            e.getter.is_none()
                && e.receiver_kind == HeapKind::Object
                && e.holder_handle.index() != 0
                && e.is_cell_valid()
                && e.cell.is_some()
                && e.holder_slot
                    .checked_mul(8)
                    .and_then(|v| i32::try_from(v).ok())
                    .is_some()
        })
}

/// Returns the monomorphic 1-hop prototype data entry for `Array`, `String`, `RegExp`, `Map`,
/// or `Set` receivers on `GetPropIc` when it is safe to load directly from the prototype slot.
fn mono_proto_data_entry(proto: &FunctionProto, ic_idx: u16) -> Option<(HeapKind, u32, u32, u32)> {
    let Some(IcSlot::Full(ic)) = proto.ic_slot(ic_idx as usize) else {
        return None;
    };
    if ic.state() == IcState::Megamorphic || !ic.entries().is_empty() || ic.proto_count() != 1 {
        return None;
    }
    let p = ic.proto_entries().first()?.as_ref()?;
    if !matches!(
        p.receiver_kind,
        HeapKind::Array
            | HeapKind::String
            | HeapKind::RegExp
            | HeapKind::Map
            | HeapKind::Set
            | HeapKind::WeakMap
            | HeapKind::WeakSet
    ) || p.getter.is_some()
        || p.holder_handle.index() == 0
        || p.expected_proto.is_some_and(|ep| ep != p.holder_handle)
    {
        return None;
    }
    let proto_shape = p.proto_shape?;
    p.holder_slot
        .checked_mul(8)
        .and_then(|v| i32::try_from(v).ok())?;
    Some((
        p.receiver_kind,
        p.holder_handle.index(),
        proto_shape.0,
        p.holder_slot,
    ))
}

/// Returns the monomorphic 1-hop Array prototype data entry (e.g. `Array.prototype.push`)
/// for `GetPropIc` when it is safe to load directly from the prototype slot.
fn mono_array_proto_entry(proto: &FunctionProto, ic_idx: u16) -> Option<(u32, u32, u32)> {
    let (kind, holder_idx, proto_shape, holder_slot) = mono_proto_data_entry(proto, ic_idx)?;
    (kind == HeapKind::Array).then_some((holder_idx, proto_shape, holder_slot))
}

fn op_supported_in_inline_callee<'a>(
    proto: &FunctionProto,
    op: &OpCode,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> bool {
    match op {
        OpCode::LoadConst { idx, .. } => matches!(
            proto.constants.get(*idx as usize),
            Some(Constant::Number(_))
        ),
        OpCode::GetIndex { .. } => true,
        OpCode::LoadCtx { depth: d, .. }
        | OpCode::LoadCtxChecked { depth: d, .. }
        | OpCode::StoreCtx { depth: d, .. }
        | OpCode::StoreCtxChecked { depth: d, .. } => *d <= 16,
        OpCode::GetPropIc {
            name_idx, ic_idx, ..
        } => {
            is_seq_length_get(proto, *name_idx, *ic_idx)
                || mono_own_inline_entry(proto, *ic_idx).is_some()
        }
        OpCode::GetPrivate { ic_idx, .. } | OpCode::SetPrivate { ic_idx, .. } => {
            !collect_poly_private_entries(proto, *ic_idx).is_empty()
        }
        OpCode::GetSuperPropIc { ic_idx, .. } => mono_super_proto_entry(proto, *ic_idx).is_some(),
        OpCode::NewObject { .. } => true,
        OpCode::DefineOwnPropIc { ic_idx, .. } => matches!(
            mono_proto_transition(proto, *ic_idx),
            Some((old_shape, new_shape, slot, _, _))
                if (slot as usize) < crate::heap::INLINE_PROP_SLOTS
                    && crate::shape::ShapeId(old_shape).is_plain()
                    && crate::shape::ShapeId(new_shape).is_plain()
        ),
        OpCode::ToNumeric { .. } => true,
        OpCode::Call { call_ic_idx, .. } | OpCode::CallMethod { call_ic_idx, .. } => {
            lookup_mono_js_callee(proto, *call_ic_idx, depth, lookup_callee).is_some()
        }
        OpCode::LoadSmi { .. }
        | OpCode::LoadUndef { .. }
        | OpCode::LoadNull { .. }
        | OpCode::LoadBool { .. }
        | OpCode::LoadThis { .. }
        | OpCode::Move { .. }
        | OpCode::Add { .. }
        | OpCode::AddInt { .. }
        | OpCode::Sub { .. }
        | OpCode::Mul { .. }
        | OpCode::Div { .. }
        | OpCode::Mod { .. }
        | OpCode::IncLocal { .. }
        | OpCode::DecLocal { .. }
        | OpCode::Neg { .. }
        | OpCode::Pos { .. }
        | OpCode::BitAnd { .. }
        | OpCode::BitOr { .. }
        | OpCode::BitXor { .. }
        | OpCode::Shl { .. }
        | OpCode::Shr { .. }
        | OpCode::UShr { .. }
        | OpCode::BitNot { .. }
        | OpCode::Not { .. }
        | OpCode::Lt { .. }
        | OpCode::LessInt { .. }
        | OpCode::LtEq { .. }
        | OpCode::Gt { .. }
        | OpCode::GtEq { .. }
        | OpCode::EqEq { .. }
        | OpCode::BangEq { .. }
        | OpCode::StrictEq { .. }
        | OpCode::StrictNe { .. }
        | OpCode::Jump { .. }
        | OpCode::LoopBack { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfFalse { .. }
        | OpCode::Return { .. }
        | OpCode::Nop => true,
        _ => false,
    }
}

use super::{
    ArithOp, BitOp, BlockId, CmpKind, Facts, FrameState, Inst, Op, OptGraph, OptRefusalReason,
    Repr, Terminator, ValId,
};

/// Maximum register count supported by the SSA optimiser.
const MAX_OPT_REGS: u16 = 256;

/// Maximum bytecode length supported by the SSA optimiser (matching `cranelift.rs`).
const MAX_OPT_CODE_LEN: usize = 2048;

/// Exhaustively returns the destination register written by `op`, if any.
pub(super) fn op_dst_reg(op: &OpCode) -> Option<u16> {
    match op {
        OpCode::LoadConst { dst, .. }
        | OpCode::LoadSmi { dst, .. }
        | OpCode::LoadUndef { dst }
        | OpCode::LoadNull { dst }
        | OpCode::LoadBool { dst, .. }
        | OpCode::LoadThis { dst }
        | OpCode::LoadNewTarget { dst }
        | OpCode::Move { dst, .. }
        | OpCode::GetGlobal { dst, .. }
        | OpCode::LoadCtx { dst, .. }
        | OpCode::LoadCtxChecked { dst, .. }
        | OpCode::MakeClosure { dst, .. }
        | OpCode::GetPropIc { dst, .. }
        | OpCode::GetIndex { dst, .. }
        | OpCode::NewObject { dst }
        | OpCode::NewArray { dst, .. }
        | OpCode::GetTemplateObject { dst, .. }
        | OpCode::GetArgCount { dst }
        | OpCode::GetArgIndex { dst, .. }
        | OpCode::CallApplyArgs { dst, .. }
        | OpCode::CallSpreadArgs { dst, .. }
        | OpCode::SliceArgs { dst, .. }
        | OpCode::ArraySlice { dst, .. }
        | OpCode::ObjectRest { dst, .. }
        | OpCode::NewRegExp { dst, .. }
        | OpCode::GetPrivate { dst, .. }
        | OpCode::HasPrivate { dst, .. }
        | OpCode::ObjectKeys { dst, .. }
        | OpCode::ForInHasKey { dst, .. }
        | OpCode::Add { dst, .. }
        | OpCode::AddInt { dst, .. }
        | OpCode::IncLocal { dst }
        | OpCode::DecLocal { dst }
        | OpCode::ToNumeric { dst, .. }
        | OpCode::Sub { dst, .. }
        | OpCode::Mul { dst, .. }
        | OpCode::Div { dst, .. }
        | OpCode::Mod { dst, .. }
        | OpCode::Pow { dst, .. }
        | OpCode::BitAnd { dst, .. }
        | OpCode::BitOr { dst, .. }
        | OpCode::BitXor { dst, .. }
        | OpCode::Shl { dst, .. }
        | OpCode::Shr { dst, .. }
        | OpCode::UShr { dst, .. }
        | OpCode::EqEq { dst, .. }
        | OpCode::BangEq { dst, .. }
        | OpCode::StrictEq { dst, .. }
        | OpCode::StrictNe { dst, .. }
        | OpCode::Lt { dst, .. }
        | OpCode::LessInt { dst, .. }
        | OpCode::LtEq { dst, .. }
        | OpCode::Gt { dst, .. }
        | OpCode::GtEq { dst, .. }
        | OpCode::In { dst, .. }
        | OpCode::Instanceof { dst, .. }
        | OpCode::Neg { dst, .. }
        | OpCode::Pos { dst, .. }
        | OpCode::Not { dst, .. }
        | OpCode::BitNot { dst, .. }
        | OpCode::Typeof { dst, .. }
        | OpCode::ToString { dst, .. }
        | OpCode::ConcatN { dst, .. }
        | OpCode::Call { dst, .. }
        | OpCode::CallMethod { dst, .. }
        | OpCode::SuperCall { dst, .. }
        | OpCode::SuperCallSpread { dst, .. }
        | OpCode::SuperCallForward { dst }
        | OpCode::GetSuperBase { dst, .. }
        | OpCode::GetSuperProp { dst, .. }
        | OpCode::GetSuperPropIc { dst, .. }
        | OpCode::SetSuperProp { dst, .. }
        | OpCode::New { dst, .. }
        | OpCode::DirectCall { dst, .. }
        | OpCode::CallSpread { dst, .. }
        | OpCode::DirectCallSpread { dst, .. }
        | OpCode::CallMethodSpread { dst, .. }
        | OpCode::NewSpread { dst, .. }
        | OpCode::HasWithProp { dst, .. }
        | OpCode::Await { dst, .. }
        | OpCode::Yield { dst, .. }
        | OpCode::GetIterator { dst, .. }
        | OpCode::IteratorNext { dst, .. }
        | OpCode::ImportMeta { dst }
        | OpCode::DynamicImport { dst, .. }
        | OpCode::DeleteProp { dst, .. } => Some(*dst),
        OpCode::BindSuperThis { .. }
        | OpCode::SetGlobal { .. }
        | OpCode::PushContext { .. }
        | OpCode::PopContext
        | OpCode::CopyContext
        | OpCode::StoreCtx { .. }
        | OpCode::StoreCtxChecked { .. }
        | OpCode::SetPropIc { .. }
        | OpCode::DefineOwnPropIc { .. }
        | OpCode::SetIndex { .. }
        | OpCode::DefineOwnIndex { .. }
        | OpCode::ArrayPush { .. }
        | OpCode::ArraySpread { .. }
        | OpCode::ObjectSpread { .. }
        | OpCode::SetPrivate { .. }
        | OpCode::InitPrivate { .. }
        | OpCode::AttachAccessor { .. }
        | OpCode::AttachAccessorKey { .. }
        | OpCode::AttachMethod { .. }
        | OpCode::AttachMethodKey { .. }
        | OpCode::InheritClass { .. }
        | OpCode::Jump { .. }
        | OpCode::LoopBack { .. }
        | OpCode::JumpIfFalse { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfNullish { .. }
        | OpCode::JumpIfUndef { .. }
        | OpCode::Return { .. }
        | OpCode::Throw { .. }
        | OpCode::ThrowTypeError { .. }
        | OpCode::PrepareIndexKey { .. }
        | OpCode::PushTry { .. }
        | OpCode::PopTry
        | OpCode::PushWith { .. }
        | OpCode::PopWith
        | OpCode::EndFinally { .. }
        | OpCode::DefineObjectProto { .. }
        | OpCode::DefineObjectAccessor { .. }
        | OpCode::Nop => None,
    }
}

/// Builds a typed SSA [`OptGraph`] from `proto` with no callee lookup.
pub fn build_graph(
    proto_id: u32,
    proto: &FunctionProto,
    deopted_pcs: HashSet<u32>,
) -> Result<OptGraph, OptRefusalReason> {
    build_graph_with_lookup(proto_id, proto, deopted_pcs, HashMap::new(), None, &|_| {
        None
    })
}

/// Builds a typed SSA [`OptGraph`] from `proto`, inlining monomorphic JS calls and
/// array callback loops via `lookup_callee`, and falling back to `Op::BytecodeOp` for
/// any unspecialized or previously deoptimized opcode.
pub fn build_graph_with_lookup<'a>(
    proto_id: u32,
    proto: &FunctionProto,
    deopted_pcs: HashSet<u32>,
    index_feedback: HashMap<u32, crate::jit::IndexFeedback>,
    osr_entry: Option<u32>,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Result<OptGraph, OptRefusalReason> {
    if proto.code.len() > MAX_OPT_CODE_LEN {
        return Err(OptRefusalReason::CodeTooLarge);
    }
    if proto.reg_count > MAX_OPT_REGS {
        return Err(OptRefusalReason::TooManyRegs);
    }

    let basic_ok = proto_basic_eligible(proto);
    let for_of = if osr_entry.is_none() && basic_ok {
        match_simple_for_of(proto)
    } else {
        None
    };
    if let Some(fo) = for_of
        && deopted_pcs.is_empty()
        && let Some(g) =
            build_simple_for_of_graph(proto_id, proto, deopted_pcs.clone(), fo, lookup_callee)
    {
        return Ok(g);
    }

    let cb_sites =
        if osr_entry.is_none() && basic_ok && (proto.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) == 0 {
            let mut sites = match_array_cb_sites(proto, lookup_callee);
            sites.retain(|s| !deopted_pcs.contains(&s.call_pc));
            sites
        } else {
            Vec::new()
        };
    let push_sites = if (proto.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) == 0 {
        let mut sites = match_array_push_sites(proto, &cb_sites);
        sites.retain(|s| !deopted_pcs.contains(&s.fn_pc) && !deopted_pcs.contains(&s.call_pc));
        sites
    } else {
        Vec::new()
    };
    let collection_sites = if (proto.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) == 0 {
        let mut sites = match_collection_method_sites(proto, &cb_sites, &push_sites);
        sites.retain(|s| !deopted_pcs.contains(&s.fn_pc) && !deopted_pcs.contains(&s.call_pc));
        sites
    } else {
        Vec::new()
    };
    let imm_closure_sites = if (proto.call_flags & CALL_FLAG_HAS_TRY_OR_WITH) == 0 {
        let mut sites = match_immediate_closure_call_sites(proto, &cb_sites);
        sites.retain(|s| !deopted_pcs.contains(&s.cb_pc) && !deopted_pcs.contains(&s.call_pc));
        sites
    } else {
        Vec::new()
    };
    let scalar_ctx_info = if !cb_sites.is_empty() || !imm_closure_sites.is_empty() {
        match_scalar_ctx_for_cb(proto, &cb_sites, &imm_closure_sites)
    } else {
        None
    };
    let scalar_ctx_slots_count = scalar_ctx_info.map(|(sc, _)| sc);
    let scalar_ctx_push_pc = scalar_ctx_info.map(|(_, p)| p);

    let code = &proto.code;
    let code_len = code.len() as u32;
    let reg_count = proto.reg_count as usize;

    // 1. Find CFG block leaders, loop headers, and try/catch/finally handler PCs.
    let mut leaders: Vec<u32> = vec![0];
    let mut loop_header_pcs: HashSet<u32> = HashSet::new();
    let mut handler_pcs: HashSet<u32> = HashSet::new();

    if let Some(entry_pc) = osr_entry
        && entry_pc < code_len
    {
        leaders.push(entry_pc);
    }

    for (i, op) in code.iter().enumerate() {
        let pc = i as u32;
        match *op {
            OpCode::Jump { target } => {
                if target < code_len {
                    leaders.push(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::LoopBack { target } => {
                if target < code_len {
                    leaders.push(target);
                    loop_header_pcs.insert(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                if target < code_len {
                    leaders.push(target);
                }
                if pc + 1 < code_len {
                    leaders.push(pc + 1);
                }
            }
            OpCode::PushTry {
                catch_target,
                finally_target,
                ..
            } => {
                if catch_target < code_len {
                    leaders.push(catch_target);
                    handler_pcs.insert(catch_target);
                }
                if finally_target < code_len {
                    leaders.push(finally_target);
                    handler_pcs.insert(finally_target);
                }
            }
            OpCode::Return { .. }
            | OpCode::Throw { .. }
            | OpCode::ThrowTypeError { .. }
            | OpCode::EndFinally { .. }
                if pc + 1 < code_len =>
            {
                leaders.push(pc + 1);
            }
            _ => {}
        }
    }
    leaders.sort_unstable();
    leaders.dedup();

    // Detect if pc 0 has any incoming CFG edge (loop header / jump target) or is an OSR entry.
    // When true, prepend a synthetic empty entry block BlockId(0) with range (0, 0) so the real
    // pc 0 block shifts to BlockId(1) and receives block-entry phis and OSR wiring.
    let mut pc0_has_pred = osr_entry == Some(0) || loop_header_pcs.contains(&0);
    if !pc0_has_pred {
        for op in code.iter() {
            let target = match *op {
                OpCode::Jump { target }
                | OpCode::LoopBack { target }
                | OpCode::JumpIfTrue { target, .. }
                | OpCode::JumpIfFalse { target, .. }
                | OpCode::JumpIfNullish { target, .. }
                | OpCode::JumpIfUndef { target, .. } => Some(target),
                _ => None,
            };
            if target == Some(0) {
                pc0_has_pred = true;
                break;
            }
        }
    }

    let mut graph = OptGraph::new(proto_id, proto.param_count, proto.reg_count, deopted_pcs);
    graph.index_feedback = index_feedback;
    graph.osr_entry = osr_entry;
    graph.pc_dst = code.iter().map(op_dst_reg).collect();
    let mut pc_to_block: HashMap<u32, BlockId> =
        HashMap::with_capacity(leaders.len() + usize::from(pc0_has_pred));
    let mut block_ranges: Vec<(u32, u32)> =
        Vec::with_capacity(leaders.len() + usize::from(pc0_has_pred));

    if pc0_has_pred {
        let _entry_bb = graph.add_block(0);
        block_ranges.push((0, 0));
    }

    for (idx, &start) in leaders.iter().enumerate() {
        let end = leaders.get(idx + 1).copied().unwrap_or(code_len);
        let bb = graph.add_block(start);
        if loop_header_pcs.contains(&start) {
            graph.block_mut(bb).is_loop_header = true;
        }
        pc_to_block.insert(start, bb);
        block_ranges.push((start, end));
    }
    graph.entry = BlockId(0);

    let num_blocks = block_ranges.len();

    // 2. Compute CFG edges for liveness analysis.
    let mut succs: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        if end == start {
            if pc0_has_pred && bi == 0 {
                let tbb = BlockId(1);
                if !succs[0].contains(&tbb) {
                    succs[0].push(tbb);
                }
                if !preds[tbb.idx()].contains(&BlockId(0)) {
                    preds[tbb.idx()].push(BlockId(0));
                }
            }
            continue;
        }
        let last_pc = end - 1;
        let last_op = code[last_pc as usize];
        let mut add_edge = |target_pc: u32| {
            if let Some(&tbb) = pc_to_block.get(&target_pc) {
                if !succs[bi].contains(&tbb) {
                    succs[bi].push(tbb);
                }
                if !preds[tbb.idx()].contains(&BlockId(bi as u32)) {
                    preds[tbb.idx()].push(BlockId(bi as u32));
                }
            }
        };
        match last_op {
            OpCode::Jump { target } | OpCode::LoopBack { target } => add_edge(target),
            OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                add_edge(target);
                if end < code_len {
                    add_edge(end);
                }
            }
            OpCode::Return { .. } | OpCode::Throw { .. } | OpCode::ThrowTypeError { .. } => {}
            _ => {
                if end < code_len {
                    add_edge(end);
                }
            }
        }
    }

    // 3. Backward register liveness so we only insert phis for live-in registers.
    let mut use_sets: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut def_sets: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        for pc in start..end {
            let op = code[pc as usize];
            if op_uses_conservative(op) {
                for ri in 0..reg_count {
                    if !def_sets[bi][ri] {
                        use_sets[bi][ri] = true;
                    }
                }
            } else {
                for r in op_uses(op) {
                    let ri = r as usize;
                    if ri < reg_count && !def_sets[bi][ri] {
                        use_sets[bi][ri] = true;
                    }
                }
            }
            if let Some(r) = op_defs(op) {
                let ri = r as usize;
                if ri < reg_count {
                    def_sets[bi][ri] = true;
                }
            }
            if let OpCode::IteratorNext { val, .. } = op {
                let vi = val as usize;
                if vi < reg_count {
                    def_sets[bi][vi] = true;
                }
            }
            if let OpCode::ObjectKeys { snap, .. } = op
                && snap != u16::MAX
            {
                let si = snap as usize;
                if si < reg_count {
                    def_sets[bi][si] = true;
                }
                if si + 1 < reg_count {
                    def_sets[bi][si + 1] = true;
                }
            }
        }
    }

    let mut live_in: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut live_out: Vec<Vec<bool>> = vec![vec![false; reg_count]; num_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..num_blocks).rev() {
            for &succ in &succs[bi] {
                let si = succ.idx();
                for r in 0..reg_count {
                    if live_in[si][r] && !live_out[bi][r] {
                        live_out[bi][r] = true;
                        changed = true;
                    }
                }
            }
            for r in 0..reg_count {
                let should_live = use_sets[bi][r] || (live_out[bi][r] && !def_sets[bi][r]);
                if should_live && !live_in[bi][r] {
                    live_in[bi][r] = true;
                    changed = true;
                }
            }
        }
    }

    // 4. Pre-create block-entry Phis for merge blocks, loop headers, and non-zero OSR targets.
    let mut block_entry_phis: Vec<Vec<Option<ValId>>> = vec![vec![None; reg_count]; num_blocks];
    for bi in 1..num_blocks {
        let is_osr_target = osr_entry == Some(graph.blocks[bi].start_pc);
        let is_unreachable_handler =
            handler_pcs.contains(&graph.blocks[bi].start_pc) && preds[bi].is_empty();
        let has_later_pred = preds[bi].iter().any(|p| p.idx() >= bi);
        let needs_phi = !is_unreachable_handler
            && (preds[bi].len() > 1
                || graph.blocks[bi].is_loop_header
                || is_osr_target
                || has_later_pred);
        if !needs_phi {
            continue;
        }
        for r in 0..reg_count {
            if live_in[bi][r] || is_osr_target {
                let id = graph.fresh_val();
                graph.blocks[bi].phis.push(super::Phi {
                    id,
                    reg: r as u16,
                    repr: Repr::Boxed,
                    facts: Facts::unknown(),
                    args: Vec::with_capacity(preds[bi].len() + usize::from(is_osr_target)),
                });
                block_entry_phis[bi][r] = Some(id);
            }
        }
    }

    // 5. Translate each block in order, recording outgoing register states.
    let mut reg_out: Vec<Vec<ValId>> = vec![Vec::new(); num_blocks];

    for (bi, &(start, end)) in block_ranges.iter().enumerate() {
        let bb = BlockId(bi as u32);
        let mut cur_regs: Vec<ValId> = if bi == 0 {
            let mut init = Vec::with_capacity(reg_count);
            let entry_params = proto.param_count as usize + usize::from(proto.has_rest);
            for r in 0..reg_count {
                let id = if r < entry_params {
                    emit_inst(
                        &mut graph,
                        bb,
                        0,
                        Op::Param(r as u16),
                        Repr::Boxed,
                        Facts::unknown(),
                    )
                } else {
                    emit_inst(
                        &mut graph,
                        bb,
                        0,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    )
                };
                init.push(id);
            }
            init
        } else if preds[bi].is_empty() {
            let mut init = Vec::with_capacity(reg_count);
            for r in 0..reg_count {
                let id = emit_inst(
                    &mut graph,
                    bb,
                    start,
                    Op::LoadReg { reg: r as u16 },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                init.push(id);
            }
            init
        } else if preds[bi].len() == 1
            && !graph.blocks[bi].is_loop_header
            && osr_entry != Some(graph.blocks[bi].start_pc)
            && !preds[bi].iter().any(|p| p.idx() >= bi)
            && !reg_out[preds[bi][0].idx()].is_empty()
        {
            reg_out[preds[bi][0].idx()].clone()
        } else {
            let mut init = vec![ValId(0); reg_count];
            let mut dead_undef: Option<ValId> = None;
            for r in 0..reg_count {
                if let Some(phi_val) = block_entry_phis[bi][r] {
                    init[r] = phi_val;
                } else {
                    let u = *dead_undef.get_or_insert_with(|| {
                        emit_inst(
                            &mut graph,
                            bb,
                            start,
                            Op::ConstUndef,
                            Repr::Boxed,
                            Facts::undef(),
                        )
                    });
                    init[r] = u;
                }
            }
            init
        };

        if pc0_has_pred && bi == 0 {
            graph.block_mut(bb).term = Terminator::Jump(BlockId(1));
            reg_out[0] = cur_regs;
            continue;
        }

        let mut scalar_ctx_vals: Option<Vec<ValId>> = None;

        // Track last emitted instruction metadata per register inside this block
        // for `(a op b) | 0` wrapping i32 recognition.
        let mut bb = bb;
        let mut block_terminated = false;
        let mut val_defs_in_block: HashMap<ValId, usize> = HashMap::new();
        let mut skipped_imm_closures: HashSet<u32> = HashSet::new();

        for pc in start..end {
            let op = code[pc as usize];
            // Skip `MakeClosure` when scalarizing its context slot or when the
            // callback is non-capturing and will be inlined by `emit_array_cb_loop`
            // (pre-loop deopts resume at `min(cb_pc, fn_pc)` so the interpreter
            // creates the closure before `CallMethod`).
            if let Some(site) = cb_sites.iter().copied().find(|s| s.cb_pc == pc)
                && (scalar_ctx_slots_count.is_some() || site.can_skip_closure)
            {
                continue;
            }
            // Skip `MakeClosure` when it is immediately invoked in the same basic block
            // and never escapes; any deopt in the inlined callee resumes at `site.cb_pc`.
            if let Some(site) = imm_closure_sites
                .iter()
                .copied()
                .find(|s| s.cb_pc == pc && s.call_pc < end)
            {
                skipped_imm_closures.insert(site.cb_pc);
                continue;
            }
            if let Some(site) = imm_closure_sites.iter().copied().find(|s| s.call_pc == pc)
                && skipped_imm_closures.remove(&site.cb_pc)
            {
                let mut inline_res: Option<(BlockId, ValId)> = None;
                if let Some(callee_view) = lookup_callee(site.cb_proto_id)
                    && callee_view.proto.is_arrow
                    && supports_inline_callee(callee_view.proto, 1, lookup_callee)
                {
                    let is_arrow = true;
                    {
                        let saved_blocks = graph.blocks.len();
                        let saved_insts = graph.blocks[bb.idx()].insts.len();
                        let saved_frames = graph.frames.len();
                        let saved_next_val = graph.next_val;
                        let saved_scalar_ctx = scalar_ctx_vals.clone();
                        let caller_frame = push_frame(&mut graph, site.cb_pc, &cur_regs);
                        let caller_fs = graph.frames[caller_frame as usize].clone();
                        let this_v = if is_arrow {
                            emit_inst(&mut graph, bb, pc, Op::This, Repr::Boxed, Facts::unknown())
                        } else {
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::ConstUndef,
                                Repr::Boxed,
                                Facts::undef(),
                            )
                        };
                        let args: Vec<ValId> = (0..site.argc)
                            .map(|i| get_reg(&cur_regs, site.base + i))
                            .collect();
                        if let Some((ret_bb, ret_v)) = inline_straight_line_callee(
                            &mut graph,
                            bb,
                            pc,
                            site.cb_proto_id,
                            callee_view.proto,
                            None,
                            this_v,
                            &args,
                            Some(caller_fs),
                            scalar_ctx_vals.as_mut(),
                            1,
                            lookup_callee,
                        ) {
                            inline_res = Some((ret_bb, ret_v));
                        } else {
                            graph.blocks.truncate(saved_blocks);
                            graph.blocks[bb.idx()].insts.truncate(saved_insts);
                            graph.block_mut(bb).term = Terminator::Unreachable;
                            graph.frames.truncate(saved_frames);
                            graph.next_val = saved_next_val;
                            scalar_ctx_vals = saved_scalar_ctx;
                        }
                    }
                }
                if let Some((ret_bb, ret_v)) = inline_res {
                    if ret_bb != bb {
                        bb = ret_bb;
                        val_defs_in_block.clear();
                        scalar_ctx_vals = None;
                    }
                    set_reg(&mut cur_regs, site.dst_reg, ret_v);
                    continue;
                }
                // Inlining failed after skipping `MakeClosure`: materialize the closure now
                // so the fallback `Call` sees a valid callee register.
                let cb_frame = push_frame(&mut graph, site.cb_pc, &cur_regs);
                let cb_val = emit_inst(
                    &mut graph,
                    bb,
                    site.cb_pc,
                    Op::BytecodeOp {
                        pc: site.cb_pc,
                        dst: Some(site.cb_reg),
                        frame: cb_frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut cur_regs, site.cb_reg, cb_val);
            }
            // Skip `GetPropIc` for an array callback method when `emit_array_cb_loop`
            // guards the receiver directly (pre-loop deopts resume at `min(cb_pc, fn_pc)`).
            if let Some(site) = cb_sites.iter().copied().find(|s| s.fn_pc == pc)
                && site.can_skip_fn
            {
                continue;
            }
            // Skip `GetPropIc` for a monomorphic `arr.push(x)` call when guarded directly
            // at the call site (any guard miss deopts back to `fn_pc`).
            if push_sites.iter().any(|s| s.fn_pc == pc) {
                continue;
            }
            if let Some(cs) = collection_sites.iter().copied().find(|s| s.fn_pc == pc)
                && let OpCode::GetPropIc { dst, obj, .. } = op
            {
                let obj_v = get_reg(&cur_regs, obj);
                let fn_frame = push_frame(&mut graph, pc, &cur_regs);
                let _ = emit_inst(
                    &mut graph,
                    bb,
                    pc,
                    Op::CheckCollectionProtoMethod {
                        recv: obj_v,
                        expected_kind: cs.expected_kind,
                        holder_idx: cs.holder_idx,
                        proto_shape: cs.proto_shape,
                        holder_slot: cs.holder_slot,
                        builtin_id: cs.builtin_id,
                        frame: fn_frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let _ = dst;
                continue;
            }
            // Lower `arr.<method>(cb[, init])` directly as an indexed loop.
            if let Some(site) = cb_sites.iter().copied().find(|s| s.call_pc == pc)
                && let Some(cb_view) = lookup_callee(site.cb_proto_id)
            {
                if let Some((next_bb, res_val)) = emit_array_cb_loop(
                    &mut graph,
                    bb,
                    site,
                    proto,
                    cb_view,
                    &mut cur_regs,
                    scalar_ctx_vals.as_mut(),
                    scalar_ctx_push_pc,
                    lookup_callee,
                ) {
                    bb = next_bb;
                    set_reg(&mut cur_regs, site.dst_reg, res_val);
                    val_defs_in_block.clear();
                    continue;
                }
                // Inlining failed after skipping `MakeClosure`: materialize the closure now
                // so the fallback `CallMethod` sees a valid callback register.
                if site.can_skip_closure && scalar_ctx_slots_count.is_none() {
                    let cb_frame = push_frame(&mut graph, site.cb_pc, &cur_regs);
                    let cb_val = emit_inst(
                        &mut graph,
                        bb,
                        site.cb_pc,
                        Op::BytecodeOp {
                            pc: site.cb_pc,
                            dst: Some(site.cb_reg),
                            frame: cb_frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, site.cb_reg, cb_val);
                }
                if site.can_skip_fn {
                    let fn_frame = push_frame(&mut graph, site.fn_pc, &cur_regs);
                    let arr_v = get_reg(&cur_regs, site.arr_reg);
                    let fn_val = emit_inst(
                        &mut graph,
                        bb,
                        site.fn_pc,
                        Op::GetProp {
                            obj: arr_v,
                            name_idx: site.fn_name_idx,
                            ic_idx: site.fn_ic_idx,
                            has_getter: false,
                            is_call_prop: false,
                            frame: fn_frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, site.fn_reg, fn_val);
                }
            }
            // If this PC previously deoptimized, avoid re-speculating: call direct helpers for
            // IC property/method ops instead of `exec_single_op`, and `BytecodeOp` for the rest.
            if graph.deopted_pcs.contains(&pc)
                && !matches!(
                    op,
                    OpCode::Nop
                        | OpCode::Move { .. }
                        | OpCode::LoadSmi { .. }
                        | OpCode::LoadConst { .. }
                        | OpCode::LoadNull { .. }
                        | OpCode::LoadUndef { .. }
                        | OpCode::LoadBool { .. }
                        | OpCode::LoadThis { .. }
                        | OpCode::Jump { .. }
                        | OpCode::LoopBack { .. }
                        | OpCode::JumpIfTrue { .. }
                        | OpCode::JumpIfFalse { .. }
                        | OpCode::JumpIfNullish { .. }
                        | OpCode::JumpIfUndef { .. }
                        | OpCode::Return { .. }
                        | OpCode::Throw { .. }
                        | OpCode::ThrowTypeError { .. }
                        | OpCode::EndFinally { .. }
                        | OpCode::GetIndex { .. }
                        | OpCode::SetIndex { .. }
                )
            {
                let frame = push_frame(&mut graph, pc, &cur_regs);
                match op {
                    OpCode::GetPropIc {
                        dst,
                        obj,
                        name_idx,
                        ic_idx,
                    } => {
                        let obj_v = get_reg(&cur_regs, obj);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::GetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                has_getter: false,
                                is_call_prop: is_call_prop_name(proto, name_idx),
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                    OpCode::SetPropIc {
                        obj,
                        name_idx,
                        val,
                        ic_idx,
                    } => {
                        let obj_v = get_reg(&cur_regs, obj);
                        let val_v = get_reg(&cur_regs, val);
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::SetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                define_own: false,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    }
                    OpCode::DefineOwnPropIc {
                        obj,
                        name_idx,
                        val,
                        ic_idx,
                    } => {
                        let obj_v = get_reg(&cur_regs, obj);
                        let val_v = get_reg(&cur_regs, val);
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::SetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                define_own: true,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    }
                    OpCode::CallMethod {
                        dst,
                        this_reg,
                        callee,
                        base,
                        argc,
                        call_ic_idx,
                    } => {
                        let callee_v = get_reg(&cur_regs, callee);
                        let this_v = get_reg(&cur_regs, this_reg);
                        let args: Box<[ValId]> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::Call {
                                callee: callee_v,
                                this_val: this_v,
                                args,
                                call_ic_idx: Some(u32::from(call_ic_idx)),
                                expected_proto: None,
                                has_own_prop_kind: detect_has_own_prop_kind(
                                    proto, pc, callee, argc,
                                ),
                                pc,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                    _ => {
                        let dst = op_dst_reg(&op);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::BytecodeOp { pc, dst, frame },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        if let Some(d) = dst {
                            set_reg(&mut cur_regs, d, id);
                        }
                        if let OpCode::IteratorNext { val, .. } = op {
                            let val_id = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadReg { reg: val },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            set_reg(&mut cur_regs, val, val_id);
                        }
                    }
                }
                continue;
            }
            match op {
                OpCode::Nop => {}
                OpCode::PushContext { slots: slot_count } if scalar_ctx_slots_count.is_some() => {
                    let sc = scalar_ctx_slots_count.unwrap_or(slot_count) as usize;
                    let undef = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    scalar_ctx_vals = Some(vec![undef; sc]);
                }
                OpCode::PopContext if scalar_ctx_slots_count.is_some() => {
                    scalar_ctx_vals = None;
                }
                OpCode::LoadSmi { dst, val } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(val),
                        Repr::I32,
                        Facts::int32(Some((val as i64, val as i64))),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadConst { dst, idx } => {
                    let id = match proto.constants.get(idx as usize) {
                        Some(Constant::Number(n)) => emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::ConstF64(*n),
                            Repr::F64,
                            Facts::number(),
                        ),
                        Some(Constant::String(_)) => {
                            let str_op = if let Some(bits) = proto
                                .const_str_bits
                                .get(idx as usize)
                                .copied()
                                .filter(|&b| b != 0)
                            {
                                Op::ConstBoxed(bits)
                            } else {
                                Op::LoadConstStr { const_idx: idx }
                            };
                            emit_inst(&mut graph, bb, pc, str_op, Repr::Boxed, Facts::string())
                        }
                        _ => {
                            let frame = push_frame(&mut graph, pc, &cur_regs);
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::BytecodeOp {
                                    pc,
                                    dst: Some(dst),
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            )
                        }
                    };
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadUndef { dst } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadNull { dst } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstNull,
                        Repr::Boxed,
                        Facts::null(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadBool { dst, val } => {
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstBool(val),
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LoadThis { dst } => {
                    let id = emit_inst(&mut graph, bb, pc, Op::This, Repr::Boxed, Facts::unknown());
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::GetGlobal { dst, name_idx } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let is_typeof_target = matches!(
                        code.get(pc as usize + 1),
                        Some(OpCode::Typeof { src, .. }) if *src == dst
                    );
                    let op = Op::GetGlobal {
                        name_idx,
                        allow_missing_for_typeof: is_typeof_target,
                        frame,
                    };
                    let id = emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::SetGlobal { name_idx, src } => {
                    let val = get_reg(&cur_regs, src);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::SetGlobal {
                            name_idx,
                            val,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::LoadCtx { dst, depth, slot } => {
                    if depth == 0
                        && let Some(slots) = scalar_ctx_vals.as_ref()
                        && let Some(&v) = slots.get(slot as usize)
                    {
                        set_reg(&mut cur_regs, dst, v);
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadCtx {
                                depth,
                                slot,
                                checked: false,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                }
                OpCode::LoadCtxChecked {
                    dst, depth, slot, ..
                } => {
                    if depth == 0
                        && let Some(slots) = scalar_ctx_vals.as_ref()
                        && let Some(&v) = slots.get(slot as usize)
                    {
                        set_reg(&mut cur_regs, dst, v);
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadCtx {
                                depth,
                                slot,
                                checked: true,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                }
                OpCode::StoreCtx { depth, slot, src } => {
                    let val = get_reg(&cur_regs, src);
                    if depth == 0
                        && let Some(slots) = scalar_ctx_vals.as_mut()
                        && let Some(slot_v) = slots.get_mut(slot as usize)
                    {
                        *slot_v = val;
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::StoreCtx {
                                depth,
                                slot,
                                val,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    }
                }
                OpCode::StoreCtxChecked {
                    depth, slot, src, ..
                } => {
                    let val = get_reg(&cur_regs, src);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::StoreCtxChecked {
                            depth,
                            slot,
                            val,
                            pc,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::Call {
                    dst,
                    callee,
                    base,
                    argc,
                    call_ic_idx,
                } => {
                    let inlined = if let Some((target_pid, callee_view)) =
                        lookup_mono_js_callee(proto, call_ic_idx, 0, lookup_callee)
                    {
                        let saved_blocks = graph.blocks.len();
                        let saved_insts = graph.blocks[bb.idx()].insts.len();
                        let saved_frames = graph.frames.len();
                        let saved_next_val = graph.next_val;
                        let callee_v = get_reg(&cur_regs, callee);
                        let caller_frame = push_frame(&mut graph, pc, &cur_regs);
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckCallee {
                                callee: callee_v,
                                proto_id: target_pid,
                                frame: caller_frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let this_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::ConstUndef,
                            Repr::Boxed,
                            Facts::undef(),
                        );
                        let args: Vec<ValId> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let caller_fs = graph.frames[caller_frame as usize].clone();
                        if let Some((ret_bb, ret_v)) = inline_straight_line_callee(
                            &mut graph,
                            bb,
                            pc,
                            target_pid,
                            callee_view.proto,
                            Some(callee_v),
                            this_v,
                            &args,
                            Some(caller_fs),
                            scalar_ctx_vals.as_mut(),
                            1,
                            lookup_callee,
                        ) {
                            if ret_bb != bb {
                                bb = ret_bb;
                                val_defs_in_block.clear();
                                scalar_ctx_vals = None;
                            }
                            Some(ret_v)
                        } else {
                            graph.blocks.truncate(saved_blocks);
                            graph.blocks[bb.idx()].insts.truncate(saved_insts);
                            graph.block_mut(bb).term = Terminator::Unreachable;
                            graph.frames.truncate(saved_frames);
                            graph.next_val = saved_next_val;
                            None
                        }
                    } else {
                        None
                    };
                    let inlined = inlined.or_else(|| {
                        let callee_v = get_reg(&cur_regs, callee);
                        let args: Vec<ValId> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let (ret_bb, ret_v) = try_inline_spread_forward_wrapper(
                            &mut graph,
                            bb,
                            pc,
                            proto,
                            call_ic_idx,
                            callee_v,
                            &args,
                            &cur_regs,
                            0,
                            lookup_callee,
                        )
                        .or_else(|| {
                            try_inline_apply_forward_wrapper(
                                &mut graph,
                                bb,
                                pc,
                                proto,
                                call_ic_idx,
                                callee_v,
                                None,
                                &args,
                                &cur_regs,
                                0,
                                lookup_callee,
                            )
                        })?;
                        if ret_bb != bb {
                            bb = ret_bb;
                            val_defs_in_block.clear();
                            scalar_ctx_vals = None;
                        }
                        Some(ret_v)
                    });
                    let ret_v = inlined.unwrap_or_else(|| {
                        let callee_v = get_reg(&cur_regs, callee);
                        let this_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::ConstUndef,
                            Repr::Boxed,
                            Facts::undef(),
                        );
                        let args: Box<[ValId]> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let ic_target =
                            proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target);
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        if let Some(CallTarget::NativeBuiltin { id }) = ic_target
                            && is_direct_native_builtin(id, argc, false)
                        {
                            return emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::DirectNativeCall {
                                    callee: callee_v,
                                    this_val: this_v,
                                    args,
                                    builtin_id: id,
                                    call_ic_idx: Some(u32::from(call_ic_idx)),
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                        }
                        let expected_proto = match ic_target {
                            Some(CallTarget::JsProto { proto_id }) => Some(proto_id),
                            _ => None,
                        };
                        emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::Call {
                                callee: callee_v,
                                this_val: this_v,
                                args,
                                call_ic_idx: Some(u32::from(call_ic_idx)),
                                expected_proto,
                                has_own_prop_kind: 0,
                                pc,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        )
                    });
                    set_reg(&mut cur_regs, dst, ret_v);
                }
                OpCode::CallMethod {
                    dst,
                    this_reg,
                    callee,
                    base,
                    argc,
                    call_ic_idx,
                } => {
                    let inlined = if let Some((target_pid, callee_view)) =
                        lookup_mono_js_callee(proto, call_ic_idx, 0, lookup_callee)
                    {
                        let saved_blocks = graph.blocks.len();
                        let saved_insts = graph.blocks[bb.idx()].insts.len();
                        let saved_frames = graph.frames.len();
                        let saved_next_val = graph.next_val;
                        let callee_v = get_reg(&cur_regs, callee);
                        let caller_frame = push_frame(&mut graph, pc, &cur_regs);
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckCallee {
                                callee: callee_v,
                                proto_id: target_pid,
                                frame: caller_frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let this_v = get_reg(&cur_regs, this_reg);
                        let args: Vec<ValId> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let caller_fs = graph.frames[caller_frame as usize].clone();
                        if let Some((ret_bb, ret_v)) = inline_straight_line_callee(
                            &mut graph,
                            bb,
                            pc,
                            target_pid,
                            callee_view.proto,
                            Some(callee_v),
                            this_v,
                            &args,
                            Some(caller_fs),
                            scalar_ctx_vals.as_mut(),
                            1,
                            lookup_callee,
                        ) {
                            if ret_bb != bb {
                                bb = ret_bb;
                                val_defs_in_block.clear();
                                scalar_ctx_vals = None;
                            }
                            Some(ret_v)
                        } else {
                            graph.blocks.truncate(saved_blocks);
                            graph.blocks[bb.idx()].insts.truncate(saved_insts);
                            graph.block_mut(bb).term = Terminator::Unreachable;
                            graph.frames.truncate(saved_frames);
                            graph.next_val = saved_next_val;
                            None
                        }
                    } else {
                        None
                    };
                    let inlined = inlined.or_else(|| {
                        let callee_v = get_reg(&cur_regs, callee);
                        let args: Vec<ValId> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let (ret_bb, ret_v) = try_inline_spread_forward_wrapper(
                            &mut graph,
                            bb,
                            pc,
                            proto,
                            call_ic_idx,
                            callee_v,
                            &args,
                            &cur_regs,
                            0,
                            lookup_callee,
                        )
                        .or_else(|| {
                            let this_v = get_reg(&cur_regs, this_reg);
                            try_inline_apply_forward_wrapper(
                                &mut graph,
                                bb,
                                pc,
                                proto,
                                call_ic_idx,
                                callee_v,
                                Some(this_v),
                                &args,
                                &cur_regs,
                                0,
                                lookup_callee,
                            )
                        })?;
                        if ret_bb != bb {
                            bb = ret_bb;
                            val_defs_in_block.clear();
                            scalar_ctx_vals = None;
                        }
                        Some(ret_v)
                    });
                    let ret_v = inlined.unwrap_or_else(|| {
                        let callee_v = get_reg(&cur_regs, callee);
                        let this_v = get_reg(&cur_regs, this_reg);
                        let args: Box<[ValId]> =
                            (0..argc).map(|i| get_reg(&cur_regs, base + i)).collect();
                        let ic_target =
                            proto.call_ics.get(call_ic_idx as usize).map(|ic| ic.target);
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        if matches!(
                            ic_target,
                            Some(CallTarget::NativeBuiltin {
                                id: BuiltinId::ArrayPush,
                            })
                        ) && argc == 1
                        {
                            if let Some(ps) = push_sites.iter().copied().find(|s| s.call_pc == pc) {
                                let fn_frame = push_frame(&mut graph, ps.fn_pc, &cur_regs);
                                let _ = emit_inst(
                                    &mut graph,
                                    bb,
                                    pc,
                                    Op::CheckArrayProtoMethod {
                                        arr: this_v,
                                        name_idx: ps.name_idx,
                                        ic_idx: ps.ic_idx,
                                        builtin_id: BuiltinId::ArrayPush.index() as u8,
                                        mono_proto: mono_array_proto_entry(proto, ps.ic_idx),
                                        frame: fn_frame,
                                    },
                                    Repr::Boxed,
                                    Facts::unknown(),
                                );
                            } else {
                                let _ = emit_inst(
                                    &mut graph,
                                    bb,
                                    pc,
                                    Op::CheckArrayMethod {
                                        callee: callee_v,
                                        builtin_id: BuiltinId::ArrayPush.index() as u8,
                                        frame,
                                    },
                                    Repr::Boxed,
                                    Facts::unknown(),
                                );
                            }
                            return emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::ArrayPushOne {
                                    arr: this_v,
                                    val: args[0],
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                        }
                        if let Some(cs) = collection_sites.iter().copied().find(|s| s.call_pc == pc)
                        {
                            // Resume at `cs.fn_pc` on deopt because `GetPropIc` at `fn_pc` was
                            // skipped; resuming at `call_pc` would leave `callee` undefined.
                            let deopt_frame = if cs.builtin_id == super::WEAKMAP_GET_BUILTIN_ID {
                                push_frame(&mut graph, cs.fn_pc, &cur_regs)
                            } else {
                                frame
                            };
                            // Re-verify at `call_pc` in case argument evaluation mutated
                            // Map.prototype / Set.prototype / WeakMap.prototype; GVN removes
                            // this duplicate whenever arguments are pure (e.g. dense GetIndex).
                            let check_id = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CheckCollectionProtoMethod {
                                    recv: this_v,
                                    expected_kind: cs.expected_kind,
                                    holder_idx: cs.holder_idx,
                                    proto_shape: cs.proto_shape,
                                    holder_slot: cs.holder_slot,
                                    builtin_id: cs.builtin_id,
                                    frame: deopt_frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            let arg1 = if cs.builtin_id == super::WEAKMAP_GET_BUILTIN_ID {
                                Some(check_id)
                            } else {
                                args.get(1).copied()
                            };
                            return emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CollectionCall {
                                    recv: this_v,
                                    arg0: args[0],
                                    arg1,
                                    builtin_id: cs.builtin_id,
                                    frame: deopt_frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                        }
                        if let Some(CallTarget::NativeBuiltin { id }) = ic_target
                            && is_direct_native_builtin(id, argc, true)
                        {
                            return emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::DirectNativeCall {
                                    callee: callee_v,
                                    this_val: this_v,
                                    args,
                                    builtin_id: id,
                                    call_ic_idx: Some(u32::from(call_ic_idx)),
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                        }
                        let expected_proto = match ic_target {
                            Some(CallTarget::JsProto { proto_id }) => Some(proto_id),
                            _ => None,
                        };
                        emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::Call {
                                callee: callee_v,
                                this_val: this_v,
                                args,
                                call_ic_idx: Some(u32::from(call_ic_idx)),
                                expected_proto,
                                has_own_prop_kind: detect_has_own_prop_kind(
                                    proto, pc, callee, argc,
                                ),
                                pc,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        )
                    });
                    set_reg(&mut cur_regs, dst, ret_v);
                }
                OpCode::GetSuperPropIc {
                    dst, home, ic_idx, ..
                } => {
                    if let Some(entry) = mono_super_proto_entry(proto, ic_idx)
                        && let Some(guard) = entry.cell.as_ref()
                    {
                        graph.validity_cells.push(guard.clone());
                        let home_v = get_reg(&cur_regs, home);
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::GetSuperProp {
                                home: home_v,
                                pc,
                                dst,
                                expected_shape: entry.receiver_shape.0,
                                expected_proto_idx: entry.expected_proto.map_or(0, |h| h.index()),
                                holder_idx: entry.holder_handle.index(),
                                holder_shape: entry.proto_shape.map(|s| s.0),
                                holder_slot: entry.holder_slot,
                                validity_cell_ptr: guard.version_ptr() as usize,
                                expected_version: guard.version,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::BytecodeOp {
                                pc,
                                dst: Some(dst),
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                }
                OpCode::GetPropIc {
                    dst,
                    obj,
                    name_idx,
                    ic_idx,
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    if is_seq_length_get(proto, name_idx, ic_idx) {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckSeq { obj: obj_v, frame },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let len_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadSeqLen { obj: obj_v, frame },
                            Repr::I32,
                            Facts::int32(Some((0, i32::MAX as i64))),
                        );
                        set_reg(&mut cur_regs, dst, len_v);
                    } else if let Some(entry) = mono_own_inline_entry(proto, ic_idx) {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckShape {
                                obj: obj_v,
                                shape: entry.shape.0,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let val_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadField {
                                obj: obj_v,
                                slot: entry.slot,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, dst, val_v);
                    } else {
                        let poly_entries =
                            collect_poly_get_entries(proto, ic_idx, &mut graph.validity_cells);
                        let use_mega = match proto.ic_slot(ic_idx as usize) {
                            None | Some(IcSlot::Empty) => true,
                            Some(IcSlot::Full(ic)) => {
                                ic.state() == IcState::Megamorphic
                                    || (ic.entries().is_empty() && ic.proto_count() == 0)
                            }
                            Some(IcSlot::MonoOwn(_)) => false,
                        };
                        let is_call_prop = is_call_prop_name(proto, name_idx);
                        let is_fn_own = matches!(
                            proto.ic_slot(ic_idx as usize),
                            Some(IcSlot::Full(ic))
                                if ic.entries().is_empty()
                                    && ic.proto_count() > 0
                                    && ic.proto_entries()[..ic.proto_count()].iter().all(|p_slot| {
                                        matches!(
                                            p_slot.as_ref(),
                                            Some(p)
                                                if p.receiver_kind == HeapKind::Function
                                                    && p.proto_shape.is_none()
                                                    && p.holder_handle.kind() == HeapKind::Function
                                                    && p.getter.is_none()
                                                    && p.is_cell_valid()
                                        )
                                    })
                        );
                        let op = if !poly_entries.is_empty() {
                            let name_atom =
                                mega_prop_atom(proto, name_idx).map_or(0, |atom_id| atom_id + 1);
                            Op::GetPropPoly {
                                obj: obj_v,
                                name_idx,
                                name_atom,
                                ic_idx,
                                entries: poly_entries.into_boxed_slice(),
                                is_call_prop,
                                is_fn_own,
                                frame,
                            }
                        } else if let Some((receiver_kind, holder_idx, proto_shape, holder_slot)) =
                            mono_proto_data_entry(proto, ic_idx)
                        {
                            Op::GetArrayProtoProp {
                                obj: obj_v,
                                receiver_kind,
                                name_idx,
                                ic_idx,
                                holder_idx,
                                proto_shape,
                                holder_slot,
                                frame,
                            }
                        } else if poly_entries.is_empty()
                            && let Some(pic) = proto.lookup_proxy_get_ic(ic_idx)
                        {
                            Op::GetPropProxy {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                handler_shape: pic.handler_shape,
                                trap_slot: pic.trap_slot,
                                trap_proto_id: pic.trap_proto_id,
                                target_shape: pic.target_shape,
                                key_str_bits: pic.key_str_bits,
                                frame,
                            }
                        } else if use_mega && let Some(atom_id) = mega_prop_atom(proto, name_idx) {
                            Op::GetPropMega {
                                obj: obj_v,
                                name_idx,
                                atom_id,
                                ic_idx,
                                is_call_prop,
                                frame,
                            }
                        } else {
                            let has_getter = matches!(
                                proto.ic_slot(ic_idx as usize),
                                Some(IcSlot::Full(ic))
                                    if ic.proto_entries().iter().flatten().any(|p| p.getter.is_some())
                            );
                            Op::GetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                has_getter,
                                is_call_prop,
                                frame,
                            }
                        };
                        let val_v =
                            emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                        set_reg(&mut cur_regs, dst, val_v);
                    }
                }
                OpCode::SetPropIc {
                    obj,
                    name_idx,
                    val,
                    ic_idx,
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    if let Some(entry) = mono_own_inline_entry(proto, ic_idx) {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckShapeWritable {
                                obj: obj_v,
                                shape: entry.shape.0,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::StoreField {
                                obj: obj_v,
                                slot: entry.slot,
                                val: val_v,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    } else {
                        let poly_entries = collect_poly_set_entries(proto, ic_idx);
                        let poly_transitions = collect_poly_set_transitions(
                            proto,
                            ic_idx,
                            &mut graph.validity_cells,
                            true,
                        );
                        let has_transitions = !poly_transitions.is_empty();
                        let is_mega = !has_transitions
                            && poly_entries.is_empty()
                            && matches!(
                                proto.ic_slot(ic_idx as usize),
                                Some(IcSlot::Full(ic)) if ic.state() == IcState::Megamorphic
                            );
                        let op = if (!poly_entries.is_empty() && has_transitions)
                            || poly_transitions.len() >= 2
                            || (!poly_entries.is_empty() && !has_transitions)
                        {
                            Op::SetPropPoly {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                entries: poly_entries.into_boxed_slice(),
                                transitions: poly_transitions.into_boxed_slice(),
                                define_own: false,
                                frame,
                            }
                        } else if is_mega && let Some(atom_id) = mega_prop_atom(proto, name_idx) {
                            Op::SetPropMega {
                                obj: obj_v,
                                name_idx,
                                atom_id,
                                ic_idx,
                                val: val_v,
                                frame,
                            }
                        } else if let Some((
                            old_shape,
                            new_shape,
                            slot,
                            expected_proto_idx,
                            cell_guard,
                        )) = mono_proto_transition(proto, ic_idx)
                        {
                            let (validity_cell_ptr, expected_version) =
                                if let Some(guard) = cell_guard.as_ref() {
                                    graph.validity_cells.push(guard.clone());
                                    (guard.version_ptr() as usize, guard.version)
                                } else {
                                    (0, 0)
                                };
                            Op::SetPropTransition {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                old_shape,
                                new_shape,
                                slot,
                                expected_proto_idx,
                                validity_cell_ptr,
                                expected_version,
                                define_own: false,
                                frame,
                            }
                        } else {
                            Op::SetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                define_own: false,
                                frame,
                            }
                        };
                        let _ = emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                    }
                }
                OpCode::DefineOwnPropIc {
                    obj,
                    name_idx,
                    val,
                    ic_idx,
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let op = if let Some((
                        old_shape,
                        new_shape,
                        slot,
                        expected_proto_idx,
                        _cell_guard,
                    )) = mono_proto_transition(proto, ic_idx)
                        && (slot as usize) < crate::heap::INLINE_PROP_SLOTS
                        && crate::shape::ShapeId(old_shape).is_plain()
                        && crate::shape::ShapeId(new_shape).is_plain()
                    {
                        Op::SetPropTransition {
                            obj: obj_v,
                            name_idx,
                            ic_idx,
                            val: val_v,
                            old_shape,
                            new_shape,
                            slot,
                            expected_proto_idx,
                            validity_cell_ptr: 0,
                            expected_version: 0,
                            define_own: true,
                            frame,
                        }
                    } else {
                        let poly_transitions: Vec<_> = collect_poly_set_transitions(
                            proto,
                            ic_idx,
                            &mut graph.validity_cells,
                            false,
                        )
                        .into_iter()
                        .filter(|t| (t.slot as usize) < crate::heap::INLINE_PROP_SLOTS)
                        .collect();
                        if !poly_transitions.is_empty() {
                            Op::SetPropPoly {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                entries: Box::new([]),
                                transitions: poly_transitions.into_boxed_slice(),
                                define_own: true,
                                frame,
                            }
                        } else {
                            Op::SetProp {
                                obj: obj_v,
                                name_idx,
                                ic_idx,
                                val: val_v,
                                define_own: true,
                                frame,
                            }
                        }
                    };
                    let _ = emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                }
                OpCode::GetPrivate {
                    dst, obj, ic_idx, ..
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let entries = collect_poly_private_entries(proto, ic_idx);
                    let op = if !entries.is_empty() {
                        Op::GetPrivate {
                            obj: obj_v,
                            ic_idx,
                            entries: entries.into_boxed_slice(),
                            pc,
                            dst,
                            frame,
                        }
                    } else {
                        Op::BytecodeOp {
                            pc,
                            dst: Some(dst),
                            frame,
                        }
                    };
                    let val_v = emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                    set_reg(&mut cur_regs, dst, val_v);
                }
                OpCode::SetPrivate {
                    obj, val, ic_idx, ..
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let entries = collect_poly_private_entries(proto, ic_idx);
                    let op = if !entries.is_empty() {
                        Op::SetPrivate {
                            obj: obj_v,
                            val: val_v,
                            ic_idx,
                            entries: entries.into_boxed_slice(),
                            pc,
                            frame,
                        }
                    } else {
                        Op::BytecodeOp {
                            pc,
                            dst: None,
                            frame,
                        }
                    };
                    let _ = emit_inst(&mut graph, bb, pc, op, Repr::Boxed, Facts::unknown());
                }
                OpCode::GetIndex { dst, obj, key } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let key_v = get_reg(&cur_regs, key);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let fb = graph.index_feedback.get(&pc).copied().unwrap_or_default();
                    let is_deopted = graph.deopted_pcs.contains(&pc);
                    let find_inst = |id: ValId| {
                        graph
                            .blocks
                            .iter()
                            .rev()
                            .find_map(|b| b.insts.iter().rev().find(|i| i.id == id))
                    };
                    let is_obj_keys = |id: ValId| {
                        find_inst(id).is_some_and(|def| matches!(def.op, Op::ObjectKeys { .. }))
                    };
                    let key_has_string_fact = !is_deopted
                        && find_inst(key_v).is_some_and(|i| {
                            if i.facts.ty == super::ValueType::String {
                                return true;
                            }
                            match i.op {
                                Op::LoadSeqElement { obj, .. }
                                | Op::GetIndexKeyed { obj, .. }
                                | Op::GetIndexSlow { obj, .. } => is_obj_keys(obj),
                                Op::LoadDenseVecElem { data, .. } => {
                                    find_inst(data).is_some_and(|def| {
                                        matches!(
                                            def.op,
                                            Op::LoadDenseVecDataPtr { obj, .. } if is_obj_keys(obj)
                                        )
                                    })
                                }
                                _ => false,
                            }
                        });
                    let obj_is_object = !is_deopted
                        && find_inst(obj_v).is_some_and(|i| {
                            i.facts.ty == super::ValueType::Object
                                || matches!(i.op, Op::NewObject { .. })
                        });
                    let elem_used_as_arith =
                        [pc as usize + 1, pc as usize + 2]
                            .into_iter()
                            .any(|next_pc| {
                                matches!(
                                    code.get(next_pc),
                                    Some(
                                        OpCode::Add { a, b, .. }
                                            | OpCode::AddInt { a, b, .. }
                                            | OpCode::Sub { a, b, .. }
                                            | OpCode::Mul { a, b, .. }
                                            | OpCode::BitOr { a, b, .. }
                                            | OpCode::BitAnd { a, b, .. }
                                            | OpCode::BitXor { a, b, .. }
                                            | OpCode::Shl { a, b, .. }
                                            | OpCode::Shr { a, b, .. }
                                            | OpCode::UShr { a, b, .. }
                                    ) if *a == dst || *b == dst
                                )
                            });
                    let elem_v =
                        if (fb.has_string_key() && !fb.has_int_key() && !fb.has_other_key())
                            || key_has_string_fact
                            || (obj_is_object
                                && !fb.has_int_key()
                                && !fb.has_other_key()
                                && !fb.seq_failed())
                        {
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::GetIndexKeyed {
                                    obj: obj_v,
                                    key: key_v,
                                    for_in_slot: None,
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            )
                        } else if fb.has_other_key()
                            || fb.has_string_key()
                            || fb.seq_failed()
                            || (is_deopted && fb.is_empty())
                        {
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::GetIndexSlow {
                                    obj: obj_v,
                                    key: key_v,
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            )
                        } else if !is_deopted && fb.is_empty() && elem_used_as_arith {
                            let _ = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CheckDenseVecArray { obj: obj_v, frame },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            let len_v = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadDenseVecLen { obj: obj_v, frame },
                                Repr::I32,
                                Facts::int32(Some((0, i32::MAX as i64))),
                            );
                            let data_v = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadDenseVecDataPtr { obj: obj_v, frame },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            let _ = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CheckBounds {
                                    idx: key_v,
                                    len: len_v,
                                    frame,
                                },
                                Repr::I32,
                                Facts::int32(None),
                            );
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadDenseVecElem {
                                    data: data_v,
                                    idx: key_v,
                                    frame,
                                },
                                Repr::I32,
                                Facts::int32(None),
                            )
                        } else {
                            let _ = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CheckSeq { obj: obj_v, frame },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            let len_v = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadSeqLen { obj: obj_v, frame },
                                Repr::I32,
                                Facts::int32(Some((0, i32::MAX as i64))),
                            );
                            let data_v = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadSeqDataPtr { obj: obj_v, frame },
                                Repr::Boxed,
                                Facts::unknown(),
                            );
                            let tag_v = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadSeqTag { obj: obj_v },
                                Repr::U32,
                                Facts::unknown(),
                            );
                            let _ = emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::CheckBounds {
                                    idx: key_v,
                                    len: len_v,
                                    frame,
                                },
                                Repr::I32,
                                Facts::int32(None),
                            );
                            emit_inst(
                                &mut graph,
                                bb,
                                pc,
                                Op::LoadSeqElement {
                                    obj: obj_v,
                                    data: data_v,
                                    tag: tag_v,
                                    idx: key_v,
                                    frame,
                                },
                                Repr::Boxed,
                                Facts::unknown(),
                            )
                        };
                    set_reg(&mut cur_regs, dst, elem_v);
                }
                OpCode::SetIndex { obj, key, val } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let key_v = get_reg(&cur_regs, key);
                    let val_v = get_reg(&cur_regs, val);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let fb = graph.index_feedback.get(&pc).copied().unwrap_or_default();
                    let is_deopted = graph.deopted_pcs.contains(&pc);
                    if fb.has_other_obj()
                        || fb.has_other_key()
                        || fb.has_string_key()
                        || fb.seq_failed()
                        || (is_deopted && fb.is_empty())
                    {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::BytecodeOp {
                                pc,
                                dst: None,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    } else {
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckSeq { obj: obj_v, frame },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let len_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadSeqLen { obj: obj_v, frame },
                            Repr::I32,
                            Facts::int32(Some((0, i32::MAX as i64))),
                        );
                        let data_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadSeqDataPtr { obj: obj_v, frame },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let tag_v = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadSeqTag { obj: obj_v },
                            Repr::U32,
                            Facts::unknown(),
                        );
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::CheckBounds {
                                idx: key_v,
                                len: len_v,
                                frame,
                            },
                            Repr::I32,
                            Facts::int32(None),
                        );
                        let _ = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::StoreSeqElement {
                                obj: obj_v,
                                data: data_v,
                                tag: tag_v,
                                idx: key_v,
                                val: val_v,
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                    }
                }
                OpCode::Move { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    set_reg(&mut cur_regs, dst, v);
                }
                OpCode::IncLocal { dst } => {
                    let cur = get_reg(&cur_regs, dst);
                    let one = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(1),
                        Repr::I32,
                        Facts::int32(Some((1, 1))),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ArithI32 {
                            op: ArithOp::Add,
                            lhs: cur,
                            rhs: Some(one),
                            no_overflow: false,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::DecLocal { dst } => {
                    let cur = get_reg(&cur_regs, dst);
                    let one = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstI32(1),
                        Repr::I32,
                        Facts::int32(Some((1, 1))),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ArithI32 {
                            op: ArithOp::Sub,
                            lhs: cur,
                            rhs: Some(one),
                            no_overflow: false,
                            frame,
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::AddInt { dst, a, b } | OpCode::Add { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Add, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Sub { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Sub, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Mul { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Mul, a, Some(b), &cur_regs);
                    val_defs_in_block.insert(id, graph.block(bb).insts.len() - 1);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Div { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Div, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Mod { dst, a, b } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Mod, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Neg { dst, src } => {
                    let id =
                        emit_generic_arith(&mut graph, bb, pc, ArithOp::Neg, src, None, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Pos { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::GenericToNumeric { src: v, frame },
                        Repr::Boxed,
                        Facts::number(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitOr { dst, a, b } => {
                    let va = get_reg(&cur_regs, a);
                    let vb = get_reg(&cur_regs, b);
                    let _ = push_frame(&mut graph, pc, &cur_regs);
                    // Recognize `(lhs op rhs) | 0` for Add/Sub/Mul as wrapping i32.
                    if let Some(wrap_id) =
                        try_fold_wrap_i32(&mut graph, bb, pc, va, vb, &val_defs_in_block)
                    {
                        set_reg(&mut cur_regs, dst, wrap_id);
                    } else {
                        let frame = push_frame(&mut graph, pc, &cur_regs);
                        let id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::GenericBit {
                                op: BitOp::Or,
                                lhs: va,
                                rhs: Some(vb),
                                frame,
                            },
                            Repr::I32,
                            Facts::int32(None),
                        );
                        set_reg(&mut cur_regs, dst, id);
                    }
                }
                OpCode::BitAnd { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::And, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitXor { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Xor, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Shl { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Shl, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Shr { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::Shr, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::UShr { dst, a, b } => {
                    let id =
                        emit_generic_bit(&mut graph, bb, pc, BitOp::UShr, a, Some(b), &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BitNot { dst, src } => {
                    let id = emit_generic_bit(&mut graph, bb, pc, BitOp::Not, src, None, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Not { dst, src } => {
                    let v = get_reg(&cur_regs, src);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::NotBool(v),
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LessInt { dst, a, b } | OpCode::Lt { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Lt, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::LtEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Le, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Gt { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Gt, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::GtEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Ge, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::EqEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Eq, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::BangEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::Ne, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::StrictEq { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::StrictEq, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::StrictNe { dst, a, b } => {
                    let id = emit_cmp(&mut graph, bb, pc, CmpKind::StrictNe, a, b, &cur_regs);
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::Jump { target } | OpCode::LoopBack { target } => {
                    if let Some(&tbb) = pc_to_block.get(&target) {
                        graph.block_mut(bb).term = Terminator::Jump(tbb);
                        block_terminated = true;
                    }
                }
                OpCode::JumpIfTrue { cond, target } => {
                    let c = get_reg(&cur_regs, cond);
                    let then_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let else_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::JumpIfFalse { cond, target } => {
                    let c = get_reg(&cur_regs, cond);
                    let else_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let then_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::JumpIfUndef { val, target } => {
                    let v = get_reg(&cur_regs, val);
                    let undef = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let cond = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: undef,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let then_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let else_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::JumpIfNullish { val, target } => {
                    let v = get_reg(&cur_regs, val);
                    let undef = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    let null_v = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ConstNull,
                        Repr::Boxed,
                        Facts::null(),
                    );
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let is_undef = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: undef,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let is_null = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: null_v,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let is_nullish = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::BitI32 {
                            op: BitOp::Or,
                            lhs: is_undef,
                            rhs: Some(is_null),
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    let then_bb = pc_to_block.get(&target).copied().unwrap_or(bb);
                    let else_bb = pc_to_block.get(&end).copied().unwrap_or(bb);
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: is_nullish,
                        then_bb,
                        else_bb,
                    };
                    block_terminated = true;
                }
                OpCode::Return { src } => {
                    let v = get_reg(&cur_regs, src);
                    graph.block_mut(bb).term = Terminator::Return(v);
                    block_terminated = true;
                }
                OpCode::Throw { .. } | OpCode::ThrowTypeError { .. } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ColdThrow { pc, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    graph.block_mut(bb).term = Terminator::Unreachable;
                    block_terminated = true;
                }
                OpCode::NewObject { dst } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::NewObject { frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::NewArray { dst, start, count } => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = if count <= 8 {
                        let elems: Vec<ValId> =
                            (0..count).map(|i| get_reg(&cur_regs, start + i)).collect();
                        emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::NewArray {
                                elems: elems.into_boxed_slice(),
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        )
                    } else {
                        emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::BytecodeOp {
                                pc,
                                dst: Some(dst),
                                frame,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        )
                    };
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::PushTry {
                    catch_target,
                    catch_reg,
                    finally_target,
                } => {
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::PushTry {
                            catch_target,
                            catch_reg,
                            finally_target,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::PopTry => {
                    let _ = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::PopTry,
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
                OpCode::Typeof { dst, src } => {
                    let val = get_reg(&cur_regs, src);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::Typeof { val },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::In { dst, a, b } => {
                    let key_v = get_reg(&cur_regs, a);
                    let obj_v = get_reg(&cur_regs, b);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::HasProp {
                            key: key_v,
                            obj: obj_v,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                OpCode::ObjectKeys { dst, obj, snap } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let keys_id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ObjectKeys { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts {
                            ty: super::ValueType::Array,
                            ..Facts::unknown()
                        },
                    );
                    set_reg(&mut cur_regs, dst, keys_id);
                    if snap != u16::MAX {
                        let snap_shape = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::ForInSnapShape {
                                obj: obj_v,
                                keys: keys_id,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        let snap_packed = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::ForInSnapPacked {
                                obj: obj_v,
                                keys: keys_id,
                            },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, snap, snap_shape);
                        set_reg(&mut cur_regs, snap + 1, snap_packed);
                    }
                }
                OpCode::ForInHasKey {
                    dst,
                    obj,
                    snap,
                    key,
                } => {
                    let obj_v = get_reg(&cur_regs, obj);
                    let key_v = get_reg(&cur_regs, key);
                    let snap_vals = if snap == u16::MAX {
                        None
                    } else {
                        Some((get_reg(&cur_regs, snap), get_reg(&cur_regs, snap + 1)))
                    };
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::ForInHasKey {
                            obj: obj_v,
                            key: key_v,
                            snap: snap_vals,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut cur_regs, dst, id);
                }
                other => {
                    let frame = push_frame(&mut graph, pc, &cur_regs);
                    let dst = op_dst_reg(&other);
                    let id = emit_inst(
                        &mut graph,
                        bb,
                        pc,
                        Op::BytecodeOp { pc, dst, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    if let Some(d) = dst {
                        set_reg(&mut cur_regs, d, id);
                    }
                    if let OpCode::IteratorNext { val, .. } = op {
                        let val_id = emit_inst(
                            &mut graph,
                            bb,
                            pc,
                            Op::LoadReg { reg: val },
                            Repr::Boxed,
                            Facts::unknown(),
                        );
                        set_reg(&mut cur_regs, val, val_id);
                    }
                }
            }
        }

        if !block_terminated
            && end < code_len
            && let Some(&next_bb) = pc_to_block.get(&end)
        {
            graph.block_mut(bb).term = Terminator::Jump(next_bb);
        }
        if bb.idx() >= reg_out.len() {
            reg_out.resize_with(bb.idx() + 1, Vec::new);
        }
        if bb.idx() != bi {
            reg_out[bi] = cur_regs.clone();
        }
        reg_out[bb.idx()] = cur_regs;
    }

    // 6. Wire OSR entry block (if any) BEFORE populating Phi arguments so unreachable
    // pre-OSR predecessors (such as `bb0`) are excluded from reachable Phis.
    if let Some(entry_pc) = osr_entry
        && let Some(&target_bb) = pc_to_block.get(&entry_pc)
        && target_bb.idx() > 0
    {
        let osr_bb = graph.add_block(entry_pc);
        let mut load_vals = Vec::with_capacity(reg_count);
        for r in 0..reg_count {
            let id = emit_inst(
                &mut graph,
                osr_bb,
                entry_pc,
                Op::LoadReg { reg: r as u16 },
                Repr::Boxed,
                Facts::unknown(),
            );
            load_vals.push(id);
        }
        graph.block_mut(osr_bb).term = Terminator::Jump(target_bb);
        if osr_bb.idx() >= reg_out.len() {
            reg_out.resize_with(osr_bb.idx() + 1, Vec::new);
        }
        reg_out[osr_bb.idx()] = load_vals;
        graph.entry = osr_bb;
    }

    graph.rebuild_preds();
    let reachable: HashSet<BlockId> = super::DomTree::compute(&graph).rpo.into_iter().collect();

    // 7. Populate incoming Phi arguments from reachable predecessors only.
    // Note: blocks synthesized by `emit_array_cb_loop` already carry complete phi args.
    for block in graph.blocks.iter_mut().take(num_blocks) {
        if !reachable.contains(&block.id) {
            continue;
        }
        let block_preds = block.preds.clone();
        for phi in &mut block.phis {
            let r = phi.reg as usize;
            phi.args.clear();
            for &p in &block_preds {
                if reachable.contains(&p)
                    && let Some(&val) = reg_out[p.idx()].get(r)
                {
                    phi.args.push((p, val));
                }
            }
        }
    }

    Ok(graph)
}

#[allow(clippy::too_many_arguments)]
fn inline_straight_line_callee<'a>(
    graph: &mut OptGraph,
    entry_bb: BlockId,
    caller_pc: u32,
    callee_proto_id: u32,
    callee: &FunctionProto,
    callee_val: Option<ValId>,
    this_val: ValId,
    args: &[ValId],
    caller_fs: Option<FrameState>,
    mut scalar_ctx: Option<&mut Vec<ValId>>,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(BlockId, ValId)> {
    let len = callee.code.len();
    let is_multiblock = callee.code.iter().enumerate().any(|(i, op)| match op {
        OpCode::Jump { .. }
        | OpCode::JumpIfTrue { .. }
        | OpCode::JumpIfFalse { .. }
        | OpCode::JumpIfNullish { .. }
        | OpCode::JumpIfUndef { .. } => true,
        OpCode::Return { .. } => i + 1 != len,
        _ => false,
    });
    if is_multiblock {
        return inline_multiblock_callee(
            graph,
            entry_bb,
            caller_pc,
            callee_proto_id,
            callee,
            callee_val,
            this_val,
            args,
            caller_fs,
            depth,
            lookup_callee,
        );
    }
    let mut bb = entry_bb;
    let reg_count = callee.reg_count as usize;
    let callee_ctx_id = callee_val
        .filter(|_| proto_has_inline_ctx_ops(callee))
        .map(|func| {
            emit_inst(
                graph,
                bb,
                caller_pc,
                Op::LoadFnCtx { func },
                Repr::I32,
                Facts::int32(None),
            )
        });
    let undef = emit_inst(
        graph,
        bb,
        caller_pc,
        Op::ConstUndef,
        Repr::Boxed,
        Facts::undef(),
    );
    let mut regs: Vec<ValId> = vec![undef; reg_count];
    for (i, &arg) in args.iter().enumerate() {
        if i < reg_count {
            regs[i] = arg;
        }
    }
    let mut ret_val: Option<ValId> = None;

    let make_frame = |graph: &mut OptGraph, pc: u32, regs: &[ValId]| -> u32 {
        let live_regs: Vec<(u16, ValId)> = regs
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u16, v))
            .collect();
        graph.add_frame(FrameState {
            proto_id: callee_proto_id,
            pc,
            live_regs,
            caller: caller_fs.clone().map(Box::new),
        })
    };

    for (i, &op) in callee.code.iter().enumerate() {
        let pc = i as u32;
        match op {
            OpCode::Nop => {}
            OpCode::LoadSmi { dst, val } => {
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstI32(val),
                    Repr::I32,
                    Facts::int32(Some((val as i64, val as i64))),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadConst { dst, idx } => {
                let id = match callee.constants.get(idx as usize) {
                    Some(Constant::Number(n)) => emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::ConstF64(*n),
                        Repr::F64,
                        Facts::number(),
                    ),
                    Some(Constant::String(_)) => {
                        let str_op = if let Some(bits) = callee
                            .const_str_bits
                            .get(idx as usize)
                            .copied()
                            .filter(|&b| b != 0)
                        {
                            Op::ConstBoxed(bits)
                        } else {
                            Op::LoadConstStr { const_idx: idx }
                        };
                        emit_inst(graph, bb, caller_pc, str_op, Repr::Boxed, Facts::string())
                    }
                    _ => return None,
                };
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadUndef { dst } => {
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstUndef,
                    Repr::Boxed,
                    Facts::undef(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadNull { dst } => {
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstNull,
                    Repr::Boxed,
                    Facts::null(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadBool { dst, val } => {
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstBool(val),
                    Repr::Bool,
                    Facts::boolean(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadThis { dst } => {
                set_reg(&mut regs, dst, this_val);
            }
            OpCode::Move { dst, src } => {
                let v = get_reg(&regs, src);
                set_reg(&mut regs, dst, v);
            }
            OpCode::GetGlobal { dst, name_idx } => {
                let frame = make_frame(graph, pc, &regs);
                let is_typeof_target = matches!(
                    callee.code.get(pc as usize + 1),
                    Some(OpCode::Typeof { src, .. }) if *src == dst
                );
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GetGlobal {
                        name_idx,
                        allow_missing_for_typeof: is_typeof_target,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::LoadCtx { dst, depth, slot } => {
                if let Some(ctx_id) = callee_ctx_id {
                    let frame = make_frame(graph, pc, &regs);
                    let id = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadCtxFrom {
                            ctx_id,
                            depth,
                            slot,
                            checked: false,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut regs, dst, id);
                } else if depth == 0
                    && let Some(slots) = scalar_ctx.as_deref()
                    && let Some(&v) = slots.get(slot as usize)
                {
                    set_reg(&mut regs, dst, v);
                } else {
                    let frame = make_frame(graph, pc, &regs);
                    let id = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadCtx {
                            depth,
                            slot,
                            checked: false,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut regs, dst, id);
                }
            }
            OpCode::LoadCtxChecked {
                dst, depth, slot, ..
            } => {
                if let Some(ctx_id) = callee_ctx_id {
                    let frame = make_frame(graph, pc, &regs);
                    let id = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadCtxFrom {
                            ctx_id,
                            depth,
                            slot,
                            checked: true,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut regs, dst, id);
                } else if depth == 0
                    && let Some(slots) = scalar_ctx.as_deref()
                    && let Some(&v) = slots.get(slot as usize)
                {
                    set_reg(&mut regs, dst, v);
                } else {
                    let frame = make_frame(graph, pc, &regs);
                    let id = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadCtx {
                            depth,
                            slot,
                            checked: true,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut regs, dst, id);
                }
            }
            OpCode::StoreCtx { depth, slot, src } => {
                let val = get_reg(&regs, src);
                if let Some(ctx_id) = callee_ctx_id {
                    let frame = make_frame(graph, pc, &regs);
                    let _ = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::StoreCtxFrom {
                            ctx_id,
                            depth,
                            slot,
                            val,
                            checked: false,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                } else if depth == 0
                    && let Some(slots) = scalar_ctx.as_deref_mut()
                    && let Some(slot_v) = slots.get_mut(slot as usize)
                {
                    *slot_v = val;
                } else {
                    let frame = make_frame(graph, pc, &regs);
                    let _ = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::StoreCtx {
                            depth,
                            slot,
                            val,
                            frame,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                }
            }
            OpCode::StoreCtxChecked {
                depth, slot, src, ..
            } => {
                let val = get_reg(&regs, src);
                let ctx_id = callee_ctx_id?;
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::StoreCtxFrom {
                        ctx_id,
                        depth,
                        slot,
                        val,
                        checked: true,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            OpCode::GetPropIc {
                dst,
                obj,
                name_idx,
                ic_idx,
            } => {
                let obj_v = get_reg(&regs, obj);
                let frame = make_frame(graph, pc, &regs);
                if is_seq_length_get(callee, name_idx, ic_idx) {
                    let _ = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::CheckSeq { obj: obj_v, frame },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    let len = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadSeqLen { obj: obj_v, frame },
                        Repr::I32,
                        Facts::int32(Some((0, i32::MAX as i64))),
                    );
                    set_reg(&mut regs, dst, len);
                } else {
                    let entry = mono_own_inline_entry(callee, ic_idx)?;
                    let _ = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::CheckShape {
                            obj: obj_v,
                            shape: entry.shape.0,
                            frame,
                        },
                        Repr::Boxed,
                        Facts {
                            ty: super::ValueType::Object,
                            shape: Some(entry.shape.0),
                            callee_proto: None,
                            dense_array: false,
                            ta_kind: None,
                            range: None,
                        },
                    );
                    let loaded = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::LoadField {
                            obj: obj_v,
                            slot: entry.slot,
                        },
                        Repr::Boxed,
                        Facts::unknown(),
                    );
                    set_reg(&mut regs, dst, loaded);
                }
            }
            OpCode::GetPrivate {
                dst, obj, ic_idx, ..
            } => {
                let entries = collect_poly_private_entries(callee, ic_idx);
                if entries.is_empty() {
                    return None;
                }
                let obj_v = get_reg(&regs, obj);
                let frame = make_frame(graph, pc, &regs);
                let val_v = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GetPrivate {
                        obj: obj_v,
                        ic_idx,
                        entries: entries.into_boxed_slice(),
                        pc,
                        dst,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, val_v);
            }
            OpCode::GetSuperPropIc {
                dst, home, ic_idx, ..
            } => {
                let entry = mono_super_proto_entry(callee, ic_idx)?;
                let guard = entry.cell.as_ref()?;
                graph.validity_cells.push(guard.clone());
                let home_v = get_reg(&regs, home);
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GetSuperProp {
                        home: home_v,
                        pc,
                        dst,
                        expected_shape: entry.receiver_shape.0,
                        expected_proto_idx: entry.expected_proto.map_or(0, |h| h.index()),
                        holder_idx: entry.holder_handle.index(),
                        holder_shape: entry.proto_shape.map(|s| s.0),
                        holder_slot: entry.holder_slot,
                        validity_cell_ptr: guard.version_ptr() as usize,
                        expected_version: guard.version,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::SetPrivate {
                obj, val, ic_idx, ..
            } => {
                let entries = collect_poly_private_entries(callee, ic_idx);
                if entries.is_empty() {
                    return None;
                }
                let obj_v = get_reg(&regs, obj);
                let val_v = get_reg(&regs, val);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::SetPrivate {
                        obj: obj_v,
                        val: val_v,
                        ic_idx,
                        entries: entries.into_boxed_slice(),
                        pc,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            OpCode::ToNumeric { dst, src } => {
                let s = get_reg(&regs, src);
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckNumber { val: s, frame },
                    Repr::Boxed,
                    Facts::number(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::SetPropIc {
                obj, ic_idx, val, ..
            } => {
                let entry = mono_own_inline_entry(callee, ic_idx)?;
                let obj_v = get_reg(&regs, obj);
                let val_v = get_reg(&regs, val);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckShapeWritable {
                        obj: obj_v,
                        shape: entry.shape.0,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::StoreField {
                        obj: obj_v,
                        slot: entry.slot,
                        val: val_v,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            OpCode::GetIndex { dst, obj, key } => {
                let obj_v = get_reg(&regs, obj);
                let key_v = get_reg(&regs, key);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckSeq { obj: obj_v, frame },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let len = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::LoadSeqLen { obj: obj_v, frame },
                    Repr::I32,
                    Facts::int32(Some((0, i32::MAX as i64))),
                );
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckBounds {
                        idx: key_v,
                        len,
                        frame,
                    },
                    Repr::I32,
                    Facts::int32(None),
                );
                let data = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::LoadSeqDataPtr { obj: obj_v, frame },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let tag = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::LoadSeqTag { obj: obj_v },
                    Repr::I32,
                    Facts::int32(None),
                );
                let elem = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::LoadSeqElement {
                        obj: obj_v,
                        data,
                        tag,
                        idx: key_v,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, elem);
            }
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Add,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Sub { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Sub,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Mul { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Mul,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Div { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Div,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Mod { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Mod,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::IncLocal { dst } => {
                let one = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstI32(1),
                    Repr::I32,
                    Facts::int32(Some((1, 1))),
                );
                let lhs = get_reg(&regs, dst);
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Add,
                        lhs,
                        rhs: Some(one),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::DecLocal { dst } => {
                let one = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::ConstI32(1),
                    Repr::I32,
                    Facts::int32(Some((1, 1))),
                );
                let lhs = get_reg(&regs, dst);
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Sub,
                        lhs,
                        rhs: Some(one),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Neg { dst, src } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericArith {
                        op: ArithOp::Neg,
                        lhs: get_reg(&regs, src),
                        rhs: None,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Pos { dst, src } => {
                let s = get_reg(&regs, src);
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericToNumeric { src: s, frame },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::BitAnd { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::And,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::BitOr { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::Or,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::BitXor { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::Xor,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Shl { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::Shl,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Shr { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::Shr,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::UShr { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::UShr,
                        lhs: get_reg(&regs, a),
                        rhs: Some(get_reg(&regs, b)),
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::BitNot { dst, src } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GenericBit {
                        op: BitOp::Not,
                        lhs: get_reg(&regs, src),
                        rhs: None,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Not { dst, src } => {
                let s = get_reg(&regs, src);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::NotBool(s),
                    Repr::Bool,
                    Facts::boolean(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::Lt { dst, a, b } | OpCode::LessInt { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Lt, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::LtEq { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Le, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::Gt { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Gt, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::GtEq { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Ge, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::EqEq { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Eq, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::BangEq { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_cmp_frame(graph, bb, caller_pc, CmpKind::Ne, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::StrictEq { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id =
                    emit_cmp_frame(graph, bb, caller_pc, CmpKind::StrictEq, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::StrictNe { dst, a, b } => {
                let frame = make_frame(graph, pc, &regs);
                let id =
                    emit_cmp_frame(graph, bb, caller_pc, CmpKind::StrictNe, a, b, &regs, frame);
                set_reg(&mut regs, dst, id);
            }
            OpCode::NewObject { dst } => {
                let frame = make_frame(graph, pc, &regs);
                let id = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::NewObject { frame },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, id);
            }
            OpCode::DefineOwnPropIc {
                obj,
                name_idx,
                val,
                ic_idx,
            } => {
                let (old_shape, new_shape, slot, expected_proto_idx, _cell_guard) =
                    mono_proto_transition(callee, ic_idx)?;
                if (slot as usize) >= crate::heap::INLINE_PROP_SLOTS
                    || !crate::shape::ShapeId(old_shape).is_plain()
                    || !crate::shape::ShapeId(new_shape).is_plain()
                {
                    return None;
                }
                let obj_v = get_reg(&regs, obj);
                let val_v = get_reg(&regs, val);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::SetPropTransition {
                        obj: obj_v,
                        name_idx,
                        ic_idx,
                        val: val_v,
                        old_shape,
                        new_shape,
                        slot,
                        expected_proto_idx,
                        validity_cell_ptr: 0,
                        expected_version: 0,
                        define_own: true,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            OpCode::Call {
                dst,
                callee: c_reg,
                base,
                argc,
                call_ic_idx,
            } => {
                let (pid, nested) =
                    lookup_mono_js_callee(callee, call_ic_idx, depth, lookup_callee)?;
                let cv = get_reg(&regs, c_reg);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckCallee {
                        callee: cv,
                        proto_id: pid,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let nested_args: Vec<ValId> = (0..argc).map(|k| get_reg(&regs, base + k)).collect();
                let nested_fs = graph.frames[frame as usize].clone();
                let (next_bb, rv) = inline_straight_line_callee(
                    graph,
                    bb,
                    caller_pc,
                    pid,
                    nested.proto,
                    Some(cv),
                    undef,
                    &nested_args,
                    Some(nested_fs),
                    None,
                    depth + 1,
                    lookup_callee,
                )?;
                bb = next_bb;
                set_reg(&mut regs, dst, rv);
            }
            OpCode::CallMethod {
                dst,
                this_reg,
                callee: c_reg,
                base,
                argc,
                call_ic_idx,
            } => {
                let (pid, nested) =
                    lookup_mono_js_callee(callee, call_ic_idx, depth, lookup_callee)?;
                let cv = get_reg(&regs, c_reg);
                let frame = make_frame(graph, pc, &regs);
                let _ = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::CheckCallee {
                        callee: cv,
                        proto_id: pid,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let tv = get_reg(&regs, this_reg);
                let nested_args: Vec<ValId> = (0..argc).map(|k| get_reg(&regs, base + k)).collect();
                let nested_fs = graph.frames[frame as usize].clone();
                let (next_bb, rv) = inline_straight_line_callee(
                    graph,
                    bb,
                    caller_pc,
                    pid,
                    nested.proto,
                    Some(cv),
                    tv,
                    &nested_args,
                    Some(nested_fs),
                    None,
                    depth + 1,
                    lookup_callee,
                )?;
                bb = next_bb;
                set_reg(&mut regs, dst, rv);
            }
            OpCode::Return { src } => {
                ret_val = Some(get_reg(&regs, src));
            }
            _ => return None,
        }
    }
    ret_val.map(|v| (bb, v))
}

/// Inlines a small callee (<= `MAX_INLINE_MULTIBLOCK_LEN` bytecodes, no loops, no try/with)
/// containing forward branches and/or multiple `Return`s by creating a `join_bb` with a
/// single return `Phi`.
#[allow(clippy::too_many_arguments)]
fn inline_multiblock_callee<'a>(
    graph: &mut OptGraph,
    entry_bb: BlockId,
    caller_pc: u32,
    callee_proto_id: u32,
    callee: &FunctionProto,
    callee_val: Option<ValId>,
    this_val: ValId,
    args: &[ValId],
    caller_fs: Option<FrameState>,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(BlockId, ValId)> {
    let code = &callee.code;
    let len = code.len();
    if len == 0 || len > MAX_INLINE_MULTIBLOCK_LEN {
        return None;
    }

    // Collect basic-block leaders inside the callee.
    let mut leaders: Vec<usize> = vec![0];
    for (i, op) in code.iter().enumerate() {
        match *op {
            OpCode::Jump { target } => {
                let t = target as usize;
                if t <= i || t >= len {
                    return None;
                }
                leaders.push(t);
                if i + 1 < len {
                    leaders.push(i + 1);
                }
            }
            OpCode::JumpIfTrue { target, .. }
            | OpCode::JumpIfFalse { target, .. }
            | OpCode::JumpIfNullish { target, .. }
            | OpCode::JumpIfUndef { target, .. } => {
                let t = target as usize;
                if t <= i || t >= len {
                    return None;
                }
                leaders.push(t);
                if i + 1 < len {
                    leaders.push(i + 1);
                }
            }
            OpCode::Return { .. } if i + 1 < len => {
                leaders.push(i + 1);
            }
            _ => {}
        }
    }
    leaders.sort_unstable();
    leaders.dedup();

    let n_blks = leaders.len();
    let mut leader_to_idx: HashMap<usize, usize> = HashMap::with_capacity(n_blks);
    let mut blk_ids: Vec<BlockId> = Vec::with_capacity(n_blks);
    for (bi, &start_pc) in leaders.iter().enumerate() {
        leader_to_idx.insert(start_pc, bi);
        blk_ids.push(graph.add_block(caller_pc));
    }
    let join_bb = graph.add_block(caller_pc);

    let reg_count = callee.reg_count as usize;
    let undef = emit_inst(
        graph,
        entry_bb,
        caller_pc,
        Op::ConstUndef,
        Repr::Boxed,
        Facts::undef(),
    );
    let callee_ctx_id = callee_val
        .filter(|_| proto_has_inline_ctx_ops(callee))
        .map(|func| {
            emit_inst(
                graph,
                entry_bb,
                caller_pc,
                Op::LoadFnCtx { func },
                Repr::I32,
                Facts::int32(None),
            )
        });
    let mut entry_regs: Vec<ValId> = vec![undef; reg_count];
    for (i, &arg) in args.iter().enumerate() {
        if i < reg_count {
            entry_regs[i] = arg;
        }
    }
    graph.block_mut(entry_bb).term = Terminator::Jump(blk_ids[0]);

    let mut incoming: Vec<Vec<(BlockId, Vec<ValId>)>> = vec![Vec::new(); n_blks];
    incoming[0].push((entry_bb, entry_regs));
    let mut return_edges: Vec<(BlockId, ValId)> = Vec::new();

    let make_frame = |graph: &mut OptGraph, pc: u32, regs: &[ValId]| -> u32 {
        let live_regs: Vec<(u16, ValId)> = regs
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u16, v))
            .collect();
        graph.add_frame(FrameState {
            proto_id: callee_proto_id,
            pc,
            live_regs,
            caller: caller_fs.clone().map(Box::new),
        })
    };

    for bi in 0..n_blks {
        let start = leaders[bi];
        let end = leaders.get(bi + 1).copied().unwrap_or(len);
        let preds = std::mem::take(&mut incoming[bi]);
        if preds.is_empty() {
            continue;
        }
        let mut bb = blk_ids[bi];
        let mut regs: Vec<ValId> = if preds.len() == 1 {
            preds[0].1.clone()
        } else {
            let mut merged = Vec::with_capacity(reg_count);
            for r in 0..reg_count {
                let first = preds[0].1[r];
                if preds.iter().all(|(_, pr)| pr[r] == first) {
                    merged.push(first);
                } else {
                    let phi_id = graph.fresh_val();
                    let phi_args: Vec<(BlockId, ValId)> =
                        preds.iter().map(|(pb, pr)| (*pb, pr[r])).collect();
                    graph.block_mut(bb).phis.push(super::Phi {
                        id: phi_id,
                        reg: r as u16,
                        repr: Repr::Boxed,
                        facts: Facts::unknown(),
                        args: phi_args,
                    });
                    merged.push(phi_id);
                }
            }
            merged
        };

        let mut terminated = false;
        for i in start..end {
            let pc = i as u32;
            let op = code[i];
            if let Some(end_pc) = match_private_brand_check(callee, i) {
                let OpCode::GetPrivate {
                    dst, obj, ic_idx, ..
                } = op
                else {
                    return None;
                };
                let entries = collect_poly_private_entries(callee, ic_idx);
                let obj_v = get_reg(&regs, obj);
                let frame = make_frame(graph, pc, &regs);
                let val_v = emit_inst(
                    graph,
                    bb,
                    caller_pc,
                    Op::GetPrivate {
                        obj: obj_v,
                        ic_idx,
                        entries: entries.into_boxed_slice(),
                        pc,
                        dst,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut regs, dst, val_v);
                let ti = *leader_to_idx.get(&end_pc)?;
                graph.block_mut(bb).term = Terminator::Jump(blk_ids[ti]);
                incoming[ti].push((bb, regs.clone()));
                terminated = true;
                break;
            }
            match op {
                OpCode::Jump { target } => {
                    let ti = *leader_to_idx.get(&(target as usize))?;
                    let tbb = blk_ids[ti];
                    graph.block_mut(bb).term = Terminator::Jump(tbb);
                    incoming[ti].push((bb, regs.clone()));
                    terminated = true;
                    break;
                }
                OpCode::JumpIfTrue { cond, target } => {
                    let c = get_reg(&regs, cond);
                    let ti = *leader_to_idx.get(&(target as usize))?;
                    let fi = *leader_to_idx.get(&end)?;
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb: blk_ids[ti],
                        else_bb: blk_ids[fi],
                    };
                    incoming[ti].push((bb, regs.clone()));
                    incoming[fi].push((bb, regs.clone()));
                    terminated = true;
                    break;
                }
                OpCode::JumpIfFalse { cond, target } => {
                    let c = get_reg(&regs, cond);
                    let fi = *leader_to_idx.get(&(target as usize))?;
                    let ti = *leader_to_idx.get(&end)?;
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: c,
                        then_bb: blk_ids[ti],
                        else_bb: blk_ids[fi],
                    };
                    incoming[ti].push((bb, regs.clone()));
                    incoming[fi].push((bb, regs.clone()));
                    terminated = true;
                    break;
                }
                OpCode::JumpIfUndef { val, target } => {
                    let v = get_reg(&regs, val);
                    let undef_v = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    let frame = make_frame(graph, pc, &regs);
                    let cond = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: undef_v,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let ti = *leader_to_idx.get(&(target as usize))?;
                    let fi = *leader_to_idx.get(&end)?;
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond,
                        then_bb: blk_ids[ti],
                        else_bb: blk_ids[fi],
                    };
                    incoming[ti].push((bb, regs.clone()));
                    incoming[fi].push((bb, regs.clone()));
                    terminated = true;
                    break;
                }
                OpCode::JumpIfNullish { val, target } => {
                    let v = get_reg(&regs, val);
                    let undef_v = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    );
                    let null_v = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::ConstNull,
                        Repr::Boxed,
                        Facts::null(),
                    );
                    let frame = make_frame(graph, pc, &regs);
                    let is_undef = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: undef_v,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let is_null = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::CmpBoxed {
                            kind: CmpKind::StrictEq,
                            lhs: v,
                            rhs: null_v,
                            frame,
                        },
                        Repr::Bool,
                        Facts::boolean(),
                    );
                    let is_nullish = emit_inst(
                        graph,
                        bb,
                        caller_pc,
                        Op::BitI32 {
                            op: BitOp::Or,
                            lhs: is_undef,
                            rhs: Some(is_null),
                        },
                        Repr::I32,
                        Facts::int32(None),
                    );
                    let ti = *leader_to_idx.get(&(target as usize))?;
                    let fi = *leader_to_idx.get(&end)?;
                    graph.block_mut(bb).term = Terminator::Branch {
                        cond: is_nullish,
                        then_bb: blk_ids[ti],
                        else_bb: blk_ids[fi],
                    };
                    incoming[ti].push((bb, regs.clone()));
                    incoming[fi].push((bb, regs.clone()));
                    terminated = true;
                    break;
                }
                OpCode::Return { src } => {
                    let rv = get_reg(&regs, src);
                    graph.block_mut(bb).term = Terminator::Jump(join_bb);
                    return_edges.push((bb, rv));
                    terminated = true;
                    break;
                }
                _ => {
                    if !emit_inline_callee_nonbranch_op(
                        graph,
                        &mut bb,
                        caller_pc,
                        pc,
                        callee_proto_id,
                        callee,
                        callee_ctx_id,
                        this_val,
                        undef,
                        &mut regs,
                        &caller_fs,
                        depth,
                        lookup_callee,
                        op,
                    ) {
                        return None;
                    }
                }
            }
        }
        if !terminated && end < len {
            let fi = *leader_to_idx.get(&end)?;
            graph.block_mut(bb).term = Terminator::Jump(blk_ids[fi]);
            incoming[fi].push((bb, regs));
        }
    }

    if return_edges.is_empty() {
        return None;
    }
    let ret_val = if return_edges.len() == 1 {
        return_edges[0].1
    } else {
        let phi_id = graph.fresh_val();
        graph.block_mut(join_bb).phis.push(super::Phi {
            id: phi_id,
            reg: u16::MAX,
            repr: Repr::Boxed,
            facts: Facts::unknown(),
            args: return_edges,
        });
        phi_id
    };
    Some((join_bb, ret_val))
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_callee_nonbranch_op<'a>(
    graph: &mut OptGraph,
    bb: &mut BlockId,
    caller_pc: u32,
    pc: u32,
    callee_proto_id: u32,
    callee: &FunctionProto,
    callee_ctx_id: Option<ValId>,
    this_val: ValId,
    undef: ValId,
    regs: &mut [ValId],
    caller_fs: &Option<FrameState>,
    depth: usize,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
    op: OpCode,
) -> bool {
    let make_frame = |graph: &mut OptGraph, pc: u32, regs: &[ValId]| -> u32 {
        let live_regs: Vec<(u16, ValId)> = regs
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u16, v))
            .collect();
        graph.add_frame(FrameState {
            proto_id: callee_proto_id,
            pc,
            live_regs,
            caller: caller_fs.clone().map(Box::new),
        })
    };
    let cur_bb = *bb;
    match op {
        OpCode::Nop => {}
        OpCode::LoadSmi { dst, val } => {
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstI32(val),
                Repr::I32,
                Facts::int32(Some((val as i64, val as i64))),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadConst { dst, idx } => {
            let id = match callee.constants.get(idx as usize) {
                Some(Constant::Number(n)) => emit_inst(
                    graph,
                    cur_bb,
                    caller_pc,
                    Op::ConstF64(*n),
                    Repr::F64,
                    Facts::number(),
                ),
                Some(Constant::String(_)) => {
                    let str_op = if let Some(bits) = callee
                        .const_str_bits
                        .get(idx as usize)
                        .copied()
                        .filter(|&b| b != 0)
                    {
                        Op::ConstBoxed(bits)
                    } else {
                        Op::LoadConstStr { const_idx: idx }
                    };
                    emit_inst(
                        graph,
                        cur_bb,
                        caller_pc,
                        str_op,
                        Repr::Boxed,
                        Facts::string(),
                    )
                }
                _ => return false,
            };
            set_reg(regs, dst, id);
        }
        OpCode::LoadUndef { dst } => {
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstUndef,
                Repr::Boxed,
                Facts::undef(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadNull { dst } => {
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstNull,
                Repr::Boxed,
                Facts::null(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadBool { dst, val } => {
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstBool(val),
                Repr::Bool,
                Facts::boolean(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadThis { dst } => {
            set_reg(regs, dst, this_val);
        }
        OpCode::Move { dst, src } => {
            let v = get_reg(regs, src);
            set_reg(regs, dst, v);
        }
        OpCode::GetGlobal { dst, name_idx } => {
            let frame = make_frame(graph, pc, regs);
            let is_typeof_target = matches!(
                callee.code.get(pc as usize + 1),
                Some(OpCode::Typeof { src, .. }) if *src == dst
            );
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GetGlobal {
                    name_idx,
                    allow_missing_for_typeof: is_typeof_target,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadCtx {
            dst,
            depth: cd,
            slot,
        } => {
            let frame = make_frame(graph, pc, regs);
            let load_op = if let Some(ctx_id) = callee_ctx_id {
                Op::LoadCtxFrom {
                    ctx_id,
                    depth: cd,
                    slot,
                    checked: false,
                    frame,
                }
            } else {
                Op::LoadCtx {
                    depth: cd,
                    slot,
                    checked: false,
                    frame,
                }
            };
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                load_op,
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::LoadCtxChecked {
            dst,
            depth: cd,
            slot,
            ..
        } => {
            let frame = make_frame(graph, pc, regs);
            let load_op = if let Some(ctx_id) = callee_ctx_id {
                Op::LoadCtxFrom {
                    ctx_id,
                    depth: cd,
                    slot,
                    checked: true,
                    frame,
                }
            } else {
                Op::LoadCtx {
                    depth: cd,
                    slot,
                    checked: true,
                    frame,
                }
            };
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                load_op,
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::StoreCtx {
            depth: cd,
            slot,
            src,
        } => {
            let val = get_reg(regs, src);
            let frame = make_frame(graph, pc, regs);
            let store_op = if let Some(ctx_id) = callee_ctx_id {
                Op::StoreCtxFrom {
                    ctx_id,
                    depth: cd,
                    slot,
                    val,
                    checked: false,
                    frame,
                }
            } else {
                Op::StoreCtx {
                    depth: cd,
                    slot,
                    val,
                    frame,
                }
            };
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                store_op,
                Repr::Boxed,
                Facts::unknown(),
            );
        }
        OpCode::StoreCtxChecked {
            depth: cd,
            slot,
            src,
            ..
        } => {
            let val = get_reg(regs, src);
            let Some(ctx_id) = callee_ctx_id else {
                return false;
            };
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::StoreCtxFrom {
                    ctx_id,
                    depth: cd,
                    slot,
                    val,
                    checked: true,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
        }
        OpCode::GetPropIc {
            dst,
            obj,
            name_idx,
            ic_idx,
        } => {
            let obj_v = get_reg(regs, obj);
            let frame = make_frame(graph, pc, regs);
            if is_seq_length_get(callee, name_idx, ic_idx) {
                let _ = emit_inst(
                    graph,
                    cur_bb,
                    caller_pc,
                    Op::CheckSeq { obj: obj_v, frame },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                let len = emit_inst(
                    graph,
                    cur_bb,
                    caller_pc,
                    Op::LoadSeqLen { obj: obj_v, frame },
                    Repr::I32,
                    Facts::int32(Some((0, i32::MAX as i64))),
                );
                set_reg(regs, dst, len);
            } else {
                let Some(entry) = mono_own_inline_entry(callee, ic_idx) else {
                    return false;
                };
                let _ = emit_inst(
                    graph,
                    cur_bb,
                    caller_pc,
                    Op::CheckShape {
                        obj: obj_v,
                        shape: entry.shape.0,
                        frame,
                    },
                    Repr::Boxed,
                    Facts {
                        ty: super::ValueType::Object,
                        shape: Some(entry.shape.0),
                        callee_proto: None,
                        dense_array: false,
                        ta_kind: None,
                        range: None,
                    },
                );
                let loaded = emit_inst(
                    graph,
                    cur_bb,
                    caller_pc,
                    Op::LoadField {
                        obj: obj_v,
                        slot: entry.slot,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(regs, dst, loaded);
            }
        }
        OpCode::GetPrivate {
            dst, obj, ic_idx, ..
        } => {
            let entries = collect_poly_private_entries(callee, ic_idx);
            if entries.is_empty() {
                return false;
            }
            let obj_v = get_reg(regs, obj);
            let frame = make_frame(graph, pc, regs);
            let val_v = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GetPrivate {
                    obj: obj_v,
                    ic_idx,
                    entries: entries.into_boxed_slice(),
                    pc,
                    dst,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, val_v);
        }
        OpCode::GetSuperPropIc {
            dst, home, ic_idx, ..
        } => {
            let Some(entry) = mono_super_proto_entry(callee, ic_idx) else {
                return false;
            };
            let Some(guard) = entry.cell.as_ref() else {
                return false;
            };
            graph.validity_cells.push(guard.clone());
            let home_v = get_reg(regs, home);
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GetSuperProp {
                    home: home_v,
                    pc,
                    dst,
                    expected_shape: entry.receiver_shape.0,
                    expected_proto_idx: entry.expected_proto.map_or(0, |h| h.index()),
                    holder_idx: entry.holder_handle.index(),
                    holder_shape: entry.proto_shape.map(|s| s.0),
                    holder_slot: entry.holder_slot,
                    validity_cell_ptr: guard.version_ptr() as usize,
                    expected_version: guard.version,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::SetPrivate {
            obj, val, ic_idx, ..
        } => {
            let entries = collect_poly_private_entries(callee, ic_idx);
            if entries.is_empty() {
                return false;
            }
            let obj_v = get_reg(regs, obj);
            let val_v = get_reg(regs, val);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::SetPrivate {
                    obj: obj_v,
                    val: val_v,
                    ic_idx,
                    entries: entries.into_boxed_slice(),
                    pc,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
        }
        OpCode::ToNumeric { dst, src } => {
            let s = get_reg(regs, src);
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckNumber { val: s, frame },
                Repr::Boxed,
                Facts::number(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::SetPropIc {
            obj, ic_idx, val, ..
        } => {
            let Some(entry) = mono_own_inline_entry(callee, ic_idx) else {
                return false;
            };
            let obj_v = get_reg(regs, obj);
            let val_v = get_reg(regs, val);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckShapeWritable {
                    obj: obj_v,
                    shape: entry.shape.0,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::StoreField {
                    obj: obj_v,
                    slot: entry.slot,
                    val: val_v,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
        }
        OpCode::GetIndex { dst, obj, key } => {
            let obj_v = get_reg(regs, obj);
            let key_v = get_reg(regs, key);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckSeq { obj: obj_v, frame },
                Repr::Boxed,
                Facts::unknown(),
            );
            let len = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::LoadSeqLen { obj: obj_v, frame },
                Repr::I32,
                Facts::int32(Some((0, i32::MAX as i64))),
            );
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckBounds {
                    idx: key_v,
                    len,
                    frame,
                },
                Repr::I32,
                Facts::int32(None),
            );
            let data = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::LoadSeqDataPtr { obj: obj_v, frame },
                Repr::Boxed,
                Facts::unknown(),
            );
            let tag = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::LoadSeqTag { obj: obj_v },
                Repr::I32,
                Facts::int32(None),
            );
            let elem = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::LoadSeqElement {
                    obj: obj_v,
                    data,
                    tag,
                    idx: key_v,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, elem);
        }
        OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Add,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::Sub { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Sub,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::Mul { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Mul,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::Div { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Div,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::Mod { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Mod,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::IncLocal { dst } => {
            let one = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstI32(1),
                Repr::I32,
                Facts::int32(Some((1, 1))),
            );
            let lhs = get_reg(regs, dst);
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Add,
                    lhs,
                    rhs: Some(one),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::DecLocal { dst } => {
            let one = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::ConstI32(1),
                Repr::I32,
                Facts::int32(Some((1, 1))),
            );
            let lhs = get_reg(regs, dst);
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericArith {
                    op: ArithOp::Sub,
                    lhs,
                    rhs: Some(one),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::BitAnd { dst, a, b }
        | OpCode::BitOr { dst, a, b }
        | OpCode::BitXor { dst, a, b }
        | OpCode::Shl { dst, a, b }
        | OpCode::Shr { dst, a, b }
        | OpCode::UShr { dst, a, b } => {
            let bit_op = match op {
                OpCode::BitAnd { .. } => BitOp::And,
                OpCode::BitOr { .. } => BitOp::Or,
                OpCode::BitXor { .. } => BitOp::Xor,
                OpCode::Shl { .. } => BitOp::Shl,
                OpCode::Shr { .. } => BitOp::Shr,
                _ => BitOp::UShr,
            };
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericBit {
                    op: bit_op,
                    lhs: get_reg(regs, a),
                    rhs: Some(get_reg(regs, b)),
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::BitNot { dst, src } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::GenericBit {
                    op: BitOp::Not,
                    lhs: get_reg(regs, src),
                    rhs: None,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::Lt { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Lt, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::LtEq { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Le, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::Gt { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Gt, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::GtEq { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Ge, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::EqEq { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Eq, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::BangEq { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(graph, cur_bb, caller_pc, CmpKind::Ne, a, b, regs, frame);
            set_reg(regs, dst, id);
        }
        OpCode::StrictEq { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(
                graph,
                cur_bb,
                caller_pc,
                CmpKind::StrictEq,
                a,
                b,
                regs,
                frame,
            );
            set_reg(regs, dst, id);
        }
        OpCode::StrictNe { dst, a, b } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_cmp_frame(
                graph,
                cur_bb,
                caller_pc,
                CmpKind::StrictNe,
                a,
                b,
                regs,
                frame,
            );
            set_reg(regs, dst, id);
        }
        OpCode::Not { dst, src } => {
            let v = get_reg(regs, src);
            let t = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::Truthy(v),
                Repr::Bool,
                Facts::boolean(),
            );
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::NotBool(t),
                Repr::Bool,
                Facts::boolean(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::NewObject { dst } => {
            let frame = make_frame(graph, pc, regs);
            let id = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::NewObject { frame },
                Repr::Boxed,
                Facts::unknown(),
            );
            set_reg(regs, dst, id);
        }
        OpCode::DefineOwnPropIc {
            obj,
            name_idx,
            val,
            ic_idx,
        } => {
            let Some((old_shape, new_shape, slot, expected_proto_idx, _cell_guard)) =
                mono_proto_transition(callee, ic_idx)
            else {
                return false;
            };
            if (slot as usize) >= crate::heap::INLINE_PROP_SLOTS
                || !crate::shape::ShapeId(old_shape).is_plain()
                || !crate::shape::ShapeId(new_shape).is_plain()
            {
                return false;
            }
            let obj_v = get_reg(regs, obj);
            let val_v = get_reg(regs, val);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::SetPropTransition {
                    obj: obj_v,
                    name_idx,
                    ic_idx,
                    val: val_v,
                    old_shape,
                    new_shape,
                    slot,
                    expected_proto_idx,
                    validity_cell_ptr: 0,
                    expected_version: 0,
                    define_own: true,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
        }
        OpCode::Call {
            dst,
            callee: c_reg,
            base,
            argc,
            call_ic_idx,
        } => {
            let Some((pid, nested)) =
                lookup_mono_js_callee(callee, call_ic_idx, depth, lookup_callee)
            else {
                return false;
            };
            let cv = get_reg(regs, c_reg);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckCallee {
                    callee: cv,
                    proto_id: pid,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            let nested_args: Vec<ValId> = (0..argc).map(|k| get_reg(regs, base + k)).collect();
            let nested_fs = graph.frames[frame as usize].clone();
            let Some((next_bb, rv)) = inline_straight_line_callee(
                graph,
                cur_bb,
                caller_pc,
                pid,
                nested.proto,
                Some(cv),
                undef,
                &nested_args,
                Some(nested_fs),
                None,
                depth + 1,
                lookup_callee,
            ) else {
                return false;
            };
            *bb = next_bb;
            set_reg(regs, dst, rv);
        }
        OpCode::CallMethod {
            dst,
            this_reg,
            callee: c_reg,
            base,
            argc,
            call_ic_idx,
        } => {
            let Some((pid, nested)) =
                lookup_mono_js_callee(callee, call_ic_idx, depth, lookup_callee)
            else {
                return false;
            };
            let cv = get_reg(regs, c_reg);
            let frame = make_frame(graph, pc, regs);
            let _ = emit_inst(
                graph,
                cur_bb,
                caller_pc,
                Op::CheckCallee {
                    callee: cv,
                    proto_id: pid,
                    frame,
                },
                Repr::Boxed,
                Facts::unknown(),
            );
            let tv = get_reg(regs, this_reg);
            let nested_args: Vec<ValId> = (0..argc).map(|k| get_reg(regs, base + k)).collect();
            let nested_fs = graph.frames[frame as usize].clone();
            let Some((next_bb, rv)) = inline_straight_line_callee(
                graph,
                cur_bb,
                caller_pc,
                pid,
                nested.proto,
                Some(cv),
                tv,
                &nested_args,
                Some(nested_fs),
                None,
                depth + 1,
                lookup_callee,
            ) else {
                return false;
            };
            *bb = next_bb;
            set_reg(regs, dst, rv);
        }
        _ => return false,
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn emit_array_cb_loop<'a>(
    graph: &mut OptGraph,
    pre_bb: BlockId,
    site: ArrayCbSite,
    caller: &FunctionProto,
    cb_view: ProtoView<'a>,
    cur_regs: &mut [ValId],
    scalar_ctx: Option<&mut Vec<ValId>>,
    scalar_ctx_push_pc: Option<u32>,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<(BlockId, ValId)> {
    let arr_v = get_reg(cur_regs, site.arr_reg);
    let deopt_pc = if let (Some(_), Some(push_pc)) = (scalar_ctx.as_ref(), scalar_ctx_push_pc) {
        push_pc
    } else if site.can_skip_closure && scalar_ctx.is_none() {
        site.cb_pc.min(site.fn_pc)
    } else if site.can_skip_fn && scalar_ctx.is_none() {
        site.fn_pc
    } else {
        site.call_pc
    };
    let frame = push_frame(graph, deopt_pc, cur_regs);
    let caller_fs = graph.frames[frame as usize].clone();

    let method_check_op = if site.can_skip_fn {
        Op::CheckArrayProtoMethod {
            arr: arr_v,
            name_idx: site.fn_name_idx,
            ic_idx: site.fn_ic_idx,
            builtin_id: site.kind.builtin_id().index() as u8,
            mono_proto: mono_array_proto_entry(caller, site.fn_ic_idx),
            frame,
        }
    } else {
        Op::CheckArrayMethod {
            callee: get_reg(cur_regs, site.fn_reg),
            builtin_id: site.kind.builtin_id().index() as u8,
            frame,
        }
    };
    let _ = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        method_check_op,
        Repr::Boxed,
        Facts::unknown(),
    );
    let _ = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        Op::CheckSeq { obj: arr_v, frame },
        Repr::Boxed,
        Facts::unknown(),
    );
    if matches!(site.kind, ArrayCbKind::Map | ArrayCbKind::Filter) {
        let _ = emit_inst(
            graph,
            pre_bb,
            site.call_pc,
            Op::CheckArraySpeciesOk { arr: arr_v, frame },
            Repr::Boxed,
            Facts::unknown(),
        );
    }

    let len_v = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        Op::LoadSeqLen { obj: arr_v, frame },
        Repr::I32,
        Facts::int32(Some((0, i32::MAX as i64))),
    );
    let data_v = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        Op::LoadSeqDataPtr { obj: arr_v, frame },
        Repr::Boxed,
        Facts::unknown(),
    );
    let tag_v = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        Op::LoadSeqTag { obj: arr_v },
        Repr::I32,
        Facts::int32(None),
    );
    let out_arr = match site.kind {
        ArrayCbKind::Map | ArrayCbKind::Filter => Some(emit_inst(
            graph,
            pre_bb,
            site.call_pc,
            Op::NewArray {
                elems: Box::new([]),
                frame,
            },
            Repr::Boxed,
            Facts::unknown(),
        )),
        ArrayCbKind::ForEach
        | ArrayCbKind::Reduce
        | ArrayCbKind::Some
        | ArrayCbKind::Every
        | ArrayCbKind::Find
        | ArrayCbKind::FindIndex => None,
    };

    let i0 = emit_inst(
        graph,
        pre_bb,
        site.call_pc,
        Op::ConstI32(0),
        Repr::I32,
        Facts::int32(Some((0, 0))),
    );
    let has_early_exit = matches!(
        site.kind,
        ArrayCbKind::Some | ArrayCbKind::Every | ArrayCbKind::Find | ArrayCbKind::FindIndex
    );
    let header_bb = graph.add_block(site.call_pc);
    graph.block_mut(header_bb).is_loop_header = true;
    let body_bb = graph.add_block(site.call_pc);
    let exit_bb = graph.add_block(site.call_pc);
    let default_exit_bb = has_early_exit.then(|| graph.add_block(site.call_pc));
    let early_exit_bb = has_early_exit.then(|| graph.add_block(site.call_pc));

    let i_phi = graph.fresh_val();
    let acc_phi = (site.kind == ArrayCbKind::Reduce).then(|| graph.fresh_val());
    let init_acc = site.init_reg.map(|r| get_reg(cur_regs, r));
    let ctx_init: Vec<ValId> = scalar_ctx.as_deref().cloned().unwrap_or_default();
    let ctx_phis: Vec<ValId> = ctx_init.iter().map(|_| graph.fresh_val()).collect();
    let mut ctx_body = ctx_phis.clone();

    graph.block_mut(pre_bb).term = Terminator::Jump(header_bb);

    // Header condition: i < len
    let cond = emit_inst(
        graph,
        header_bb,
        site.call_pc,
        Op::CmpI32 {
            kind: CmpKind::Lt,
            lhs: i_phi,
            rhs: len_v,
        },
        Repr::Bool,
        Facts::boolean(),
    );
    graph.block_mut(header_bb).term = Terminator::Branch {
        cond,
        then_bb: body_bb,
        else_bb: default_exit_bb.unwrap_or(exit_bb),
    };

    // Body: load element + inline callback.
    let elem = emit_inst(
        graph,
        body_bb,
        site.call_pc,
        Op::LoadSeqElement {
            obj: arr_v,
            data: data_v,
            tag: tag_v,
            idx: i_phi,
            frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    let cb_this = if cb_view.proto.is_arrow {
        emit_inst(
            graph,
            body_bb,
            site.call_pc,
            Op::This,
            Repr::Boxed,
            Facts::unknown(),
        )
    } else {
        emit_inst(
            graph,
            body_bb,
            site.call_pc,
            Op::ConstUndef,
            Repr::Boxed,
            Facts::undef(),
        )
    };
    let cb_args: Vec<ValId> = if let Some(acc) = acc_phi {
        vec![acc, elem, i_phi, arr_v]
    } else {
        vec![elem, i_phi, arr_v]
    };
    graph.block_mut(body_bb).no_deopt_speculation = true;
    let cb_blk_start = graph.blocks.len();
    let (body_bb, cb_ret) = inline_straight_line_callee(
        graph,
        body_bb,
        site.call_pc,
        site.cb_proto_id,
        cb_view.proto,
        None,
        cb_this,
        &cb_args,
        Some(caller_fs),
        (!ctx_body.is_empty()).then_some(&mut ctx_body),
        1,
        lookup_callee,
    )?;
    for b in &mut graph.blocks[cb_blk_start..] {
        b.no_deopt_speculation = true;
    }
    graph.block_mut(body_bb).no_deopt_speculation = true;

    let (latch_bb, next_acc) = match site.kind {
        ArrayCbKind::ForEach => (body_bb, None),
        ArrayCbKind::Reduce => (body_bb, Some(cb_ret)),
        ArrayCbKind::Map => {
            if let Some(out) = out_arr {
                let _ = emit_inst(
                    graph,
                    body_bb,
                    site.call_pc,
                    Op::ArrayPushOne {
                        arr: out,
                        val: cb_ret,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            (body_bb, None)
        }
        ArrayCbKind::Filter => {
            let push_bb = graph.add_block(site.call_pc);
            let inc_bb = graph.add_block(site.call_pc);
            graph.block_mut(push_bb).no_deopt_speculation = true;
            graph.block_mut(inc_bb).no_deopt_speculation = true;
            let pred = emit_inst(
                graph,
                body_bb,
                site.call_pc,
                Op::Truthy(cb_ret),
                Repr::Bool,
                Facts::boolean(),
            );
            graph.block_mut(body_bb).term = Terminator::Branch {
                cond: pred,
                then_bb: push_bb,
                else_bb: inc_bb,
            };
            if let Some(out) = out_arr {
                let _ = emit_inst(
                    graph,
                    push_bb,
                    site.call_pc,
                    Op::ArrayPushOne {
                        arr: out,
                        val: elem,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
            }
            graph.block_mut(push_bb).term = Terminator::Jump(inc_bb);
            (inc_bb, None)
        }
        ArrayCbKind::Some | ArrayCbKind::Every | ArrayCbKind::Find | ArrayCbKind::FindIndex => {
            let inc_bb = graph.add_block(site.call_pc);
            graph.block_mut(inc_bb).no_deopt_speculation = true;
            let eb = early_exit_bb.unwrap_or(exit_bb);
            let pred = emit_inst(
                graph,
                body_bb,
                site.call_pc,
                Op::Truthy(cb_ret),
                Repr::Bool,
                Facts::boolean(),
            );
            let (then_bb, else_bb) = if site.kind == ArrayCbKind::Every {
                (inc_bb, eb)
            } else {
                (eb, inc_bb)
            };
            graph.block_mut(body_bb).term = Terminator::Branch {
                cond: pred,
                then_bb,
                else_bb,
            };
            (inc_bb, None)
        }
    };

    let one = emit_inst(
        graph,
        latch_bb,
        site.call_pc,
        Op::ConstI32(1),
        Repr::I32,
        Facts::int32(Some((1, 1))),
    );
    let i_next = emit_inst(
        graph,
        latch_bb,
        site.call_pc,
        Op::ArithI32Wrap {
            op: ArithOp::Add,
            lhs: i_phi,
            rhs: Some(one),
        },
        Repr::I32,
        Facts::int32(None),
    );
    graph.block_mut(latch_bb).term = Terminator::Jump(header_bb);

    // Populate header phis.
    graph.block_mut(header_bb).phis.push(super::Phi {
        id: i_phi,
        reg: caller.reg_count,
        repr: Repr::I32,
        facts: Facts::int32(None),
        args: vec![(pre_bb, i0), (latch_bb, i_next)],
    });
    if let (Some(ap), Some(ia), Some(na)) = (acc_phi, init_acc, next_acc) {
        graph.block_mut(header_bb).phis.push(super::Phi {
            id: ap,
            reg: caller.reg_count.saturating_add(1),
            repr: Repr::Boxed,
            facts: Facts::unknown(),
            args: vec![(pre_bb, ia), (latch_bb, na)],
        });
    }
    for (idx, (&phi_id, (&init_v, &next_v))) in ctx_phis
        .iter()
        .zip(ctx_init.iter().zip(ctx_body.iter()))
        .enumerate()
    {
        graph.block_mut(header_bb).phis.push(super::Phi {
            id: phi_id,
            reg: caller.reg_count.saturating_add(2 + idx as u16),
            repr: Repr::Boxed,
            facts: Facts::unknown(),
            args: vec![(pre_bb, init_v), (latch_bb, next_v)],
        });
    }
    if let Some(out_ctx) = scalar_ctx {
        out_ctx.clone_from(&ctx_phis);
    }

    let result = match site.kind {
        ArrayCbKind::ForEach => emit_inst(
            graph,
            exit_bb,
            site.call_pc,
            Op::ConstUndef,
            Repr::Boxed,
            Facts::undef(),
        ),
        ArrayCbKind::Reduce => acc_phi.unwrap_or(i0),
        ArrayCbKind::Map | ArrayCbKind::Filter => out_arr.unwrap_or(i0),
        ArrayCbKind::Some | ArrayCbKind::Every | ArrayCbKind::Find | ArrayCbKind::FindIndex => {
            let def_bb = default_exit_bb.unwrap_or(exit_bb);
            let eb = early_exit_bb.unwrap_or(exit_bb);
            let (def_val, early_val, res_repr, res_facts) = if site.kind == ArrayCbKind::Some {
                (
                    emit_inst(
                        graph,
                        def_bb,
                        site.call_pc,
                        Op::ConstBool(false),
                        Repr::Bool,
                        Facts::boolean(),
                    ),
                    emit_inst(
                        graph,
                        eb,
                        site.call_pc,
                        Op::ConstBool(true),
                        Repr::Bool,
                        Facts::boolean(),
                    ),
                    Repr::Bool,
                    Facts::boolean(),
                )
            } else if site.kind == ArrayCbKind::Every {
                (
                    emit_inst(
                        graph,
                        def_bb,
                        site.call_pc,
                        Op::ConstBool(true),
                        Repr::Bool,
                        Facts::boolean(),
                    ),
                    emit_inst(
                        graph,
                        eb,
                        site.call_pc,
                        Op::ConstBool(false),
                        Repr::Bool,
                        Facts::boolean(),
                    ),
                    Repr::Bool,
                    Facts::boolean(),
                )
            } else if site.kind == ArrayCbKind::Find {
                (
                    emit_inst(
                        graph,
                        def_bb,
                        site.call_pc,
                        Op::ConstUndef,
                        Repr::Boxed,
                        Facts::undef(),
                    ),
                    elem,
                    Repr::Boxed,
                    Facts::unknown(),
                )
            } else {
                (
                    emit_inst(
                        graph,
                        def_bb,
                        site.call_pc,
                        Op::ConstI32(-1),
                        Repr::I32,
                        Facts::int32(Some((-1, -1))),
                    ),
                    i_phi,
                    Repr::I32,
                    Facts::int32(Some((-1, i32::MAX as i64))),
                )
            };
            graph.block_mut(def_bb).term = Terminator::Jump(exit_bb);
            graph.block_mut(eb).term = Terminator::Jump(exit_bb);
            let res_phi = graph.fresh_val();
            graph.block_mut(exit_bb).phis.push(super::Phi {
                id: res_phi,
                reg: site.dst_reg,
                repr: res_repr,
                facts: res_facts,
                args: vec![(def_bb, def_val), (eb, early_val)],
            });
            res_phi
        }
    };
    Some((exit_bb, result))
}

fn build_simple_for_of_graph<'a>(
    proto_id: u32,
    proto: &FunctionProto,
    deopted_pcs: HashSet<u32>,
    fo: SimpleForOf,
    lookup_callee: &dyn Fn(u32) -> Option<ProtoView<'a>>,
) -> Option<OptGraph> {
    let code = &proto.code;
    let reg_count = proto.reg_count as usize;
    let mut graph = OptGraph::new(proto_id, proto.param_count, proto.reg_count, deopted_pcs);
    graph.pc_dst = code.iter().map(op_dst_reg).collect();
    let entry_bb = graph.add_block(0);
    graph.entry = entry_bb;

    let mut cur_regs: Vec<ValId> = Vec::with_capacity(reg_count);
    for r in 0..proto.reg_count {
        let id = if r < proto.param_count {
            emit_inst(
                &mut graph,
                entry_bb,
                0,
                Op::Param(r),
                Repr::Boxed,
                Facts::unknown(),
            )
        } else {
            emit_inst(
                &mut graph,
                entry_bb,
                0,
                Op::ConstUndef,
                Repr::Boxed,
                Facts::undef(),
            )
        };
        cur_regs.push(id);
    }

    // Translate pre-loop straight-line code `[0..fo.get_iter_pc]`.
    for pc in 0..fo.get_iter_pc {
        let op = code[pc as usize];
        match op {
            OpCode::Nop => {}
            OpCode::LoadSmi { dst, val } => {
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::ConstI32(val),
                    Repr::I32,
                    Facts::int32(Some((val as i64, val as i64))),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadConst { dst, idx } => {
                let id = match proto.constants.get(idx as usize) {
                    Some(Constant::Number(n)) => emit_inst(
                        &mut graph,
                        entry_bb,
                        pc,
                        Op::ConstF64(*n),
                        Repr::F64,
                        Facts::number(),
                    ),
                    Some(Constant::String(_)) => {
                        let str_op = if let Some(bits) = proto
                            .const_str_bits
                            .get(idx as usize)
                            .copied()
                            .filter(|&b| b != 0)
                        {
                            Op::ConstBoxed(bits)
                        } else {
                            Op::LoadConstStr { const_idx: idx }
                        };
                        emit_inst(
                            &mut graph,
                            entry_bb,
                            pc,
                            str_op,
                            Repr::Boxed,
                            Facts::string(),
                        )
                    }
                    _ => return None,
                };
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadUndef { dst } => {
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::ConstUndef,
                    Repr::Boxed,
                    Facts::undef(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadNull { dst } => {
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::ConstNull,
                    Repr::Boxed,
                    Facts::null(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadBool { dst, val } => {
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::ConstBool(val),
                    Repr::Bool,
                    Facts::boolean(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadThis { dst } => {
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::This,
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::Move { dst, src } => {
                let v = get_reg(&cur_regs, src);
                set_reg(&mut cur_regs, dst, v);
            }
            OpCode::GetGlobal { dst, name_idx } => {
                let frame = push_frame(&mut graph, pc, &cur_regs);
                let is_typeof_target = matches!(
                    proto.code.get(pc as usize + 1),
                    Some(OpCode::Typeof { src, .. }) if *src == dst
                );
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::GetGlobal {
                        name_idx,
                        allow_missing_for_typeof: is_typeof_target,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadCtx { dst, depth, slot } => {
                let frame = push_frame(&mut graph, pc, &cur_regs);
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::LoadCtx {
                        depth,
                        slot,
                        checked: false,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            OpCode::LoadCtxChecked {
                dst, depth, slot, ..
            } => {
                let frame = push_frame(&mut graph, pc, &cur_regs);
                let id = emit_inst(
                    &mut graph,
                    entry_bb,
                    pc,
                    Op::LoadCtx {
                        depth,
                        slot,
                        checked: true,
                        frame,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut cur_regs, dst, id);
            }
            _ => return None,
        }
    }

    let arr_v = get_reg(&cur_regs, fo.arr_reg);
    let frame = push_frame(&mut graph, fo.get_iter_pc, &cur_regs);
    let _ = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::CheckSeq { obj: arr_v, frame },
        Repr::Boxed,
        Facts::unknown(),
    );
    let _ = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::CheckIterationIntact { frame },
        Repr::Bool,
        Facts::boolean(),
    );
    let len_v = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::LoadSeqLen { obj: arr_v, frame },
        Repr::I32,
        Facts::int32(Some((0, i32::MAX as i64))),
    );
    let data_v = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::LoadSeqDataPtr { obj: arr_v, frame },
        Repr::Boxed,
        Facts::unknown(),
    );
    let tag_v = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::LoadSeqTag { obj: arr_v },
        Repr::I32,
        Facts::int32(None),
    );
    let i0 = emit_inst(
        &mut graph,
        entry_bb,
        fo.get_iter_pc,
        Op::ConstI32(0),
        Repr::I32,
        Facts::int32(Some((0, 0))),
    );

    // Find registers modified inside the loop body (excluding `fo.val_reg`, which is always
    // overwritten before use in each iteration).
    let mut modified_regs: Vec<u16> = Vec::new();
    for pc in fo.body_start..fo.update_pc {
        if let Some(r) = op_defs(code[pc as usize])
            && r != fo.val_reg
            && (r as usize) < reg_count
            && !modified_regs.contains(&r)
        {
            modified_regs.push(r);
        }
    }

    let header_bb = graph.add_block(fo.loop_start);
    graph.block_mut(header_bb).is_loop_header = true;
    let body_bb = graph.add_block(fo.body_start);
    let exit_bb = graph.add_block(fo.normal_exit_pc + 1);
    graph.block_mut(entry_bb).term = Terminator::Jump(header_bb);

    let i_phi = graph.fresh_val();
    let entry_vals: Vec<ValId> = modified_regs
        .iter()
        .map(|&r| get_reg(&cur_regs, r))
        .collect();
    let mut body_regs = cur_regs.clone();
    let mut reg_phis: Vec<(u16, ValId)> = Vec::with_capacity(modified_regs.len());
    for &r in &modified_regs {
        let pv = graph.fresh_val();
        reg_phis.push((r, pv));
        set_reg(&mut body_regs, r, pv);
    }

    let cond = emit_inst(
        &mut graph,
        header_bb,
        fo.loop_start,
        Op::CmpI32 {
            kind: CmpKind::Lt,
            lhs: i_phi,
            rhs: len_v,
        },
        Repr::Bool,
        Facts::boolean(),
    );
    graph.block_mut(header_bb).term = Terminator::Branch {
        cond,
        then_bb: body_bb,
        else_bb: exit_bb,
    };

    let elem = emit_inst(
        &mut graph,
        body_bb,
        fo.loop_start,
        Op::LoadSeqElement {
            obj: arr_v,
            data: data_v,
            tag: tag_v,
            idx: i_phi,
            frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    );
    set_reg(&mut body_regs, fo.val_reg, elem);

    for pc in fo.body_start..fo.update_pc {
        let op = code[pc as usize];
        match op {
            OpCode::Nop => {}
            OpCode::LoadSmi { dst, val } => {
                let id = emit_inst(
                    &mut graph,
                    body_bb,
                    pc,
                    Op::ConstI32(val),
                    Repr::I32,
                    Facts::int32(Some((val as i64, val as i64))),
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::LoadConst { dst, idx } => {
                let id = match proto.constants.get(idx as usize) {
                    Some(Constant::Number(n)) => emit_inst(
                        &mut graph,
                        body_bb,
                        pc,
                        Op::ConstF64(*n),
                        Repr::F64,
                        Facts::number(),
                    ),
                    Some(Constant::String(_)) => {
                        let str_op = if let Some(bits) = proto
                            .const_str_bits
                            .get(idx as usize)
                            .copied()
                            .filter(|&b| b != 0)
                        {
                            Op::ConstBoxed(bits)
                        } else {
                            Op::LoadConstStr { const_idx: idx }
                        };
                        emit_inst(
                            &mut graph,
                            body_bb,
                            pc,
                            str_op,
                            Repr::Boxed,
                            Facts::string(),
                        )
                    }
                    _ => return None,
                };
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::Move { dst, src } => {
                let v = get_reg(&body_regs, src);
                set_reg(&mut body_regs, dst, v);
            }
            OpCode::Add { dst, a, b } | OpCode::AddInt { dst, a, b } => {
                let id = emit_generic_arith(
                    &mut graph,
                    body_bb,
                    pc,
                    ArithOp::Add,
                    a,
                    Some(b),
                    &body_regs,
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::Sub { dst, a, b } => {
                let id = emit_generic_arith(
                    &mut graph,
                    body_bb,
                    pc,
                    ArithOp::Sub,
                    a,
                    Some(b),
                    &body_regs,
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::Mul { dst, a, b } => {
                let id = emit_generic_arith(
                    &mut graph,
                    body_bb,
                    pc,
                    ArithOp::Mul,
                    a,
                    Some(b),
                    &body_regs,
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::Div { dst, a, b } => {
                let id = emit_generic_arith(
                    &mut graph,
                    body_bb,
                    pc,
                    ArithOp::Div,
                    a,
                    Some(b),
                    &body_regs,
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::Mod { dst, a, b } => {
                let id = emit_generic_arith(
                    &mut graph,
                    body_bb,
                    pc,
                    ArithOp::Mod,
                    a,
                    Some(b),
                    &body_regs,
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::IncLocal { dst } => {
                let one = emit_inst(
                    &mut graph,
                    body_bb,
                    pc,
                    Op::ConstI32(1),
                    Repr::I32,
                    Facts::int32(Some((1, 1))),
                );
                let lhs = get_reg(&body_regs, dst);
                let fr = push_frame(&mut graph, pc, &body_regs);
                let id = emit_inst(
                    &mut graph,
                    body_bb,
                    pc,
                    Op::GenericArith {
                        op: ArithOp::Add,
                        lhs,
                        rhs: Some(one),
                        frame: fr,
                    },
                    Repr::Boxed,
                    Facts::unknown(),
                );
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::BitOr { dst, a, b } => {
                let id =
                    emit_generic_bit(&mut graph, body_bb, pc, BitOp::Or, a, Some(b), &body_regs);
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::BitAnd { dst, a, b } => {
                let id =
                    emit_generic_bit(&mut graph, body_bb, pc, BitOp::And, a, Some(b), &body_regs);
                set_reg(&mut body_regs, dst, id);
            }
            OpCode::BitXor { dst, a, b } => {
                let id =
                    emit_generic_bit(&mut graph, body_bb, pc, BitOp::Xor, a, Some(b), &body_regs);
                set_reg(&mut body_regs, dst, id);
            }
            _ => return None,
        }
    }

    let one = emit_inst(
        &mut graph,
        body_bb,
        fo.update_pc,
        Op::ConstI32(1),
        Repr::I32,
        Facts::int32(Some((1, 1))),
    );
    let i_next = emit_inst(
        &mut graph,
        body_bb,
        fo.update_pc,
        Op::ArithI32Wrap {
            op: ArithOp::Add,
            lhs: i_phi,
            rhs: Some(one),
        },
        Repr::I32,
        Facts::int32(None),
    );
    graph.block_mut(body_bb).term = Terminator::Jump(header_bb);

    graph.block_mut(header_bb).phis.push(super::Phi {
        id: i_phi,
        reg: proto.reg_count,
        repr: Repr::I32,
        facts: Facts::int32(None),
        args: vec![(entry_bb, i0), (body_bb, i_next)],
    });
    let mut exit_regs = cur_regs;
    for (idx, &(r, pv)) in reg_phis.iter().enumerate() {
        let bv = get_reg(&body_regs, r);
        graph.block_mut(header_bb).phis.push(super::Phi {
            id: pv,
            reg: r,
            repr: Repr::Boxed,
            facts: Facts::unknown(),
            args: vec![(entry_bb, entry_vals[idx]), (body_bb, bv)],
        });
        set_reg(&mut exit_regs, r, pv);
    }

    // Translate post-loop straight-line code `[fo.normal_exit_pc + 1 .. code.len()]`.
    let _ = lookup_callee;
    for pc in (fo.normal_exit_pc + 1)..(code.len() as u32) {
        let op = code[pc as usize];
        match op {
            OpCode::Nop => {}
            OpCode::Move { dst, src } => {
                let v = get_reg(&exit_regs, src);
                set_reg(&mut exit_regs, dst, v);
            }
            OpCode::Return { src } => {
                let v = get_reg(&exit_regs, src);
                graph.block_mut(exit_bb).term = Terminator::Return(v);
                graph.rebuild_preds();
                return Some(graph);
            }
            _ => return None,
        }
    }

    graph.rebuild_preds();
    Some(graph)
}

#[inline]
fn get_reg(regs: &[ValId], r: u16) -> ValId {
    regs.get(r as usize).copied().unwrap_or(ValId(0))
}

#[inline]
fn set_reg(regs: &mut [ValId], r: u16, val: ValId) {
    if let Some(slot) = regs.get_mut(r as usize) {
        *slot = val;
    }
}

fn push_frame(graph: &mut OptGraph, pc: u32, cur_regs: &[ValId]) -> u32 {
    let live_regs: Vec<(u16, ValId)> = cur_regs
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u16, v))
        .collect();
    graph.add_frame(FrameState {
        proto_id: graph.proto_id,
        pc,
        live_regs,
        caller: None,
    })
}

fn emit_inst(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: Op,
    repr: Repr,
    facts: Facts,
) -> ValId {
    let id = graph.fresh_val();
    graph.block_mut(bb).insts.push(Inst {
        id,
        op,
        repr,
        facts,
        pc,
    });
    id
}

fn emit_generic_arith(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: ArithOp,
    a: u16,
    b: Option<u16>,
    cur_regs: &[ValId],
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = b.map(|r| get_reg(cur_regs, r));
    let frame = push_frame(graph, pc, cur_regs);
    emit_inst(
        graph,
        bb,
        pc,
        Op::GenericArith {
            op,
            lhs,
            rhs,
            frame,
        },
        Repr::Boxed,
        Facts::unknown(),
    )
}

fn emit_generic_bit(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    op: BitOp,
    a: u16,
    b: Option<u16>,
    cur_regs: &[ValId],
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = b.map(|r| get_reg(cur_regs, r));
    let frame = push_frame(graph, pc, cur_regs);
    emit_inst(
        graph,
        bb,
        pc,
        Op::GenericBit {
            op,
            lhs,
            rhs,
            frame,
        },
        Repr::I32,
        Facts::int32(None),
    )
}

fn emit_cmp(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    kind: CmpKind,
    a: u16,
    b: u16,
    cur_regs: &[ValId],
) -> ValId {
    let frame = push_frame(graph, pc, cur_regs);
    emit_cmp_frame(graph, bb, pc, kind, a, b, cur_regs, frame)
}

#[allow(clippy::too_many_arguments)]
fn emit_cmp_frame(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    kind: CmpKind,
    a: u16,
    b: u16,
    cur_regs: &[ValId],
    frame: u32,
) -> ValId {
    let lhs = get_reg(cur_regs, a);
    let rhs = get_reg(cur_regs, b);
    emit_inst(
        graph,
        bb,
        pc,
        Op::CmpBoxed {
            kind,
            lhs,
            rhs,
            frame,
        },
        Repr::Bool,
        Facts::boolean(),
    )
}

/// Checks if `va | vb` matches `(lhs op rhs) | 0` for `Add`/`Sub`/`Mul` defined in `bb`.
fn try_fold_wrap_i32(
    graph: &mut OptGraph,
    bb: BlockId,
    pc: u32,
    va: ValId,
    vb: ValId,
    val_defs_in_block: &HashMap<ValId, usize>,
) -> Option<ValId> {
    let is_zero = |v: ValId| -> bool {
        let Some(&idx) = val_defs_in_block.get(&v) else {
            return graph
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|inst| inst.id == v && matches!(inst.op, Op::ConstI32(0)));
        };
        matches!(
            graph.block(bb).insts.get(idx).map(|i| &i.op),
            Some(Op::ConstI32(0))
        )
    };

    let candidate = if is_zero(vb) {
        va
    } else if is_zero(va) {
        vb
    } else {
        return None;
    };

    let &inst_idx = val_defs_in_block.get(&candidate)?;
    let (arith_op, lhs, rhs) = match &graph.block(bb).insts.get(inst_idx)?.op {
        Op::GenericArith {
            op: op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul),
            lhs,
            rhs,
            ..
        }
        | Op::ArithI32 {
            op: op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul),
            lhs,
            rhs,
            ..
        } => (*op, *lhs, *rhs),
        _ => return None,
    };

    Some(emit_inst(
        graph,
        bb,
        pc,
        Op::ArithI32Wrap {
            op: arith_op,
            lhs,
            rhs,
        },
        Repr::I32,
        Facts::int32(None),
    ))
}

fn op_uses_conservative(op: OpCode) -> bool {
    !matches!(
        op,
        OpCode::LoadConst { .. }
            | OpCode::LoadSmi { .. }
            | OpCode::LoadUndef { .. }
            | OpCode::LoadNull { .. }
            | OpCode::LoadBool { .. }
            | OpCode::LoadThis { .. }
            | OpCode::GetGlobal { .. }
            | OpCode::LoadCtx { .. }
            | OpCode::Jump { .. }
            | OpCode::LoopBack { .. }
            | OpCode::Nop
            | OpCode::Move { .. }
            | OpCode::Neg { .. }
            | OpCode::Pos { .. }
            | OpCode::Not { .. }
            | OpCode::BitNot { .. }
            | OpCode::GetPropIc { .. }
            | OpCode::Return { .. }
            | OpCode::SetPropIc { .. }
            | OpCode::GetIndex { .. }
            | OpCode::SetIndex { .. }
            | OpCode::StoreCtx { .. }
            | OpCode::IncLocal { .. }
            | OpCode::DecLocal { .. }
            | OpCode::JumpIfTrue { .. }
            | OpCode::JumpIfFalse { .. }
            | OpCode::JumpIfNullish { .. }
            | OpCode::JumpIfUndef { .. }
            | OpCode::Add { .. }
            | OpCode::AddInt { .. }
            | OpCode::Sub { .. }
            | OpCode::Mul { .. }
            | OpCode::Div { .. }
            | OpCode::Mod { .. }
            | OpCode::BitAnd { .. }
            | OpCode::BitOr { .. }
            | OpCode::BitXor { .. }
            | OpCode::Shl { .. }
            | OpCode::Shr { .. }
            | OpCode::UShr { .. }
            | OpCode::Lt { .. }
            | OpCode::LessInt { .. }
            | OpCode::LtEq { .. }
            | OpCode::Gt { .. }
            | OpCode::GtEq { .. }
            | OpCode::EqEq { .. }
            | OpCode::BangEq { .. }
            | OpCode::StrictEq { .. }
            | OpCode::StrictNe { .. }
    )
}

fn op_uses(op: OpCode) -> impl Iterator<Item = u16> {
    let mut buf = [u16::MAX; 16];
    let mut len = 0usize;
    let mut push = |r: u16| {
        if len < buf.len() {
            buf[len] = r;
            len += 1;
        }
    };
    match op {
        OpCode::Move { src, .. }
        | OpCode::Neg { src, .. }
        | OpCode::Pos { src, .. }
        | OpCode::Not { src, .. }
        | OpCode::BitNot { src, .. }
        | OpCode::GetPropIc { obj: src, .. }
        | OpCode::Return { src } => push(src),
        OpCode::SetPropIc { obj, val, .. } => {
            push(obj);
            push(val);
        }
        OpCode::GetIndex { obj, key, .. } => {
            push(obj);
            push(key);
        }
        OpCode::ObjectKeys { obj, .. } => push(obj),
        OpCode::ForInHasKey { obj, snap, key, .. } => {
            push(obj);
            push(key);
            if snap != u16::MAX {
                push(snap);
                push(snap + 1);
            }
        }
        OpCode::SetIndex { obj, key, val } => {
            push(obj);
            push(key);
            push(val);
        }
        OpCode::StoreCtx { src, .. } => push(src),
        OpCode::Call {
            callee, base, argc, ..
        } => {
            push(callee);
            for i in 0..argc {
                push(base + i);
            }
        }
        OpCode::CallMethod {
            this_reg,
            callee,
            base,
            argc,
            ..
        } => {
            push(this_reg);
            push(callee);
            for i in 0..argc {
                push(base + i);
            }
        }
        OpCode::IncLocal { dst } | OpCode::DecLocal { dst } => push(dst),
        OpCode::JumpIfTrue { cond, .. } | OpCode::JumpIfFalse { cond, .. } => push(cond),
        OpCode::JumpIfNullish { val, .. } | OpCode::JumpIfUndef { val, .. } => push(val),
        OpCode::Add { a, b, .. }
        | OpCode::AddInt { a, b, .. }
        | OpCode::Sub { a, b, .. }
        | OpCode::Mul { a, b, .. }
        | OpCode::Div { a, b, .. }
        | OpCode::Mod { a, b, .. }
        | OpCode::BitAnd { a, b, .. }
        | OpCode::BitOr { a, b, .. }
        | OpCode::BitXor { a, b, .. }
        | OpCode::Shl { a, b, .. }
        | OpCode::Shr { a, b, .. }
        | OpCode::UShr { a, b, .. }
        | OpCode::Lt { a, b, .. }
        | OpCode::LessInt { a, b, .. }
        | OpCode::LtEq { a, b, .. }
        | OpCode::Gt { a, b, .. }
        | OpCode::GtEq { a, b, .. }
        | OpCode::EqEq { a, b, .. }
        | OpCode::BangEq { a, b, .. }
        | OpCode::StrictEq { a, b, .. }
        | OpCode::StrictNe { a, b, .. } => {
            push(a);
            push(b);
        }
        _ => {}
    }
    buf.into_iter().take(len)
}

fn op_defs(op: OpCode) -> Option<u16> {
    op_dst_reg(&op)
}
