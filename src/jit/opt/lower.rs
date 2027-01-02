//! Pass 7: Typed SSA [`OptGraph`] → Cranelift IR lowering.
//!
//! Lowers pure Part D1 arithmetic, bitwise, comparison, constant, control-flow, and
//! guard operations directly into Cranelift IR using the exact `(ctx: *mut JitContext) -> i32`
//! ABI, NaN-boxing layout, and cooperative fuel/stop checks as `crate::jit::cranelift`.
//!
//! All boxing of unboxed `I32`/`U32`/`F64`/`Bool` values for deoptimization or fuel-exhaustion
//! exits happens strictly inside cold exit blocks (`builder.set_cold_block`).

use std::collections::{HashMap, HashSet};
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{Block, BlockArg, InstBuilder, MemFlagsData, SigRef, Value, types};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};

use crate::gc::header::{CellFlags, CellState, encode_word0};
use crate::gc::size_class::SizeClass;
use crate::heap::arena_store::{
    INLINE_ARRAY_CAP, OBJ_FLAG_HOST_COLLECTION_OVERRIDE, OBJ_INLINE_OFFSET, OBJ_SLOT_LEN_OFFSET,
    TA_FLAG_WRITABLE, inline_array_cell_words,
};
use crate::heap::{
    ARRAY_FLAG_INLINE, DictProperties, FAST_META_ARRAY, FAST_META_INLINE_ARRAY, FAST_META_TA_F32,
    FAST_META_TA_F64, FAST_META_TA_I8, FAST_META_TA_I16, FAST_META_TA_I32, FAST_META_TA_U8,
    FAST_META_TA_U8C, FAST_META_TA_U16, FAST_META_TA_U32, FN_FLAG_DIRECT, FN_PROTOTYPE_OFFSET,
    FN_STATE_BOUND_THIS, FN_STATE_OFFSET, FN_STATE_REALM_SHIFT, INLINE_PROP_SLOTS, OBJ_CELL_WORDS,
    PROXY_HANDLER_OFFSET, PROXY_TARGET_OFFSET, STR_ENC_UTF16, STR_FLAG_ASCII,
    STR_FLAT_DATA_BYTE_OFFSET, STR_HASH_BYTE_OFFSET, STR_KIND_FLAT_ASCII, STR_KIND_FLAT_UTF16,
    STR_KIND_LARGE_FLAT, STR_KIND_MASK, STR_KIND_PART, STR_KIND_ROPE, STR_UTF16_LEN_BYTE_OFFSET,
};
use crate::ic::{BuiltinId, GlobalIcSlot, GlobalLexCell};
use crate::jit::cranelift::{
    DeoptFrame, DeoptKind, DeoptSite, JIT_STATUS_BAILOUT, JIT_STATUS_ERROR,
    JIT_STATUS_FUEL_EXHAUSTED, JIT_STATUS_OK_INT,
};
use crate::jit::runtime::{
    DT_FLAG_HAS_REST, DT_FLAG_IS_BASELINE, DT_FLAG_SKIP_LOCAL_INIT, DT_FLAG_UNESCAPED_ARGS,
    DirectCallTarget, JitAllocState, JitContext, JitFrame, JitHelpers, SINGLE_OP_BAILOUT,
    SINGLE_OP_OK, SINGLE_OP_RETURN,
};
use crate::value::{Handle, HeapKind, JsValue};
use crate::vm::FrameStackRaw;

use super::{
    ArithOp, BitOp, BlockId, CmpKind, DomTree, LoopInfo, Op, OptGraph, PropGetEntry, Repr,
    Terminator, ValId,
};

// NaN-boxing constants matching `crate::value` and `crate::jit::cranelift`.
const CANONICAL_NAN: i64 = 0x7ff8_0000_0000_0000_u64 as i64;
const TAG_MASK: i64 = 0xfff8_0000_0000_0000_u64 as i64;
const TAG_PREFIX_MASK: i64 = 0xffff_0000_0000_0000_u64 as i64;
const TAG_INT: i64 = 0xfff9_0000_0000_0000_u64 as i64;
const TAG_BOOL: i64 = 0xfffa_0000_0000_0000_u64 as i64;
const TAG_FALSE: i64 = TAG_BOOL;
const TAG_TRUE: i64 = 0xfffa_0000_0000_0001_u64 as i64;
const TAG_NULL: i64 = 0xfffb_0000_0000_0000_u64 as i64;
const TAG_UNDEFINED: i64 = 0xfffc_0000_0000_0000_u64 as i64;
const TAG_EMPTY: i64 = 0xfffe_0000_0000_0000_u64 as i64;
const FOR_IN_MAX_PROTO_IDX: u32 = 0x00FF_FFFE;
const FOR_IN_NO_PROTO: u64 = 0x00FF_FFFF;
const FOR_IN_MAX_VER: u32 = 0x0FFF_FFFF;
const OBJECT_HANDLE_PREFIX: i64 = 0xfffd_0001_u32 as i64;
const ARRAY_HANDLE_PREFIX: i64 = 0xfffd_0002_u32 as i64;
const MAP_HANDLE_PREFIX: i64 = 0xfffd_0006_u32 as i64;
const SET_HANDLE_PREFIX: i64 = 0xfffd_0007_u32 as i64;
const WEAKMAP_HANDLE_PREFIX: i64 = 0xfffd_000e_u32 as i64;
const PROXY_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::Proxy as u8 as i64);
const TYPED_ARRAY_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::TypedArray as u8 as i64);
const STRING_HANDLE_PREFIX: i64 = 0xfffd_0000_u32 as i64;
const FUNCTION_HANDLE_PREFIX: i64 = 0xfffd_0003_u32 as i64;
const BIGINT_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::BigInt as u8 as i64);
const REGEXP_HANDLE_PREFIX: i64 =
    0xfffd_0000_u32 as i64 | (crate::value::HeapKind::RegExp as u8 as i64);

/// Maps an SSA [`Repr`] to its Cranelift IR scalar type.
#[inline]
fn repr_to_cl_type(repr: Repr) -> types::Type {
    match repr {
        Repr::I32 | Repr::U32 => types::I32,
        Repr::F64 => types::F64,
        Repr::Bool => types::I8,
        Repr::Boxed => types::I64,
    }
}

/// Checks whether every operation and terminator in `graph` can be lowered soundly
/// without mutating the `FunctionBuilder`.
fn graph_supported_for_lowering(graph: &OptGraph) -> bool {
    if graph.blocks.is_empty() || graph.entry.idx() >= graph.blocks.len() {
        return false;
    }

    for bb in &graph.blocks {
        for inst in &bb.insts {
            match &inst.op {
                Op::ConstI32(_)
                | Op::ConstF64(_)
                | Op::ConstBool(_)
                | Op::ConstUndef
                | Op::ConstNull
                | Op::ConstBoxed(_)
                | Op::LoadConstStr { .. }
                | Op::This
                | Op::Nop => {}
                Op::Param(r) | Op::LoadReg { reg: r } => {
                    if *r >= graph.reg_count {
                        return false;
                    }
                }
                Op::BytecodeOp { .. }
                | Op::NewObject { .. }
                | Op::ColdThrow { .. }
                | Op::NewObjectWithShape { .. }
                | Op::NewArray { .. }
                | Op::PushTry { .. }
                | Op::PopTry
                | Op::Typeof { .. }
                | Op::Call { .. }
                | Op::DirectNativeCall { .. }
                | Op::Copy(_)
                | Op::CheckInt { .. }
                | Op::CheckNumber { .. }
                | Op::CheckBool { .. }
                | Op::CheckShape { .. }
                | Op::CheckShapeWritable { .. }
                | Op::CheckSeq { .. }
                | Op::CheckBounds { .. }
                | Op::CheckCallee { .. }
                | Op::CheckNotHole { .. }
                | Op::CheckIterationIntact { .. }
                | Op::CheckFnApplyIntact { .. }
                | Op::CheckArrayMethod { .. }
                | Op::CheckArrayProtoMethod { .. }
                | Op::CheckCollectionProtoMethod { .. }
                | Op::CheckArraySpeciesOk { .. }
                | Op::LoadSeqLen { .. }
                | Op::LoadSeqDataPtr { .. }
                | Op::LoadSeqTag { .. }
                | Op::LoadSeqElement { .. }
                | Op::CheckDenseVecArray { .. }
                | Op::LoadDenseVecLen { .. }
                | Op::LoadDenseVecDataPtr { .. }
                | Op::LoadDenseVecElem { .. }
                | Op::StoreSeqElement { .. }
                | Op::ArrayNewDense { .. }
                | Op::ArrayPushOne { .. }
                | Op::CollectionCall { .. }
                | Op::GetGlobal { .. }
                | Op::GetGlobalDirect { .. }
                | Op::SetGlobal { .. }
                | Op::LoadCtx { .. }
                | Op::LoadFnCtx { .. }
                | Op::LoadCtxFrom { .. }
                | Op::StoreCtx { .. }
                | Op::StoreCtxChecked { .. }
                | Op::StoreCtxFrom { .. }
                | Op::GetProp { .. }
                | Op::GetPropPoly { .. }
                | Op::GetSuperProp { .. }
                | Op::GetPropMega { .. }
                | Op::GetArrayProtoProp { .. }
                | Op::GetPropProxy { .. }
                | Op::ConcatN { .. }
                | Op::GetIndexSlow { .. }
                | Op::GetIndexKeyed { .. }
                | Op::HasProp { .. }
                | Op::ObjectKeys { .. }
                | Op::ForInSnapShape { .. }
                | Op::ForInSnapPacked { .. }
                | Op::ForInHasKey { .. }
                | Op::GetPrivate { .. }
                | Op::SetProp { .. }
                | Op::SetPropPoly { .. }
                | Op::SetPropMega { .. }
                | Op::SetPropTransition { .. }
                | Op::SetPrivate { .. }
                | Op::LoadField { .. }
                | Op::StoreField { .. }
                | Op::UnboxI32(_)
                | Op::UnboxF64(_)
                | Op::UnboxBool(_)
                | Op::BoxI32(_)
                | Op::BoxF64(_)
                | Op::BoxBool(_)
                | Op::I32ToF64(_)
                | Op::F64ToI32(_)
                | Op::TruncF64ToI32 { .. }
                | Op::ArithI32 { .. }
                | Op::ArithI32Wrap { .. }
                | Op::ArithF64 { .. }
                | Op::BitI32 { .. }
                | Op::CmpI32 { .. }
                | Op::CmpF64 { .. }
                | Op::NotBool(_) => {}
                Op::CmpBoxed { .. }
                | Op::GenericArith { .. }
                | Op::GenericBit { .. }
                | Op::GenericToNumeric { .. }
                | Op::Truthy(_) => {}
                _ => return false,
            }
        }
    }
    true
}

/// Lowers `graph` into Cranelift IR on `builder`.
///
/// The caller must already have configured `builder.func.signature` to `(ctx: ptr_ty) -> i32`.
/// Returns `Some(deopt_sites)` on success, or `None` (without touching `builder`) if `graph`
/// contains any operation not yet supported by this lowering pass.
static OPT_FAIL_COUNTS: [std::sync::atomic::AtomicU32; 256] =
    [const { std::sync::atomic::AtomicU32::new(0) }; 256];

#[inline]
fn opt_fail_mix(seed: u64, site: u64) -> u32 {
    let mut x = seed.wrapping_add(site.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) % 5) as u32 + 1
}

extern "C" fn opt_fail_should_deopt(slot: u32, threshold: u32) -> i32 {
    let idx = (slot as usize) & 255;
    let prev = OPT_FAIL_COUNTS[idx].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    i32::from(prev.wrapping_add(1) == threshold)
}

/// Returns `true` when `graph` satisfies the register-passing fast direct call ABI rules:
/// at most 4 parameters, a concrete `proto_id`, and no operations requiring `ctx.regs_ptr`,
/// captured lexical context, or `try`/`catch` frames.
pub fn is_graph_fast_call_eligible(graph: &OptGraph) -> bool {
    if graph.param_count > 4 || graph.proto_id == u32::MAX {
        return false;
    }
    for bb in &graph.blocks {
        for inst in &bb.insts {
            if matches!(
                inst.op,
                Op::BytecodeOp { .. }
                    | Op::LoadCtx { .. }
                    | Op::LoadFnCtx { .. }
                    | Op::LoadCtxFrom { .. }
                    | Op::StoreCtx { .. }
                    | Op::StoreCtxChecked { .. }
                    | Op::StoreCtxFrom { .. }
                    | Op::PushTry { .. }
                    | Op::PopTry
                    | Op::GetPrivate { .. }
                    | Op::SetPrivate { .. }
                    | Op::SetGlobal { .. }
                    | Op::LoadConstStr { .. }
                    | Op::GetSuperProp { .. }
            ) {
                return false;
            }
        }
    }
    true
}

fn graph_has_calls(graph: &OptGraph) -> bool {
    for bb in &graph.blocks {
        for inst in &bb.insts {
            if matches!(
                inst.op,
                Op::Call { .. } | Op::DirectNativeCall { .. } | Op::CollectionCall { .. }
            ) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` when `graph` only contains operations whose `fast_call_abi` lowering
/// loads `ctx.helpers` on demand in cold blocks (never reading `LowerState::helpers_ptr`).
fn graph_needs_helpers_ptr(graph: &OptGraph) -> bool {
    for bb in &graph.blocks {
        for inst in &bb.insts {
            if !matches!(
                inst.op,
                Op::Param(_)
                    | Op::LoadReg { .. }
                    | Op::This
                    | Op::ConstI32(_)
                    | Op::ConstF64(_)
                    | Op::ConstBool(_)
                    | Op::ConstNull
                    | Op::ConstUndef
                    | Op::ConstBoxed(_)
                    | Op::CheckInt { .. }
                    | Op::CheckNumber { .. }
                    | Op::CheckBool { .. }
                    | Op::CheckShape { .. }
                    | Op::UnboxI32(_)
                    | Op::UnboxF64(_)
                    | Op::UnboxBool(_)
                    | Op::BoxI32(_)
                    | Op::BoxF64(_)
                    | Op::BoxBool(_)
                    | Op::I32ToF64(_)
                    | Op::F64ToI32(_)
                    | Op::TruncF64ToI32 { .. }
                    | Op::ArithI32 { .. }
                    | Op::ArithI32Wrap { .. }
                    | Op::ArithF64 { .. }
                    | Op::BitI32 { .. }
                    | Op::CmpI32 { .. }
                    | Op::CmpF64 { .. }
                    | Op::NotBool(_)
                    | Op::Truthy(_)
                    | Op::GetGlobal { .. }
                    | Op::GetProp { .. }
                    | Op::LoadField { .. }
                    | Op::Call { .. }
            ) {
                return true;
            }
        }
    }
    false
}

#[derive(Clone, Copy, Debug)]
struct SelfGlobalSpec {
    name_idx: u16,
}

/// Detects a pure self-recursive `fast_call_abi` function that calls itself solely
/// through a single global binding `name_idx` and never executes `Op::This` or any
/// global-mutating op. When present, the external entry verifies the global binding
/// once and recursive self-calls pass `TAG_EMPTY` in `this_bits` to skip both
/// `Op::GetGlobal` and callee header/realm/bound checks.
fn detect_self_global_spec(graph: &OptGraph) -> Option<SelfGlobalSpec> {
    if graph.proto_id == u32::MAX {
        return None;
    }
    let mut get_global_vals: std::collections::HashMap<ValId, u16> =
        std::collections::HashMap::new();
    let mut self_name_idx: Option<u16> = None;
    let mut self_call_count = 0usize;

    for bb in &graph.blocks {
        for inst in &bb.insts {
            match &inst.op {
                Op::Param(_)
                | Op::LoadReg { .. }
                | Op::ConstI32(_)
                | Op::ConstF64(_)
                | Op::ConstBool(_)
                | Op::ConstNull
                | Op::ConstUndef
                | Op::ConstBoxed(_)
                | Op::Copy(_)
                | Op::CheckInt { .. }
                | Op::CheckNumber { .. }
                | Op::CheckBool { .. }
                | Op::CheckShape { .. }
                | Op::UnboxI32(_)
                | Op::UnboxF64(_)
                | Op::UnboxBool(_)
                | Op::BoxI32(_)
                | Op::BoxF64(_)
                | Op::BoxBool(_)
                | Op::I32ToF64(_)
                | Op::F64ToI32(_)
                | Op::TruncF64ToI32 { .. }
                | Op::ArithI32 { .. }
                | Op::ArithI32Wrap { .. }
                | Op::ArithF64 { .. }
                | Op::BitI32 { .. }
                | Op::CmpI32 { .. }
                | Op::CmpF64 { .. }
                | Op::NotBool(_)
                | Op::Truthy(_)
                | Op::Nop
                | Op::CheckValidityCell { .. }
                | Op::LoadField { .. } => {}
                Op::GetGlobal {
                    name_idx,
                    allow_missing_for_typeof,
                    frame,
                } => {
                    if *allow_missing_for_typeof {
                        return None;
                    }
                    let op_proto_id = graph
                        .frames
                        .get(*frame as usize)
                        .map_or(graph.proto_id, |fs| fs.proto_id);
                    if op_proto_id != graph.proto_id {
                        return None;
                    }
                    if let Some(prev) = self_name_idx {
                        if prev != *name_idx {
                            return None;
                        }
                    } else {
                        self_name_idx = Some(*name_idx);
                    }
                    get_global_vals.insert(inst.id, *name_idx);
                }
                Op::Call {
                    callee,
                    expected_proto,
                    args,
                    has_own_prop_kind,
                    frame,
                    ..
                } => {
                    if *expected_proto != Some(graph.proto_id)
                        || args.len() > 4
                        || *has_own_prop_kind != 0
                    {
                        return None;
                    }
                    let op_proto_id = graph
                        .frames
                        .get(*frame as usize)
                        .map_or(graph.proto_id, |fs| fs.proto_id);
                    if op_proto_id != graph.proto_id {
                        return None;
                    }
                    let &g_name = get_global_vals.get(callee)?;
                    if self_name_idx != Some(g_name) {
                        return None;
                    }
                    self_call_count += 1;
                }
                _ => return None,
            }
        }
    }

    let name_idx = self_name_idx?;
    if self_call_count == 0 {
        return None;
    }

    // Ensure no `GetGlobal` value escapes to any operand other than the `callee`
    // of a self `Op::Call` (never as `this`, argument, branch condition, or return).
    for bb in &graph.blocks {
        for inst in &bb.insts {
            if let Op::Call {
                callee,
                this_val,
                args,
                ..
            } = &inst.op
            {
                if get_global_vals.contains_key(this_val)
                    || args.iter().any(|a| get_global_vals.contains_key(a))
                {
                    return None;
                }
                let _ = callee;
            } else {
                let mut escaped = false;
                crate::jit::opt::visit_op_operands(&inst.op, |v| {
                    if get_global_vals.contains_key(&v) {
                        escaped = true;
                    }
                });
                if escaped {
                    return None;
                }
            }
        }
        for phi in &bb.phis {
            if phi
                .args
                .iter()
                .any(|&(_, v)| get_global_vals.contains_key(&v))
            {
                return None;
            }
        }
        match bb.term {
            Terminator::Branch { cond, .. } if get_global_vals.contains_key(&cond) => return None,
            Terminator::Return(v) if get_global_vals.contains_key(&v) => return None,
            _ => {}
        }
    }

    Some(SelfGlobalSpec { name_idx })
}

/// Returns `true` when `graph` requires `arena_base` / `arena_mask` loaded in the prologue.
fn graph_needs_arena(graph: &OptGraph, has_self_global: bool) -> bool {
    for bb in &graph.blocks {
        for inst in &bb.insts {
            match inst.op {
                Op::Param(_)
                | Op::This
                | Op::ConstI32(_)
                | Op::ConstF64(_)
                | Op::ConstBool(_)
                | Op::ConstNull
                | Op::ConstUndef
                | Op::ConstBoxed(_)
                | Op::Copy(_)
                | Op::CheckInt { .. }
                | Op::CheckNumber { .. }
                | Op::CheckBool { .. }
                | Op::UnboxI32(_)
                | Op::UnboxF64(_)
                | Op::UnboxBool(_)
                | Op::BoxI32(_)
                | Op::BoxF64(_)
                | Op::BoxBool(_)
                | Op::I32ToF64(_)
                | Op::F64ToI32(_)
                | Op::TruncF64ToI32 { .. }
                | Op::ArithI32 { .. }
                | Op::ArithI32Wrap { .. }
                | Op::ArithF64 { .. }
                | Op::BitI32 { .. }
                | Op::CmpI32 { .. }
                | Op::CmpF64 { .. }
                | Op::NotBool(_) => {}
                Op::GetGlobal { .. } | Op::Call { .. } if has_self_global => {}
                _ => return true,
            }
        }
    }
    false
}

/// Returns `true` when `graph` only contains operations whose Rust helper calls
/// explicitly maintain `ctx.jit_fp` on demand, so `fast_call_abi` entry/exit can
/// skip the `jit_fp` store and `[rbp]` load+store on the hot path.
fn graph_fast_call_lazy_jit_fp(graph: &OptGraph) -> bool {
    for bb in &graph.blocks {
        for inst in &bb.insts {
            if !matches!(
                inst.op,
                Op::Param(_)
                    | Op::LoadReg { .. }
                    | Op::This
                    | Op::ConstI32(_)
                    | Op::ConstF64(_)
                    | Op::ConstBool(_)
                    | Op::ConstNull
                    | Op::ConstUndef
                    | Op::ConstBoxed(_)
                    | Op::CheckInt { .. }
                    | Op::CheckNumber { .. }
                    | Op::CheckBool { .. }
                    | Op::CheckShape { .. }
                    | Op::UnboxI32(_)
                    | Op::UnboxF64(_)
                    | Op::UnboxBool(_)
                    | Op::BoxI32(_)
                    | Op::BoxF64(_)
                    | Op::BoxBool(_)
                    | Op::I32ToF64(_)
                    | Op::F64ToI32(_)
                    | Op::TruncF64ToI32 { .. }
                    | Op::ArithI32 { .. }
                    | Op::ArithI32Wrap { .. }
                    | Op::BitI32 { .. }
                    | Op::CmpI32 { .. }
                    | Op::CmpF64 { .. }
                    | Op::NotBool(_)
                    | Op::Truthy(_)
                    | Op::GetGlobal { .. }
                    | Op::GetProp { .. }
                    | Op::LoadField { .. }
                    | Op::Call { .. }
            ) {
                return false;
            }
        }
    }
    true
}

/// Deduplicated `SourceLoc` metadata produced while lowering an [`OptGraph`].
#[derive(Debug, Default)]
pub struct OptSrcLocs {
    /// Maps 0-based index (encoded in Cranelift as `SourceLoc::new(idx + 1)`)
    /// to `(outer_pc, inline_chain_id)` where `inline_chain_id == u32::MAX` means not inlined.
    pub entries: Vec<(u32, u32)>,
    /// Deduplicated innermost-to-outermost `(proto_id, pc)` chains for inlined frames.
    pub inline_chains: Vec<Box<[(u32, u32)]>>,
}

/// Lowers a typed SSA [`OptGraph`] into Cranelift IR using the standard `(ctx) -> i32` ABI.
pub fn lower_to_cranelift(
    builder: &mut FunctionBuilder<'_>,
    graph: &OptGraph,
    ptr_ty: types::Type,
    call_conv: CallConv,
    has_fuel_limit: bool,
    omit_try_ops: bool,
) -> Option<(Vec<DeoptSite>, OptSrcLocs)> {
    lower_to_cranelift_inner(
        builder,
        graph,
        ptr_ty,
        call_conv,
        has_fuel_limit,
        omit_try_ops,
        false,
        0,
        0,
    )
}

/// Lowers a typed SSA [`OptGraph`] into Cranelift IR using the register-passing
/// fast direct call ABI: `(ctx: ptr_ty, this: i64, a0: i64, a1: i64, a2: i64, a3: i64) -> i64`.
#[allow(clippy::too_many_arguments)]
pub fn lower_to_cranelift_fast_call(
    builder: &mut FunctionBuilder<'_>,
    graph: &OptGraph,
    ptr_ty: types::Type,
    call_conv: CallConv,
    has_fuel_limit: bool,
    omit_try_ops: bool,
    live_global_ics_base: usize,
    live_global_ics_len: usize,
) -> Option<(Vec<DeoptSite>, OptSrcLocs)> {
    if !is_graph_fast_call_eligible(graph) {
        return None;
    }
    lower_to_cranelift_inner(
        builder,
        graph,
        ptr_ty,
        call_conv,
        has_fuel_limit,
        omit_try_ops,
        true,
        live_global_ics_base,
        live_global_ics_len,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_to_cranelift_inner(
    builder: &mut FunctionBuilder<'_>,
    graph: &OptGraph,
    ptr_ty: types::Type,
    call_conv: CallConv,
    has_fuel_limit: bool,
    omit_try_ops: bool,
    fast_call_abi: bool,
    live_global_ics_base: usize,
    live_global_ics_len: usize,
) -> Option<(Vec<DeoptSite>, OptSrcLocs)> {
    if !graph_supported_for_lowering(graph) {
        return None;
    }
    let fast_call_non_leaf = fast_call_abi && graph_has_calls(graph);
    let lazy_jit_fp = fast_call_abi && graph_fast_call_lazy_jit_fp(graph);
    let needs_helpers_ptr = !fast_call_abi || graph_needs_helpers_ptr(graph);

    let dom = DomTree::compute(graph);
    let loops = LoopInfo::find_loops(graph, &dom);

    // Precompute backedge set `(src_bb, dst_bb)` where `dst_bb` is a loop header
    // and `src_bb` lies in that loop's body, plus any RPO backedge so irreducible
    // loops also receive the cooperative stop check.
    let mut backedges: HashSet<(BlockId, BlockId)> = HashSet::new();
    for lp in &loops.loops {
        for &latch in &lp.latches {
            backedges.insert((latch, lp.header));
        }
    }
    let mut rpo_pos = vec![usize::MAX; graph.blocks.len()];
    for (pos, &bb) in dom.rpo.iter().enumerate() {
        rpo_pos[bb.idx()] = pos;
    }
    for &bb in &dom.rpo {
        let src_pos = rpo_pos[bb.idx()];
        for succ in graph.blocks[bb.idx()].term.succs().into_iter().flatten() {
            if rpo_pos[succ.idx()] <= src_pos {
                backedges.insert((bb, succ));
            }
        }
    }

    // Import `float_mod(f64, f64) -> f64` signature for `ArithF64 { op: Mod }`.
    let opt_fail_seed = std::env::var("OPT_FAIL")
        .ok()
        .and_then(|s| s.parse::<u64>().ok());
    let opt_fail_sig = opt_fail_seed.map(|_| {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    });
    let float_mod_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::F64));
        builder.import_signature(sig)
    };
    let barrier_cell_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let get_global_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let get_global_3_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let str_eq_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let bigint_binop_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let array_species_ok_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let array_push_one_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let ctx_val_3_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let array_slice_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let array_index_of_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let get_prop_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let concat_n_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let set_prop_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let set_prop_transition_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I8));
        builder.import_signature(sig)
    };
    let exec_single_op_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let runtime_op_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let call_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let is_truthy_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let direct_fn_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let resume_child_in_place_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let release_frame_extras_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        builder.import_signature(sig)
    };
    let grow_call_buffers_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let new_object_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let new_array_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let push_try_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        builder.import_signature(sig)
    };
    let pop_try_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        builder.import_signature(sig)
    };
    let typeof_val_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let i32_to_str_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let string_char_at_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let string_slice_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32));
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let fast_call_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty)); // ctx
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // this_bits
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // a0
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // a1
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // a2
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // a3
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };
    let self_func_ref = if fast_call_abi && cfg!(target_arch = "x86_64") {
        let has_self_call = graph.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    &inst.op,
                    Op::Call {
                        expected_proto: Some(pid),
                        args,
                        ..
                    } if *pid == graph.proto_id && args.len() <= 4
                )
            })
        });
        if has_self_call {
            let name_ref = builder
                .func
                .declare_imported_user_function(cranelift_codegen::ir::UserExternalName::new(0, 0));
            Some(
                builder
                    .func
                    .import_function(cranelift_codegen::ir::ExtFuncData {
                        name: cranelift_codegen::ir::ExternalName::User(name_ref),
                        signature: fast_call_sig,
                        colocated: true,
                        patchable: false,
                    }),
            )
        } else {
            None
        }
    } else {
        None
    };
    let fast_call_exit_sig = {
        let mut sig = cranelift_codegen::ir::Signature::new(call_conv);
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty)); // ctx
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32)); // child_proto_id
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32)); // resume_pc
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32)); // deopt_site_id
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32)); // status
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I64)); // child_this_bits
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(ptr_ty)); // regs_buf_ptr
        sig.params
            .push(cranelift_codegen::ir::AbiParam::new(types::I32)); // reg_count
        sig.returns
            .push(cranelift_codegen::ir::AbiParam::new(types::I64));
        builder.import_signature(sig)
    };

    // Create entry block and load invariant fields from `JitContext`.
    let entry_cl = builder.create_block();
    builder.append_block_params_for_function_params(entry_cl);
    builder.switch_to_block(entry_cl);
    let self_global_spec = if fast_call_abi && self_func_ref.is_some() {
        detect_self_global_spec(graph)
    } else {
        None
    };
    let needs_arena = !fast_call_abi || graph_needs_arena(graph, self_global_spec.is_some());
    let needs_stop_word = true;
    let (self_global_valid_var, self_global_epoch_var) = if self_global_spec.is_some() {
        (
            Some(builder.declare_var(types::I8)),
            Some(builder.declare_var(types::I64)),
        )
    } else {
        (None, None)
    };

    let entry_params: Vec<Value> = builder.block_params(entry_cl).to_vec();
    let ctx_ptr = entry_params[0];
    if !lazy_jit_fp {
        let entry_fp = builder.ins().get_frame_pointer(ptr_ty);
        builder.ins().store(
            MemFlagsData::trusted(),
            entry_fp,
            ctx_ptr,
            offset_of!(JitContext, jit_fp) as i32,
        );
    }

    let (regs_ptr, this_bits, fast_call_params, saved_fc_depth_32) = if fast_call_abi {
        let check_fail_blk = builder.create_block();
        builder.set_cold_block(check_fail_blk);
        let grow_blk = builder.create_block();
        builder.set_cold_block(grow_blk);
        let fallback_blk = builder.create_block();
        builder.set_cold_block(fallback_blk);
        let ok_blk = builder.create_block();
        let ok_fc_depth_32 = builder.append_block_param(ok_blk, types::I32);
        let probe_slot =
            builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let depth_check_blk = if let Some(spec) = self_global_spec {
            let ext_entry_blk = builder.create_block();
            builder.set_cold_block(ext_entry_blk);
            let dchk_blk = builder.create_block();
            let fast_chk_blk = builder.create_block();
            // Internal recursive calls pass `TAG_EMPTY` in `this_bits` (impossible
            // for any real JS call). External calls verify the global binding once.
            // On the internal path, skip chasing `ctx.frame_stack -> len/cap` when
            // `fast_call_depth < 1024` and the native stack has headroom.
            let is_internal = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, entry_params[1], TAG_EMPTY);
            builder
                .ins()
                .brif(is_internal, fast_chk_blk, &[], ext_entry_blk, &[]);

            builder.switch_to_block(fast_chk_blk);
            let fast_fc_d = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, fast_call_depth) as i32,
            );
            let fast_d_ok = builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, fast_fc_d, 1024);
            let fast_sp_lim = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, native_stack_limit) as i32,
            );
            let fast_cur_sp = builder.ins().stack_addr(ptr_ty, probe_slot, 0);
            let fast_sp_ok =
                builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, fast_cur_sp, fast_sp_lim);
            let mut fast_ok = builder.ins().band(fast_d_ok, fast_sp_ok);
            if has_fuel_limit {
                let fuel_chk = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    ctx_ptr,
                    offset_of!(JitContext, fuel) as i32,
                );
                let fuel_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, fuel_chk, 0);
                fast_ok = builder.ins().band(fast_ok, fuel_ok);
            }
            builder.ins().brif(
                fast_ok,
                ok_blk,
                &[BlockArg::Value(fast_fc_d)],
                dchk_blk,
                &[],
            );

            builder.switch_to_block(ext_entry_blk);
            let verify_fn_blk = builder.create_block();
            let gval_param = builder.append_block_param(verify_fn_blk, types::I64);
            let realm_idx = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, realm_index) as i32,
            );
            let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
            let slot_ok_blk = builder.create_block();
            builder
                .ins()
                .brif(is_realm0, slot_ok_blk, &[], fallback_blk, &[]);

            builder.switch_to_block(slot_ok_blk);
            let got_slot_blk = builder.create_block();
            let slot_ptr_param = builder.append_block_param(got_slot_blk, ptr_ty);
            if live_global_ics_base != 0 && usize::from(spec.name_idx) < live_global_ics_len {
                let slot_addr = live_global_ics_base
                    + usize::from(spec.name_idx) * std::mem::size_of::<GlobalIcSlot>();
                let sp = builder.ins().iconst(ptr_ty, slot_addr as i64);
                builder.ins().jump(got_slot_blk, &[BlockArg::Value(sp)]);
            } else {
                let dt_len = builder.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    ctx_ptr,
                    offset_of!(JitContext, direct_targets_len) as i32,
                );
                let pid_c = builder.ins().iconst(ptr_ty, i64::from(graph.proto_id));
                let dt_ok = builder.ins().icmp(IntCC::UnsignedLessThan, pid_c, dt_len);
                let load_dt_blk = builder.create_block();
                builder
                    .ins()
                    .brif(dt_ok, load_dt_blk, &[], fallback_blk, &[]);

                builder.switch_to_block(load_dt_blk);
                let dt_ptr = builder.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    ctx_ptr,
                    offset_of!(JitContext, direct_targets_ptr) as i32,
                );
                let dt_stride = builder
                    .ins()
                    .iconst(ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
                let dt_off = builder.ins().imul(pid_c, dt_stride);
                let dt_entry = builder.ins().iadd(dt_ptr, dt_off);
                let ics_len = builder.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    dt_entry,
                    offset_of!(DirectCallTarget, global_ics_len) as i32,
                );
                let ics_ptr = builder.ins().load(
                    ptr_ty,
                    MemFlagsData::trusted(),
                    dt_entry,
                    offset_of!(DirectCallTarget, global_ics_ptr) as i32,
                );
                let idx_c = builder.ins().iconst(ptr_ty, i64::from(spec.name_idx));
                let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
                let ics_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
                let ics_ok = builder.ins().band(in_b, ics_nz);
                let calc_slot_blk = builder.create_block();
                builder
                    .ins()
                    .brif(ics_ok, calc_slot_blk, &[], fallback_blk, &[]);

                builder.switch_to_block(calc_slot_blk);
                let byte_off = builder.ins().iconst(
                    ptr_ty,
                    (usize::from(spec.name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
                );
                let sp = builder.ins().iadd(ics_ptr, byte_off);
                builder.ins().jump(got_slot_blk, &[BlockArg::Value(sp)]);
            }

            builder.switch_to_block(got_slot_blk);
            let lex_probe_blk = builder.create_block();
            let lex_hit_blk = builder.create_block();
            let check_var_blk = builder.create_block();
            let var_arena_blk = builder.create_block();
            let var_dict_blk = builder.create_block();
            let var_dict_hit_blk = builder.create_block();
            let var_hit_blk = builder.create_block();
            let var_ptr_param = builder.append_block_param(var_hit_blk, ptr_ty);
            let check_epoch_blk = builder.create_block();
            let check_e1_blk = builder.create_block();
            let hit0_blk = builder.create_block();
            let hit1_blk = builder.create_block();

            let lex_slot = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                slot_ptr_param,
                offset_of!(GlobalIcSlot, lex_slot) as i32,
            );
            let is_lex =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
            builder
                .ins()
                .brif(is_lex, lex_probe_blk, &[], check_var_blk, &[]);

            builder.switch_to_block(lex_probe_blk);
            let lex_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_lex_ptr) as i32,
            );
            let lex_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_lex_len) as i32,
            );
            let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
            let lex_ib = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
            let lex_ok = builder.ins().band(lex_ptr_ok, lex_ib);
            builder
                .ins()
                .brif(lex_ok, lex_hit_blk, &[], fallback_blk, &[]);

            builder.switch_to_block(lex_hit_blk);
            let lex_slot_ext = if ptr_ty == types::I32 {
                lex_slot
            } else {
                builder.ins().uextend(ptr_ty, lex_slot)
            };
            let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
            let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
            let init_b = builder.ins().load(
                types::I8,
                MemFlagsData::trusted(),
                cell_ptr,
                offset_of!(GlobalLexCell, initialized) as i32,
            );
            let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, init_b, 0);
            let lex_load_blk = builder.create_block();
            builder
                .ins()
                .brif(is_init, lex_load_blk, &[], fallback_blk, &[]);
            builder.switch_to_block(lex_load_blk);
            let lex_val = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                cell_ptr,
                offset_of!(GlobalLexCell, value_bits) as i32,
            );
            builder
                .ins()
                .jump(verify_fn_blk, &[BlockArg::Value(lex_val)]);

            builder.switch_to_block(check_var_blk);
            let struct_epoch_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_struct_epoch_ptr) as i32,
            );
            let cur_struct_epoch =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
            let var_struct_epoch = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr_param,
                offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
            );
            let se_nz = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
            let se_eq = builder
                .ins()
                .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
            let var_ok = builder.ins().band(se_nz, se_eq);
            builder
                .ins()
                .brif(var_ok, var_arena_blk, &[], check_epoch_blk, &[]);

            builder.switch_to_block(var_arena_blk);
            let var_cell_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                slot_ptr_param,
                offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
            );
            let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
            builder.ins().brif(
                var_ptr_ok,
                var_hit_blk,
                &[BlockArg::Value(var_cell_ptr)],
                var_dict_blk,
                &[],
            );

            builder.switch_to_block(var_dict_blk);
            let var_dict_idx = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                slot_ptr_param,
                offset_of!(GlobalIcSlot, var_dict_idx) as i32,
            );
            let dict_idx_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, var_dict_idx, i64::from(u32::MAX as i32));
            let dict_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_dict_entries_ptr) as i32,
            );
            let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
            let dict_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_dict_entries_len) as i32,
            );
            let dict_ib = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
            let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
            let dict_ok = builder.ins().band(dict_ok, dict_ib);
            builder
                .ins()
                .brif(dict_ok, var_dict_hit_blk, &[], check_epoch_blk, &[]);

            builder.switch_to_block(var_dict_hit_blk);
            let dict_idx_ext = if ptr_ty == types::I32 {
                var_dict_idx
            } else {
                builder.ins().uextend(ptr_ty, var_dict_idx)
            };
            let stride = builder
                .ins()
                .iconst(ptr_ty, crate::heap::DictProperties::ENTRY_STRIDE as i64);
            let entry_off = builder.ins().imul(dict_idx_ext, stride);
            let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
            let dict_val_ptr = builder.ins().iadd_imm_s(
                entry_ptr,
                crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
            );
            builder
                .ins()
                .jump(var_hit_blk, &[BlockArg::Value(dict_val_ptr)]);

            builder.switch_to_block(var_hit_blk);
            let var_val = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), var_ptr_param, 0);
            builder
                .ins()
                .jump(verify_fn_blk, &[BlockArg::Value(var_val)]);

            builder.switch_to_block(check_epoch_blk);
            let epoch_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_epoch_ptr) as i32,
            );
            let cur_epoch = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), epoch_ptr, 0);
            let e0_epoch = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr_param,
                (offset_of!(GlobalIcSlot, e0) + offset_of!(crate::vm::GlobalIcEntry, epoch)) as i32,
            );
            let e_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_epoch, 0);
            let same_e0 = builder.ins().icmp(IntCC::Equal, e0_epoch, cur_epoch);
            let hit0 = builder.ins().band(e_nz, same_e0);
            builder.ins().brif(hit0, hit0_blk, &[], check_e1_blk, &[]);

            builder.switch_to_block(check_e1_blk);
            let e1_epoch = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr_param,
                (offset_of!(GlobalIcSlot, e1) + offset_of!(crate::vm::GlobalIcEntry, epoch)) as i32,
            );
            let same_e1 = builder.ins().icmp(IntCC::Equal, e1_epoch, cur_epoch);
            let hit1 = builder.ins().band(e_nz, same_e1);
            builder.ins().brif(hit1, hit1_blk, &[], fallback_blk, &[]);

            builder.switch_to_block(hit0_blk);
            let v0 = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr_param,
                (offset_of!(GlobalIcSlot, e0) + offset_of!(crate::vm::GlobalIcEntry, value)) as i32,
            );
            builder.ins().jump(verify_fn_blk, &[BlockArg::Value(v0)]);

            builder.switch_to_block(hit1_blk);
            let v1 = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr_param,
                (offset_of!(GlobalIcSlot, e1) + offset_of!(crate::vm::GlobalIcEntry, value)) as i32,
            );
            builder.ins().jump(verify_fn_blk, &[BlockArg::Value(v1)]);

            builder.switch_to_block(verify_fn_blk);
            let ext_arena_base = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, arena_base) as i32,
            );
            let arena_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_arena_base, 0);
            let prefix = builder.ins().ushr_imm_u(gval_param, 32);
            let is_fn = builder
                .ins()
                .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
            let cell_off = builder.ins().ireduce(types::I32, gval_param);
            let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
            let g1 = builder.ins().band(arena_ok, is_fn);
            let g1 = builder.ins().band(g1, off_nz);
            let hdr_blk = builder.create_block();
            builder.ins().brif(g1, hdr_blk, &[], fallback_blk, &[]);

            builder.switch_to_block(hdr_blk);
            let ext_arena_mask_i32 = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, arena_mask) as i32,
            );
            let ext_arena_mask = if ptr_ty == types::I32 {
                ext_arena_mask_i32
            } else {
                builder.ins().uextend(ptr_ty, ext_arena_mask_i32)
            };
            let off_ptr = if ptr_ty == types::I32 {
                cell_off
            } else {
                builder.ins().uextend(ptr_ty, cell_off)
            };
            let masked = builder.ins().band(off_ptr, ext_arena_mask);
            let byte_off = builder.ins().ishl_imm_s(masked, 3);
            let fn_hdr = builder.ins().iadd(ext_arena_base, byte_off);
            let actual_proto_id =
                builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
            let proto_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, actual_proto_id, i64::from(graph.proto_id));
            let fn_flags = builder
                .ins()
                .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
            let direct_bit = builder
                .ins()
                .band_imm_s(fn_flags, i64::from(FN_FLAG_DIRECT.bits()));
            let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
            let fn_state =
                builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
            let fn_realm_idx = builder
                .ins()
                .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
            let same_realm = builder.ins().icmp(IntCC::Equal, fn_realm_idx, realm_idx);
            let bound_bit = builder
                .ins()
                .band_imm_s(fn_state, i64::from(FN_STATE_BOUND_THIS));
            let not_bound = builder.ins().icmp_imm_s(IntCC::Equal, bound_bit, 0);
            let g2 = builder.ins().band(proto_ok, is_direct);
            let g2 = builder.ins().band(g2, same_realm);
            let g2 = builder.ins().band(g2, not_bound);
            builder.ins().brif(g2, dchk_blk, &[], fallback_blk, &[]);
            dchk_blk
        } else {
            let dchk_blk = builder.create_block();
            builder.ins().jump(dchk_blk, &[]);
            dchk_blk
        };

        builder.switch_to_block(depth_check_blk);
        // Fast-call entry check: verify call depth and fuel BEFORE mutating any state.
        let frame_stack = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, frame_stack) as i32,
        );
        let jf_len = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, len) as i32,
        );
        let jf_cap = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, cap) as i32,
        );
        let fc_depth_32 = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, fast_call_depth) as i32,
        );
        let fc_depth = if ptr_ty == types::I32 {
            fc_depth_32
        } else {
            builder.ins().uextend(ptr_ty, fc_depth_32)
        };
        let total_depth = builder.ins().iadd(jf_len, fc_depth);
        let next_depth = builder.ins().iadd_imm_s(total_depth, 1);
        let depth_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, next_depth, jf_cap);
        let stack_limit = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, native_stack_limit) as i32,
        );
        let cur_sp = builder.ins().stack_addr(ptr_ty, probe_slot, 0);
        let stack_ok = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_sp, stack_limit);
        let mut non_cap_ok = stack_ok;
        if has_fuel_limit {
            let fuel_chk = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, fuel) as i32,
            );
            let fuel_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, fuel_chk, 0);
            non_cap_ok = builder.ins().band(non_cap_ok, fuel_ok);
        }
        let entry_ok = builder.ins().band(non_cap_ok, depth_ok);
        builder.ins().brif(
            entry_ok,
            ok_blk,
            &[BlockArg::Value(fc_depth_32)],
            check_fail_blk,
            &[],
        );
        builder.switch_to_block(check_fail_blk);
        builder
            .ins()
            .brif(non_cap_ok, grow_blk, &[], fallback_blk, &[]);
        builder.switch_to_block(grow_blk);
        let grow_helpers_ptr = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            ctx_ptr,
            offset_of!(JitContext, helpers) as i32,
        );
        let grow_fn = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            grow_helpers_ptr,
            offset_of!(JitHelpers, grow_call_buffers) as i32,
        );
        let zero_reg_top = builder.ins().iconst(ptr_ty, 0);
        let saved_grow_fp = if lazy_jit_fp {
            let old = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, jit_fp) as i32,
            );
            let fp = builder.ins().get_frame_pointer(ptr_ty);
            builder.ins().store(
                MemFlagsData::trusted(),
                fp,
                ctx_ptr,
                offset_of!(JitContext, jit_fp) as i32,
            );
            Some(old)
        } else {
            None
        };
        let grow_call =
            builder
                .ins()
                .call_indirect(grow_call_buffers_sig, grow_fn, &[ctx_ptr, zero_reg_top]);
        let grew = builder.inst_results(grow_call)[0];
        if let Some(old) = saved_grow_fp {
            builder.ins().store(
                MemFlagsData::trusted(),
                old,
                ctx_ptr,
                offset_of!(JitContext, jit_fp) as i32,
            );
        }
        let grew_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, grew, 0);
        builder.ins().brif(
            grew_ok,
            ok_blk,
            &[BlockArg::Value(fc_depth_32)],
            fallback_blk,
            &[],
        );
        builder.switch_to_block(fallback_blk);
        if !lazy_jit_fp {
            let fp = builder.ins().get_frame_pointer(ptr_ty);
            let caller_fp = builder.ins().load(ptr_ty, MemFlagsData::trusted(), fp, 0);
            builder.ins().store(
                MemFlagsData::trusted(),
                caller_fp,
                ctx_ptr,
                offset_of!(JitContext, jit_fp) as i32,
            );
        }
        let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
        builder.ins().return_(&[empty_v]);

        builder.switch_to_block(ok_blk);
        if fast_call_non_leaf {
            let next_fc_depth = builder.ins().iadd_imm_s(ok_fc_depth_32, 1);
            builder.ins().store(
                MemFlagsData::trusted(),
                next_fc_depth,
                ctx_ptr,
                offset_of!(JitContext, fast_call_depth) as i32,
            );
        }
        if let (Some(valid_var), Some(epoch_var)) = (self_global_valid_var, self_global_epoch_var) {
            let one = builder.ins().iconst(types::I8, 1);
            builder.def_var(valid_var, one);
            let ep_ptr = builder.ins().load(
                ptr_ty,
                MemFlagsData::trusted(),
                ctx_ptr,
                offset_of!(JitContext, global_epoch_ptr) as i32,
            );
            let ep = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), ep_ptr, 0);
            builder.def_var(epoch_var, ep);
        }
        let null_regs = builder.ins().iconst(ptr_ty, 0);
        let fc_params = [
            Some(entry_params[2]),
            Some(entry_params[3]),
            Some(entry_params[4]),
            Some(entry_params[5]),
        ];
        // Never leak the internal `TAG_EMPTY` sentinel as `self.this_bits`.
        let sanitized_this = if self_global_spec.is_some() {
            builder.ins().iconst(types::I64, TAG_UNDEFINED)
        } else {
            entry_params[1]
        };
        let saved_d = if fast_call_non_leaf {
            Some(ok_fc_depth_32)
        } else {
            None
        };
        (null_regs, sanitized_this, fc_params, saved_d)
    } else {
        // Direct-call callers rely on the callee prologue to populate `ctx.proto_id` and
        // `ctx.reg_count` (used by `jit_resume_child_in_place` and any helper calls).
        // Skip `u32::MAX` sentinel used by standalone unit-test compilations.
        if graph.proto_id != u32::MAX {
            let pid_c = builder.ins().iconst(types::I32, i64::from(graph.proto_id));
            builder.ins().store(
                MemFlagsData::trusted(),
                pid_c,
                ctx_ptr,
                offset_of!(JitContext, proto_id) as i32,
            );
        }
        let rc_c = builder.ins().iconst(ptr_ty, i64::from(graph.reg_count));
        builder.ins().store(
            MemFlagsData::trusted(),
            rc_c,
            ctx_ptr,
            offset_of!(JitContext, reg_count) as i32,
        );
        let rp = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let tb = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, this_bits) as i32,
        );
        (rp, tb, [None; 4], None)
    };
    let helpers_ptr = if needs_helpers_ptr {
        builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            ctx_ptr,
            offset_of!(JitContext, helpers) as i32,
        )
    } else {
        builder.ins().iconst(ptr_ty, 0)
    };
    let stop_word_ptr = if needs_stop_word {
        builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            ctx_ptr,
            offset_of!(JitContext, stop_word_ptr) as i32,
        )
    } else {
        builder.ins().iconst(ptr_ty, 0)
    };
    let (arena_base, arena_mask) = if needs_arena {
        let ab = builder.ins().load(
            ptr_ty,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, arena_base) as i32,
        );
        let am_i32 = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, arena_mask) as i32,
        );
        let am = if ptr_ty == types::I32 {
            am_i32
        } else {
            builder.ins().uextend(ptr_ty, am_i32)
        };
        (ab, am)
    } else {
        let zero = builder.ins().iconst(ptr_ty, 0);
        (zero, zero)
    };
    let fuel_var = builder.declare_var(types::I64);
    if has_fuel_limit {
        let fuel_init = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
        builder.def_var(fuel_var, fuel_init);
    }

    let mut state = LowerState {
        graph,
        ptr_ty,
        ctx_ptr,
        regs_ptr,
        this_bits,
        helpers_ptr,
        stop_word_ptr,
        arena_base,
        arena_mask,
        fuel_var,
        has_fuel_limit,
        omit_try_ops,
        fast_call_abi,
        fast_call_non_leaf,
        lazy_jit_fp,
        fast_call_params,
        saved_fc_depth_32,
        live_global_ics_base,
        live_global_ics_len,
        self_func_ref,
        self_global_spec,
        self_global_valid_var,
        self_global_epoch_var,
        self_global_vals: HashSet::new(),
        bb_dt_entry_cache: None,
        opt_fail_seed,
        opt_fail_site_idx: 0,
        opt_fail_sig,
        float_mod_sig,
        barrier_cell_sig,
        get_global_sig,
        get_global_3_sig,
        str_eq_sig,
        bigint_binop_sig,
        array_species_ok_sig,
        array_push_one_sig,
        ctx_val_3_sig,
        array_slice_sig,
        array_index_of_sig,
        get_prop_sig,
        concat_n_sig,
        set_prop_sig,
        set_prop_transition_sig,
        exec_single_op_sig,
        runtime_op_sig,
        call_sig,
        is_truthy_sig,
        direct_fn_sig,
        resume_child_in_place_sig,
        release_frame_extras_sig,
        grow_call_buffers_sig,
        new_object_sig,
        new_array_sig,
        push_try_sig,
        pop_try_sig,
        typeof_val_sig,
        i32_to_str_sig,
        string_char_at_sig,
        string_slice_sig,
        fast_call_sig,
        fast_call_exit_sig,
        values: HashMap::with_capacity(graph.next_val as usize),
        known_obj_hdr: HashMap::new(),
        verified_cells: crate::fxhash::FxHashSet::default(),
        pure_for_in_by_bb: HashMap::new(),
        pure_for_in_dead_keys: crate::fxhash::FxHashSet::default(),
        active_promoted_globals: Vec::new(),
        active_promoted_global_this_gets: Vec::new(),
        already_lowered_bbs: HashSet::new(),
        extra_exit_params: HashMap::new(),
        cur_bb: graph.entry,
        cl_blocks: Vec::with_capacity(graph.blocks.len()),
        deopt_sites: Vec::new(),
        srclocs: OptSrcLocs::default(),
        srcloc_cache: HashMap::new(),
        inline_chain_cache: HashMap::new(),
        backedges,
        current_check_pc: 0,
    };

    // Allocate one Cranelift block per graph block and attach phi block parameters upfront.
    for bb in &graph.blocks {
        let cl_blk = builder.create_block();
        for phi in &bb.phis {
            let ty = repr_to_cl_type(phi.repr);
            let param = builder.append_block_param(cl_blk, ty);
            state.values.insert(phi.id, (param, phi.repr));
        }
        state.cl_blocks.push(cl_blk);
    }

    // Entry cooperative stop check (matches `cranelift.rs`).
    {
        let entry_pc = graph.block(graph.entry).start_pc;
        let word =
            builder
                .ins()
                .atomic_load(types::I64, MemFlagsData::trusted(), state.stop_word_ptr);
        let stop_bit = builder.ins().band_imm_u(word, 1);
        let stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
        let stop_blk = builder.create_block();
        builder.set_cold_block(stop_blk);
        let entry_target = state.cl_blocks[graph.entry.idx()];
        builder
            .ins()
            .brif(stopped, stop_blk, &[], entry_target, &[]);
        builder.switch_to_block(stop_blk);
        state.emit_fuel_exhausted_return(builder, entry_pc, &[]);
    }

    // Precompute ValIds that have uses outside their own block's `Terminator::Branch`.
    let mut has_non_branch_use = vec![false; graph.next_val as usize];
    for bb in &graph.blocks {
        for phi in &bb.phis {
            for &(_, v) in &phi.args {
                if let Some(slot) = has_non_branch_use.get_mut(v.0 as usize) {
                    *slot = true;
                }
            }
        }
        for inst in &bb.insts {
            super::visit_op_operands(&inst.op, |v| {
                if let Some(slot) = has_non_branch_use.get_mut(v.0 as usize) {
                    *slot = true;
                }
            });
        }
        if let Terminator::Return(v) = bb.term
            && let Some(slot) = has_non_branch_use.get_mut(v.0 as usize)
        {
            *slot = true;
        }
    }
    for fs in &graph.frames {
        let mut cur = Some(fs);
        while let Some(frame) = cur {
            for &(_, v) in &frame.live_regs {
                if let Some(slot) = has_non_branch_use.get_mut(v.0 as usize) {
                    *slot = true;
                }
            }
            cur = frame.caller.as_deref();
        }
    }

    // Lower every block in RPO so all dominating definitions precede uses.
    for &bb_id in &dom.rpo {
        if state.already_lowered_bbs.contains(&bb_id) {
            continue;
        }
        state.known_obj_hdr.clear();
        state.verified_cells.clear();
        state.bb_dt_entry_cache = None;
        state.cur_bb = bb_id;
        let bi = bb_id.idx();
        let cl_blk = state.cl_blocks[bi];
        builder.switch_to_block(cl_blk);

        let insts = &graph.blocks[bi].insts;
        let term = graph.blocks[bi].term;
        let fused_cmp = match (term, insts.last()) {
            (Terminator::Branch { cond, .. }, Some(last))
                if last.id == cond
                    && matches!(last.op, Op::CmpI32 { .. })
                    && !has_non_branch_use
                        .get(cond.0 as usize)
                        .copied()
                        .unwrap_or(true) =>
            {
                Some(last.op.clone())
            }
            _ => None,
        };
        let end = if fused_cmp.is_some() {
            insts.len() - 1
        } else {
            insts.len()
        };
        for inst in &insts[..end] {
            if !state.lower_inst(builder, inst.id, &inst.op, inst.repr, inst.pc) {
                return None;
            }
            if super::op_effects(&inst.op)
                .intersects(super::Effects::SHAPES.union(super::Effects::CALLS_JS))
            {
                state.verified_cells.clear();
            }
        }

        // Emit preheader guards for any promoted-global loops entering from `bb_id`.
        if let Terminator::Jump(target) = term {
            for pg_lp in &graph.promoted_global_loops {
                if pg_lp.preheader == bb_id && target == pg_lp.header {
                    state.emit_promoted_global_preheader_guard(builder, pg_lp);
                }
            }
        }

        // Emit preheader guards for any pure `for..in` loops entering from `bb_id`.
        let mut specialized_jump = false;
        if let Terminator::Jump(target) = term {
            for lp in &graph.pure_for_in_loops {
                if lp.preheader == bb_id {
                    if target == lp.header
                        && !specialized_jump
                        && let Some(exit_plan) = state.plan_pure_for_in_specialization(lp, &dom)
                        && let Some((pass_blk, fail_blk, hdr)) =
                            state.emit_pure_for_in_guard_check(builder, lp)
                    {
                        state.emit_specialized_pure_for_in_loop(
                            builder,
                            lp,
                            bb_id,
                            pass_blk,
                            fail_blk,
                            hdr,
                            exit_plan,
                            &dom.rpo,
                            &has_non_branch_use,
                        )?;
                        specialized_jump = true;
                    } else {
                        state.emit_pure_for_in_preheader_guard(builder, lp);
                    }
                }
            }
        }

        if !specialized_jump {
            state.lower_terminator(builder, bb_id, term, fused_cmp.as_ref())?;
        }
    }

    // Ensure any unreachable blocks in the graph still have a valid terminator.
    let rpo_set: HashSet<BlockId> = dom.rpo.iter().copied().collect();
    for bb in &graph.blocks {
        if !rpo_set.contains(&bb.id) {
            builder.switch_to_block(state.cl_blocks[bb.id.idx()]);
            builder
                .ins()
                .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
        }
    }

    Some((state.deopt_sites, state.srclocs))
}

struct ActivePromotedGlobal {
    name_idx: u16,
    slot_ptr_var: Variable,
    val_var: Variable,
    body_set: HashSet<BlockId>,
    is_global_this_write: bool,
}

struct LowerState<'a> {
    graph: &'a OptGraph,
    ptr_ty: types::Type,
    ctx_ptr: Value,
    regs_ptr: Value,
    this_bits: Value,
    helpers_ptr: Value,
    stop_word_ptr: Value,
    arena_base: Value,
    arena_mask: Value,
    fuel_var: Variable,
    has_fuel_limit: bool,
    omit_try_ops: bool,
    fast_call_abi: bool,
    fast_call_non_leaf: bool,
    lazy_jit_fp: bool,
    fast_call_params: [Option<Value>; 4],
    saved_fc_depth_32: Option<Value>,
    live_global_ics_base: usize,
    live_global_ics_len: usize,
    self_func_ref: Option<cranelift_codegen::ir::FuncRef>,
    self_global_spec: Option<SelfGlobalSpec>,
    self_global_valid_var: Option<Variable>,
    self_global_epoch_var: Option<Variable>,
    self_global_vals: HashSet<ValId>,
    bb_dt_entry_cache: Option<(u32, Value)>,
    opt_fail_seed: Option<u64>,
    opt_fail_site_idx: u32,
    opt_fail_sig: Option<SigRef>,
    float_mod_sig: SigRef,
    barrier_cell_sig: SigRef,
    get_global_sig: SigRef,
    get_global_3_sig: SigRef,
    str_eq_sig: SigRef,
    bigint_binop_sig: SigRef,
    array_species_ok_sig: SigRef,
    array_push_one_sig: SigRef,
    ctx_val_3_sig: SigRef,
    array_slice_sig: SigRef,
    array_index_of_sig: SigRef,
    get_prop_sig: SigRef,
    concat_n_sig: SigRef,
    set_prop_sig: SigRef,
    set_prop_transition_sig: SigRef,
    exec_single_op_sig: SigRef,
    runtime_op_sig: SigRef,
    call_sig: SigRef,
    is_truthy_sig: SigRef,
    direct_fn_sig: SigRef,
    resume_child_in_place_sig: SigRef,
    release_frame_extras_sig: SigRef,
    grow_call_buffers_sig: SigRef,
    new_object_sig: SigRef,
    new_array_sig: SigRef,
    push_try_sig: SigRef,
    pop_try_sig: SigRef,
    typeof_val_sig: SigRef,
    i32_to_str_sig: SigRef,
    string_char_at_sig: SigRef,
    string_slice_sig: SigRef,
    fast_call_sig: SigRef,
    fast_call_exit_sig: SigRef,
    values: HashMap<ValId, (Value, Repr)>,
    known_obj_hdr: HashMap<ValId, (Value, Value)>,
    verified_cells: crate::fxhash::FxHashSet<(usize, u32)>,
    pure_for_in_by_bb: HashMap<BlockId, (ValId, ValId, ValId, Option<Variable>, Value)>,
    pure_for_in_dead_keys: crate::fxhash::FxHashSet<ValId>,
    active_promoted_globals: Vec<ActivePromotedGlobal>,
    active_promoted_global_this_gets: Vec<(u16, HashSet<BlockId>)>,
    already_lowered_bbs: HashSet<BlockId>,
    extra_exit_params: HashMap<BlockId, Vec<(ValId, Repr)>>,
    cur_bb: BlockId,
    cl_blocks: Vec<Block>,
    deopt_sites: Vec<DeoptSite>,
    srclocs: OptSrcLocs,
    srcloc_cache: HashMap<(u32, u32), u32>,
    inline_chain_cache: HashMap<Box<[(u32, u32)]>, u32>,
    backedges: HashSet<(BlockId, BlockId)>,
    current_check_pc: u32,
}

impl<'a> LowerState<'a> {
    /// Emits a direct branch to `miss_blk` when `cond` is false, switching to a
    /// fresh continuation block on the taken (true) path.
    #[inline]
    fn branch_if_false(&self, builder: &mut FunctionBuilder<'_>, cond: Value, miss_blk: Block) {
        let next_blk = builder.create_block();
        builder.ins().brif(cond, next_blk, &[], miss_blk, &[]);
        builder.switch_to_block(next_blk);
    }

    /// Fast path for reading `.call` on `Object.prototype.hasOwnProperty`.
    /// Guards `ob == ctx.obj_has_own_prop_bits && expected_ho != 0 && expected_call != 0`
    /// and jumps to `done_blk` with `expected_call` on hit; falls through on miss.
    fn emit_has_own_prop_call_prop_fast(
        &self,
        builder: &mut FunctionBuilder<'_>,
        ob: Value,
        done_blk: Block,
    ) {
        let expected_ho = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, obj_has_own_prop_bits) as i32,
        );
        let expected_call = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, fn_call_bits) as i32,
        );
        let ho_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_ho, 0);
        let call_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_call, 0);
        let obj_eq_ho = builder.ins().icmp(IntCC::Equal, ob, expected_ho);
        let ok = builder.ins().band(ho_nz, call_nz);
        let ok = builder.ins().band(ok, obj_eq_ho);
        let hit_blk = builder.create_block();
        let miss_blk = builder.create_block();
        builder.ins().brif(ok, hit_blk, &[], miss_blk, &[]);
        builder.switch_to_block(hit_blk);
        builder
            .ins()
            .jump(done_blk, &[BlockArg::Value(expected_call)]);
        builder.switch_to_block(miss_blk);
    }

    /// Probes `mega_prop_cache` for `hasOwnProperty(target_v, key_v)`.
    /// Jumps to `hit_blk` with `TAG_TRUE`/`TAG_FALSE` on hit, or `miss_blk` on miss.
    fn emit_mega_has_own_prop(
        &self,
        builder: &mut FunctionBuilder<'_>,
        target_v: Value,
        key_v: Value,
        miss_blk: Block,
        hit_blk: Block,
    ) {
        let global_this = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_this_bits) as i32,
        );
        let not_global = builder.ins().icmp(IntCC::NotEqual, target_v, global_this);
        let base_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, mega_prop_cache_ptr) as i32,
        );
        let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
        let arena_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let pre_ok = builder.ins().band(not_global, base_ok);
        let pre_ok = builder.ins().band(pre_ok, arena_ok);
        let check_obj_blk = builder.create_block();
        builder
            .ins()
            .brif(pre_ok, check_obj_blk, &[], miss_blk, &[]);

        builder.switch_to_block(check_obj_blk);
        let obj_prefix = builder.ins().ushr_imm_u(target_v, 32);
        let want_obj_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
        let obj_prefix_ok = builder
            .ins()
            .icmp(IntCC::Equal, obj_prefix, want_obj_prefix);
        let obj_cell = builder.ins().ireduce(types::I32, target_v);
        let obj_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, obj_cell, 0);
        let key_prefix = builder.ins().ushr_imm_u(key_v, 32);
        let want_key_prefix = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
        let key_prefix_ok = builder
            .ins()
            .icmp(IntCC::Equal, key_prefix, want_key_prefix);
        let key_cell = builder.ins().ireduce(types::I32, key_v);
        let key_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, key_cell, 0);
        let handle_ok = builder.ins().band(obj_prefix_ok, obj_cell_ok);
        let handle_ok = builder.ins().band(handle_ok, key_prefix_ok);
        let handle_ok = builder.ins().band(handle_ok, key_cell_ok);
        let hdr_blk = builder.create_block();
        builder.ins().brif(handle_ok, hdr_blk, &[], miss_blk, &[]);

        builder.switch_to_block(hdr_blk);
        let obj_hdr = self.emit_arena_hdr(builder, obj_cell);
        let forbidden = CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
        let obj_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), obj_hdr, 7);
        let bad_flags = builder.ins().band_imm_s(obj_flags, i64::from(forbidden));
        let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
        let key_hdr = self.emit_arena_hdr(builder, key_cell);
        let atom_plus_one = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), key_hdr, 8);
        let atom_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, atom_plus_one, 0);
        let probe_ok = builder.ins().band(flags_ok, atom_nz);
        let probe_blk = builder.create_block();
        builder.ins().brif(probe_ok, probe_blk, &[], miss_blk, &[]);

        builder.switch_to_block(probe_blk);
        let obj_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), obj_hdr, 0);
        let hash_mul = builder
            .ins()
            .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
        let h1 = builder.ins().imul(obj_shape, hash_mul);
        let h2 = builder.ins().bxor(h1, atom_plus_one);
        let idx_i32 = builder
            .ins()
            .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK >> 1));
        let idx_ptr = if self.ptr_ty == types::I32 {
            idx_i32
        } else {
            builder.ins().uextend(self.ptr_ty, idx_i32)
        };
        let byte_off = builder.ins().ishl_imm_s(idx_ptr, 6);
        let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

        let cached_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
        let cached_atom = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
        let slot_and_flags = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);

        let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, obj_shape);
        let at_ok = builder.ins().icmp(IntCC::Equal, cached_atom, atom_plus_one);
        let key_ok = builder.ins().band(sh_ok, at_ok);
        let way1_blk = builder.create_block();
        let classify_blk = builder.create_block();
        let hit_slot_and_flags = builder.append_block_param(classify_blk, types::I32);
        builder.ins().brif(
            key_ok,
            classify_blk,
            &[BlockArg::Value(slot_and_flags)],
            way1_blk,
            &[],
        );

        builder.switch_to_block(way1_blk);
        let cached_shape1 = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 32);
        let cached_atom1 = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 36);
        let slot_and_flags1 =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), entry_ptr, 40);
        let sh_ok1 = builder.ins().icmp(IntCC::Equal, cached_shape1, obj_shape);
        let at_ok1 = builder
            .ins()
            .icmp(IntCC::Equal, cached_atom1, atom_plus_one);
        let key_ok1 = builder.ins().band(sh_ok1, at_ok1);
        builder.ins().brif(
            key_ok1,
            classify_blk,
            &[BlockArg::Value(slot_and_flags1)],
            miss_blk,
            &[],
        );

        builder.switch_to_block(classify_blk);
        let flags = builder.ins().ushr_imm_u(
            hit_slot_and_flags,
            i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
        );
        let own_bit = builder
            .ins()
            .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_OWN_DATA));
        let is_own = builder.ins().icmp_imm_s(IntCC::NotEqual, own_bit, 0);
        let absent_mask =
            crate::vm::MegaPropEntry::FLAG_OWN_ABSENT | crate::vm::MegaPropEntry::FLAG_TRANSITION;
        let abs_bit = builder.ins().band_imm_s(flags, i64::from(absent_mask));
        let is_abs = builder.ins().icmp_imm_s(IntCC::NotEqual, abs_bit, 0);

        let true_blk = builder.create_block();
        let false_chk_blk = builder.create_block();
        let false_blk = builder.create_block();
        builder
            .ins()
            .brif(is_own, true_blk, &[], false_chk_blk, &[]);

        builder.switch_to_block(true_blk);
        let true_v = builder.ins().iconst(types::I64, TAG_TRUE);
        builder.ins().jump(hit_blk, &[BlockArg::Value(true_v)]);

        builder.switch_to_block(false_chk_blk);
        builder.ins().brif(is_abs, false_blk, &[], miss_blk, &[]);

        builder.switch_to_block(false_blk);
        let false_v = builder.ins().iconst(types::I64, TAG_FALSE);
        builder.ins().jump(hit_blk, &[BlockArg::Value(false_v)]);
    }

    /// Emits guarded inline fast path for `obj.hasOwnProperty(key)` (`kind == 1`)
    /// or `hasOwnProperty.call(obj, key)` (`kind == 2`).
    #[allow(clippy::too_many_arguments)]
    fn emit_has_own_prop_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        callee: ValId,
        this_val: ValId,
        args: &[ValId],
        call_ic_idx: Option<u32>,
        kind: u8,
        frame: u32,
    ) -> bool {
        let Some((callee_raw, callee_repr)) = self.get_val(callee) else {
            return false;
        };
        let Some((this_raw, this_repr)) = self.get_val(this_val) else {
            return false;
        };
        let mut arg_vals = Vec::with_capacity(args.len());
        for &a in args {
            let Some((av, ar)) = self.get_val(a) else {
                return false;
            };
            arg_vals.push(self.box_to_i64(builder, av, ar));
        }
        let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
        let this_v = self.box_to_i64(builder, this_raw, this_repr);

        let probe_blk = builder.create_block();
        let miss_blk = builder.create_block();
        builder.set_cold_block(miss_blk);
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let hit_blk = builder.create_block();
        let hit_val = builder.append_block_param(hit_blk, types::I64);
        let done_blk = builder.create_block();
        let result_param = builder.append_block_param(done_blk, types::I64);

        let expected_ho = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, obj_has_own_prop_bits) as i32,
        );
        let ho_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_ho, 0);
        let is_direct = kind == 1;
        let guard_ok = if is_direct {
            let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_ho);
            builder.ins().band(ho_nz, eq)
        } else {
            let expected_call = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, fn_call_bits) as i32,
            );
            let call_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_call, 0);
            let eq_call = builder.ins().icmp(IntCC::Equal, callee_v, expected_call);
            let eq_ho = builder.ins().icmp(IntCC::Equal, this_v, expected_ho);
            let ok = builder.ins().band(ho_nz, eq_ho);
            let ok = builder.ins().band(ok, call_nz);
            builder.ins().band(ok, eq_call)
        };
        builder.ins().brif(guard_ok, probe_blk, &[], slow_blk, &[]);

        builder.switch_to_block(probe_blk);
        let (target_v, key_v) = if is_direct {
            (this_v, arg_vals[0])
        } else {
            (arg_vals[0], arg_vals[1])
        };
        self.emit_mega_has_own_prop(builder, target_v, key_v, miss_blk, hit_blk);

        builder.switch_to_block(miss_blk);
        let leaf_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, has_own_prop_call) as i32,
        );
        let leaf_call = builder.ins().call_indirect(
            self.array_push_one_sig,
            leaf_fn,
            &[self.ctx_ptr, target_v, key_v],
        );
        let leaf_ret = builder.inst_results(leaf_call)[0];
        let leaf_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, leaf_ret, TAG_EMPTY);
        builder.ins().brif(
            leaf_ok,
            hit_blk,
            &[BlockArg::Value(leaf_ret)],
            slow_blk,
            &[],
        );

        builder.switch_to_block(hit_blk);
        builder.ins().jump(done_blk, &[BlockArg::Value(hit_val)]);

        builder.switch_to_block(slow_blk);
        self.emit_helper_call(
            builder,
            callee_v,
            this_v,
            &arg_vals,
            call_ic_idx,
            frame,
            done_blk,
        );

        builder.switch_to_block(done_blk);
        self.set_val(id, result_param, Repr::Boxed);
        true
    }

    /// Probes `mega_prop_cache` for `(hdr, obj_shape, atom_plus_one)` and jumps to
    /// `done_blk` with the loaded/absent value on hit, or `miss_blk` on miss.
    fn emit_mega_prop_probe(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        hdr: Value,
        obj_shape: Value,
        atom_plus_one: Value,
        done_blk: Block,
        miss_blk: Block,
    ) {
        let forbidden = CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
        let base_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, mega_prop_cache_ptr) as i32,
        );
        let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
        self.branch_if_false(builder, base_ok, miss_blk);
        let shape_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, obj_shape, 0);
        self.branch_if_false(builder, shape_nz, miss_blk);
        let atom_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, atom_plus_one, 0);
        self.branch_if_false(builder, atom_nz, miss_blk);
        let hash_mul = builder
            .ins()
            .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
        let h1 = builder.ins().imul(obj_shape, hash_mul);
        let h2 = builder.ins().bxor(h1, atom_plus_one);
        let idx_i32 = builder
            .ins()
            .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK >> 1));
        let idx_ptr = if self.ptr_ty == types::I32 {
            idx_i32
        } else {
            builder.ins().uextend(self.ptr_ty, idx_i32)
        };
        let byte_off = builder.ins().ishl_imm_s(idx_ptr, 6);
        let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

        let cached_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
        let cached_atom = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
        let slot_and_flags = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);

        let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, obj_shape);
        let at_ok = builder.ins().icmp(IntCC::Equal, cached_atom, atom_plus_one);
        let way0_ok = builder.ins().band(sh_ok, at_ok);
        let way1_blk = builder.create_block();
        let flag_chk_blk = builder.create_block();
        let hit_entry_ptr = builder.append_block_param(flag_chk_blk, self.ptr_ty);
        let hit_slot_and_flags = builder.append_block_param(flag_chk_blk, types::I32);
        let proto_chk_blk = builder.create_block();
        let absent_chk_blk = builder.create_block();
        let absent_ver_blk = builder.create_block();
        let proto_ver_blk = builder.create_block();
        let proto_hdr_blk = builder.create_block();
        let load_blk = builder.create_block();
        let target_hdr = builder.append_block_param(load_blk, self.ptr_ty);
        builder.ins().brif(
            way0_ok,
            flag_chk_blk,
            &[BlockArg::Value(entry_ptr), BlockArg::Value(slot_and_flags)],
            way1_blk,
            &[],
        );

        builder.switch_to_block(way1_blk);
        let entry1_ptr = builder.ins().iadd_imm_s(entry_ptr, 32);
        let cached_shape1 = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry1_ptr, 0);
        let cached_atom1 = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), entry1_ptr, 4);
        let slot_and_flags1 =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), entry1_ptr, 8);
        let sh_ok1 = builder.ins().icmp(IntCC::Equal, cached_shape1, obj_shape);
        let at_ok1 = builder
            .ins()
            .icmp(IntCC::Equal, cached_atom1, atom_plus_one);
        let way1_ok = builder.ins().band(sh_ok1, at_ok1);
        builder.ins().brif(
            way1_ok,
            flag_chk_blk,
            &[
                BlockArg::Value(entry1_ptr),
                BlockArg::Value(slot_and_flags1),
            ],
            miss_blk,
            &[],
        );

        builder.switch_to_block(flag_chk_blk);
        let slot_idx = builder.ins().band_imm_s(
            hit_slot_and_flags,
            i64::from(crate::vm::MegaPropEntry::SLOT_MASK),
        );
        let entry_flags = builder.ins().ushr_imm_u(
            hit_slot_and_flags,
            i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
        );
        let own_bit = builder.ins().band_imm_s(
            entry_flags,
            i64::from(crate::vm::MegaPropEntry::FLAG_OWN_DATA),
        );
        let is_own = builder.ins().icmp_imm_s(IntCC::NotEqual, own_bit, 0);
        builder.ins().brif(
            is_own,
            load_blk,
            &[BlockArg::Value(hdr)],
            proto_chk_blk,
            &[],
        );

        builder.switch_to_block(proto_chk_blk);
        let proto_bit = builder.ins().band_imm_s(
            entry_flags,
            i64::from(crate::vm::MegaPropEntry::FLAG_PROTO_DATA),
        );
        let is_proto = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_bit, 0);
        let holder_cell = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hit_entry_ptr,
            offset_of!(crate::vm::MegaPropEntry, holder_cell) as i32,
        );
        let entry_epoch = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hit_entry_ptr,
            offset_of!(crate::vm::MegaPropEntry, proto_epoch) as i32,
        );
        let ver_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, for_in_ver_ptr) as i32,
        );
        let holder_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, holder_cell, 0);
        let ver_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ver_ptr, 0);
        self.branch_if_false(builder, is_proto, absent_chk_blk);
        self.branch_if_false(builder, holder_nz, absent_chk_blk);
        builder
            .ins()
            .brif(ver_ptr_nz, proto_ver_blk, &[], absent_chk_blk, &[]);

        builder.switch_to_block(absent_chk_blk);
        let abs_bit = builder.ins().band_imm_s(
            entry_flags,
            i64::from(crate::vm::MegaPropEntry::FLAG_CHAIN_ABSENT),
        );
        let is_abs = builder.ins().icmp_imm_s(IntCC::NotEqual, abs_bit, 0);
        self.branch_if_false(builder, is_abs, miss_blk);
        let recv_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
        let abs_proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, holder_cell);
        self.branch_if_false(builder, abs_proto_ok, miss_blk);
        builder
            .ins()
            .brif(ver_ptr_nz, absent_ver_blk, &[], miss_blk, &[]);

        builder.switch_to_block(absent_ver_blk);
        let cur_abs_ver = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
        let abs_ver_ok = builder.ins().icmp(IntCC::Equal, entry_epoch, cur_abs_ver);
        let abs_hit_blk = builder.create_block();
        builder
            .ins()
            .brif(abs_ver_ok, abs_hit_blk, &[], miss_blk, &[]);

        builder.switch_to_block(abs_hit_blk);
        let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
        builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);

        builder.switch_to_block(proto_ver_blk);
        let cur_ver = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
        let ver_ok = builder.ins().icmp(IntCC::Equal, entry_epoch, cur_ver);
        builder
            .ins()
            .brif(ver_ok, proto_hdr_blk, &[], miss_blk, &[]);

        builder.switch_to_block(proto_hdr_blk);
        let holder_hdr = self.emit_arena_hdr(builder, holder_cell);
        let holder_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), holder_hdr, 7);
        let bad_holder_flags = builder.ins().band_imm_s(holder_flags, i64::from(forbidden));
        let holder_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_holder_flags, 0);
        builder.ins().brif(
            holder_ok,
            load_blk,
            &[BlockArg::Value(holder_hdr)],
            miss_blk,
            &[],
        );

        builder.switch_to_block(load_blk);
        let is_inline =
            builder
                .ins()
                .icmp_imm_s(IntCC::UnsignedLessThan, slot_idx, INLINE_PROP_SLOTS as i64);
        let inline_blk = builder.create_block();
        let ov_check_blk = builder.create_block();
        let ov_hdr_blk = builder.create_block();
        let ov_load_blk = builder.create_block();
        builder
            .ins()
            .brif(is_inline, inline_blk, &[], ov_check_blk, &[]);

        builder.switch_to_block(inline_blk);
        let in_idx_ptr = if self.ptr_ty == types::I32 {
            slot_idx
        } else {
            builder.ins().uextend(self.ptr_ty, slot_idx)
        };
        let in_off = builder.ins().ishl_imm_s(in_idx_ptr, 3);
        let in_addr = builder.ins().iadd(target_hdr, in_off);
        let in_val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), in_addr, 16);
        builder.ins().jump(done_blk, &[BlockArg::Value(in_val)]);

        builder.switch_to_block(ov_check_blk);
        let ov = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), target_hdr, 12);
        let ov_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
        builder.ins().brif(ov_nz, ov_hdr_blk, &[], miss_blk, &[]);

        builder.switch_to_block(ov_hdr_blk);
        let ov_hdr = self.emit_arena_hdr(builder, ov);
        let ov_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
        let inline_cnt = builder.ins().iconst(types::I32, INLINE_PROP_SLOTS as i64);
        let ov_idx = builder.ins().isub(slot_idx, inline_cnt);
        let ov_in_bounds = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
        builder
            .ins()
            .brif(ov_in_bounds, ov_load_blk, &[], miss_blk, &[]);

        builder.switch_to_block(ov_load_blk);
        let ov_idx_ptr = if self.ptr_ty == types::I32 {
            ov_idx
        } else {
            builder.ins().uextend(self.ptr_ty, ov_idx)
        };
        let ov_off = builder.ins().ishl_imm_s(ov_idx_ptr, 3);
        let ov_addr = builder.ins().iadd(ov_hdr, ov_off);
        let ov_val = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), ov_addr, 24);
        builder.ins().jump(done_blk, &[BlockArg::Value(ov_val)]);
    }
    #[inline]
    fn get_val(&self, id: ValId) -> Option<(Value, Repr)> {
        self.values.get(&id).copied()
    }

    #[inline]
    fn set_val(&mut self, id: ValId, val: Value, repr: Repr) {
        self.values.insert(id, (val, repr));
    }

    #[inline]
    fn flush_fuel(&self, builder: &mut FunctionBuilder<'_>) {
        if !self.has_fuel_limit {
            return;
        }
        let fuel = builder.use_var(self.fuel_var);
        builder.ins().store(
            MemFlagsData::trusted(),
            fuel,
            self.ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
    }

    #[inline]
    fn reload_fuel(&self, builder: &mut FunctionBuilder<'_>) {
        if !self.has_fuel_limit {
            return;
        }
        let fuel = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, fuel) as i32,
        );
        builder.def_var(self.fuel_var, fuel);
    }

    /// Returns `ctx.helpers`, loading from `ctx` on demand in `fast_call_abi` cold blocks
    /// so `helpers_ptr` never occupies a callee-saved register across recursive calls.
    #[inline]
    fn helpers_ptr_cold(&self, builder: &mut FunctionBuilder<'_>) -> Value {
        if self.fast_call_abi {
            builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted().with_readonly(),
                self.ctx_ptr,
                offset_of!(JitContext, helpers) as i32,
            )
        } else {
            self.helpers_ptr
        }
    }

    fn emit_frame_flush(&self, builder: &mut FunctionBuilder<'_>, frame_idx: u32) {
        let regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let reg_count = usize::from(self.graph.reg_count);
        let mut written = vec![false; reg_count];
        if let Some(mut fs) = self.graph.frames.get(frame_idx as usize) {
            while let Some(parent) = fs.caller.as_deref() {
                fs = parent;
            }
            for &(reg, vid) in &fs.live_regs {
                if let Some((val, repr)) = self.get_val(vid) {
                    let boxed = self.box_to_i64(builder, val, repr);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), boxed, regs_ptr, (reg as i32) * 8);
                    if let Some(slot) = written.get_mut(reg as usize) {
                        *slot = true;
                    }
                } else {
                    debug_assert!(
                        false,
                        "emit_frame_flush: live reg r{reg} has no SSA value for {vid:?} (proto={}, pc={})",
                        fs.proto_id, fs.pc
                    );
                }
            }
        }
        if written.iter().any(|&w| !w) {
            let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            for (reg, &is_written) in written.iter().enumerate() {
                if !is_written {
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        undef_v,
                        regs_ptr,
                        (reg as i32) * 8,
                    );
                }
            }
        }
    }

    fn emit_is_truthy(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I8);
        let check_true_blk = builder.create_block();
        let check_int_blk = builder.create_block();
        let check_obj_blk = builder.create_block();
        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);

        // false / null / undefined -> 0
        let is_false = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_FALSE);
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_NULL);
        let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_UNDEFINED);
        let is_falsy_imm = builder.ins().bor(is_false, is_null);
        let is_falsy_imm = builder.ins().bor(is_falsy_imm, is_undef);
        let zero = builder.ins().iconst(types::I8, 0);
        builder.ins().brif(
            is_falsy_imm,
            done_blk,
            &[BlockArg::Value(zero)],
            check_true_blk,
            &[],
        );

        // true -> 1
        builder.switch_to_block(check_true_blk);
        let is_true = builder.ins().icmp_imm_s(IntCC::Equal, val, TAG_TRUE);
        let one = builder.ins().iconst(types::I8, 1);
        builder.ins().brif(
            is_true,
            done_blk,
            &[BlockArg::Value(one)],
            check_int_blk,
            &[],
        );

        // TAG_INT -> (val as i32) != 0
        builder.switch_to_block(check_int_blk);
        let is_i = self.is_int(builder, val);
        let int_hit_blk = builder.create_block();
        builder
            .ins()
            .brif(is_i, int_hit_blk, &[], check_obj_blk, &[]);
        builder.switch_to_block(int_hit_blk);
        let i32_v = builder.ins().ireduce(types::I32, val);
        let int_truthy = builder.ins().icmp_imm_s(IntCC::NotEqual, i32_v, 0);
        builder.ins().jump(done_blk, &[BlockArg::Value(int_truthy)]);

        // Object / Array / Function heap handles -> 1 (non-String, non-BigInt, non-Symbol, non-NativeFn)
        builder.switch_to_block(check_obj_blk);
        let prefix = builder.ins().ushr_imm_u(val, 32);
        let p_obj = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
        let p_arr = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
        let p_fn = builder.ins().iconst(types::I64, FUNCTION_HANDLE_PREFIX);
        let is_obj = builder.ins().icmp(IntCC::Equal, prefix, p_obj);
        let is_arr = builder.ins().icmp(IntCC::Equal, prefix, p_arr);
        let is_fn = builder.ins().icmp(IntCC::Equal, prefix, p_fn);
        let is_truthy_handle = builder.ins().bor(is_obj, is_arr);
        let is_truthy_handle = builder.ins().bor(is_truthy_handle, is_fn);
        let check_str_blk = builder.create_block();
        builder.ins().brif(
            is_truthy_handle,
            done_blk,
            &[BlockArg::Value(one)],
            check_str_blk,
            &[],
        );

        // String heap handle -> len != 0 (fast inline arena header load).
        builder.switch_to_block(check_str_blk);
        let p_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
        let is_str = builder.ins().icmp(IntCC::Equal, prefix, p_str);
        let cell_off = builder.ins().ireduce(types::I32, val);
        let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
        let arena_nz = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let can_fast_str = builder.ins().band(is_str, off_nz);
        let can_fast_str = builder.ins().band(can_fast_str, arena_nz);
        let str_hit_blk = builder.create_block();
        builder
            .ins()
            .brif(can_fast_str, str_hit_blk, &[], slow_blk, &[]);
        builder.switch_to_block(str_hit_blk);
        let str_hdr = self.emit_arena_hdr(builder, cell_off);
        let str_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), str_hdr, 12);
        let str_truthy = builder.ins().icmp_imm_s(IntCC::NotEqual, str_len, 0);
        builder.ins().jump(done_blk, &[BlockArg::Value(str_truthy)]);

        // Cold fallback for F64, BigInt, Symbol, NativeFn (`[[IsHTMLDDA]]`), etc.
        builder.switch_to_block(slow_blk);
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, is_truthy) as i32,
        );
        let saved_fp = self.push_lazy_jit_fp(builder);
        let call = builder
            .ins()
            .call_indirect(self.is_truthy_sig, fn_ptr, &[self.ctx_ptr, val]);
        let res = builder.inst_results(call)[0];
        self.pop_lazy_jit_fp(builder, saved_fp);
        let slow_truthy = builder.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
        builder
            .ins()
            .jump(done_blk, &[BlockArg::Value(slow_truthy)]);

        builder.switch_to_block(done_blk);
        out_param
    }

    /// Resolves `(cell_off, hdr_ptr, byte_off)` for an inline or overflow object property slot.
    ///
    /// Inline slots (`slot < INLINE_PROP_SLOTS`) emit zero branches.
    /// Overflow slots guard `ov != 0` and `slot - INLINE_PROP_SLOTS < *(u32*)(ov_hdr + 16)`,
    /// jumping to `miss_blk` if out of bounds.
    fn emit_arena_slot_addr_checked(
        &self,
        builder: &mut FunctionBuilder<'_>,
        owner_cell: Value,
        hdr_ptr: Value,
        slot: u32,
        miss_blk: Block,
    ) -> (Value, Value, i32) {
        if (slot as usize) < INLINE_PROP_SLOTS {
            (owner_cell, hdr_ptr, (16 + slot * 8) as i32)
        } else {
            let ov = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), hdr_ptr, 12);
            let ov_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
            let ov_blk = builder.create_block();
            builder.ins().brif(ov_ok, ov_blk, &[], miss_blk, &[]);

            builder.switch_to_block(ov_blk);
            let ov_hdr = self.emit_arena_hdr(builder, ov);
            let ov_len = builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
            let ov_idx = slot - INLINE_PROP_SLOTS as u32;
            let ov_idx_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedGreaterThan, ov_len, i64::from(ov_idx));
            let ov_hit_blk = builder.create_block();
            builder
                .ins()
                .brif(ov_idx_ok, ov_hit_blk, &[], miss_blk, &[]);

            builder.switch_to_block(ov_hit_blk);
            (ov, ov_hdr, (24 + ov_idx * 8) as i32)
        }
    }

    /// Reloads `fuel` and checks `ctx.has_error`, returning `JIT_STATUS_ERROR` in a cold block
    /// on exception; otherwise jumps to `done_blk` passing `ok_val`.
    fn emit_check_helper_error_to(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        frame: u32,
        done_blk: Block,
        ok_args: &[BlockArg],
    ) {
        self.reload_fuel(builder);
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        let err_blk = builder.create_block();
        builder.set_cold_block(err_blk);
        builder.ins().brif(is_err, err_blk, &[], done_blk, ok_args);

        builder.switch_to_block(err_blk);
        self.emit_error_exit(builder, frame);
    }

    fn emit_error_exit(&mut self, builder: &mut FunctionBuilder<'_>, frame: u32) {
        if self.fast_call_abi {
            self.emit_fast_call_cold_exit(builder, frame, DeoptKind::Other, JIT_STATUS_ERROR);
            return;
        }
        self.emit_frame_flush(builder, frame);
        self.emit_error_return(builder, frame);
    }

    /// Returns `JIT_STATUS_ERROR` after recording where the error happened. The VM looks up the
    /// active `try` handlers by that PC, so it must not keep the value of an earlier exit.
    fn emit_error_return(&mut self, builder: &mut FunctionBuilder<'_>, frame: u32) {
        let (site_idx, resume_pc) = self.record_deopt_site(frame, DeoptKind::Other);
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
        builder.ins().store(
            MemFlagsData::trusted(),
            site_v,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        let one_exact = builder.ins().iconst(types::I32, 1);
        builder.ins().store(
            MemFlagsData::trusted(),
            one_exact,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc_is_next) as i32,
        );
        self.restore_jit_fp(builder);
        let err_st = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_ERROR));
        builder.ins().return_(&[err_st]);
    }

    #[inline]
    fn emit_fast_call_depth_dec(&self, builder: &mut FunctionBuilder<'_>) {
        if self.fast_call_abi && self.fast_call_non_leaf {
            let next_d = if let Some(saved_d) = self.saved_fc_depth_32 {
                saved_d
            } else {
                let d = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, fast_call_depth) as i32,
                );
                builder.ins().iadd_imm_s(d, -1)
            };
            builder.ins().store(
                MemFlagsData::trusted(),
                next_d,
                self.ctx_ptr,
                offset_of!(JitContext, fast_call_depth) as i32,
            );
        }
    }

    #[inline]
    fn emit_fast_call_save_proto_id(
        &self,
        builder: &mut FunctionBuilder<'_>,
    ) -> Option<(Value, Value, Value)> {
        if !self.fast_call_abi {
            return None;
        }
        let old_pid = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
        let old_gic_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_ptr) as i32,
        );
        let old_gic_len = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_len) as i32,
        );
        let my_pid = builder
            .ins()
            .iconst(types::I32, i64::from(self.graph.proto_id));
        builder.ins().store(
            MemFlagsData::trusted(),
            my_pid,
            self.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
        Some((old_pid, old_gic_ptr, old_gic_len))
    }

    #[inline]
    fn emit_fast_call_restore_proto_id(
        &self,
        builder: &mut FunctionBuilder<'_>,
        saved: Option<(Value, Value, Value)>,
    ) {
        if let Some((pid, gic_ptr, gic_len)) = saved {
            builder.ins().store(
                MemFlagsData::trusted(),
                pid,
                self.ctx_ptr,
                offset_of!(JitContext, proto_id) as i32,
            );
            builder.ins().store(
                MemFlagsData::trusted(),
                gic_ptr,
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_ptr) as i32,
            );
            builder.ins().store(
                MemFlagsData::trusted(),
                gic_len,
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_len) as i32,
            );
        }
    }

    fn emit_fast_call_cold_exit(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        frame_idx: u32,
        kind: DeoptKind,
        status: i32,
    ) {
        let (site_idx, resume_pc) = self.record_deopt_site(frame_idx, kind);
        let rc = self.graph.reg_count;
        let live_regs: Vec<(u16, ValId)> =
            if let Some(mut fs) = self.graph.frames.get(frame_idx as usize) {
                while let Some(parent) = fs.caller.as_deref() {
                    fs = parent;
                }
                fs.live_regs.clone()
            } else {
                Vec::new()
            };
        let self_global_to_materialize = if status != JIT_STATUS_ERROR
            && let Some(spec) = self.self_global_spec
            && live_regs
                .iter()
                .any(|(reg, vid)| *reg < rc && self.self_global_vals.contains(vid))
        {
            Some(spec.name_idx)
        } else {
            None
        };
        self.flush_fuel(builder);
        let (materialized_self_val, status_v) = if let Some(name_idx) = self_global_to_materialize {
            self.store_resume_pc_for_frame(builder, frame_idx);
            let helpers_ptr = self.helpers_ptr_cold(builder);
            let gg_fn = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted().with_readonly(),
                helpers_ptr,
                offset_of!(JitHelpers, get_global) as i32,
            );
            let ni_v = builder.ins().iconst(types::I32, i64::from(name_idx));
            let allow_v = builder.ins().iconst(types::I32, 0);
            let old_pid = self.emit_fast_call_save_proto_id(builder);
            let saved_fp = self.push_lazy_jit_fp(builder);
            let gg_call = builder.ins().call_indirect(
                self.get_global_3_sig,
                gg_fn,
                &[self.ctx_ptr, ni_v, allow_v],
            );
            let gg_val = builder.inst_results(gg_call)[0];
            self.pop_lazy_jit_fp(builder, saved_fp);
            self.emit_fast_call_restore_proto_id(builder, old_pid);
            let gg_has_err = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, has_error) as i32,
            );
            let gg_is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, gg_has_err, 0);
            let err_status = builder
                .ins()
                .iconst(types::I32, i64::from(JIT_STATUS_ERROR));
            let ok_status = builder.ins().iconst(types::I32, i64::from(status));
            let st_v = builder.ins().select(gg_is_err, err_status, ok_status);
            (Some(gg_val), st_v)
        } else {
            let st_v = builder.ins().iconst(types::I32, i64::from(status));
            (None, st_v)
        };
        let regs_buf_ptr = if rc == 0 {
            builder.ins().iconst(self.ptr_ty, 0)
        } else {
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                u32::from(rc) * 8,
                3,
            ));
            let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            for r in 0..rc {
                builder
                    .ins()
                    .stack_store(types::I64, undef, slot, (r as i32) * 8);
            }
            for &(reg, vid) in &live_regs {
                if reg < rc {
                    if self.self_global_vals.contains(&vid) {
                        if let Some(sv) = materialized_self_val {
                            builder
                                .ins()
                                .stack_store(types::I64, sv, slot, (reg as i32) * 8);
                        }
                    } else if let Some((val, repr)) = self.get_val(vid) {
                        let boxed = self.box_to_i64(builder, val, repr);
                        builder
                            .ins()
                            .stack_store(types::I64, boxed, slot, (reg as i32) * 8);
                    } else {
                        debug_assert!(
                            false,
                            "emit_fast_call_cold_exit: live reg r{reg} has no SSA value for {vid:?} (proto={}, resume_pc={resume_pc})",
                            self.graph.proto_id
                        );
                    }
                }
            }
            builder.ins().stack_addr(self.ptr_ty, slot, 0)
        };
        self.emit_fast_call_depth_dec(builder);
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let exit_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, fast_call_exit) as i32,
        );
        let pid_v = builder
            .ins()
            .iconst(types::I32, i64::from(self.graph.proto_id));
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
        let rc_v = builder.ins().iconst(types::I32, i64::from(rc));
        let saved_fp = self.push_lazy_jit_fp(builder);
        let call = builder.ins().call_indirect(
            self.fast_call_exit_sig,
            exit_fn,
            &[
                self.ctx_ptr,
                pid_v,
                pc_v,
                site_v,
                status_v,
                self.this_bits,
                regs_buf_ptr,
                rc_v,
            ],
        );
        let res = builder.inst_results(call)[0];
        if let Some(old) = saved_fp {
            self.pop_lazy_jit_fp(builder, Some(old));
        } else {
            self.restore_jit_fp(builder);
        }
        builder.ins().return_(&[res]);
    }

    #[inline]
    fn is_int(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_INT)
    }

    #[inline]
    fn is_bool(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let prefix = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::Equal, prefix, TAG_BOOL)
    }

    #[inline]
    fn is_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let mask = builder.ins().iconst(types::I64, TAG_MASK);
        let masked = builder.ins().band(val, mask);
        builder.ins().icmp_imm_s(IntCC::NotEqual, masked, TAG_MASK)
    }

    #[inline]
    fn is_number(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let int_flag = self.is_int(builder, val);
        let f64_flag = self.is_f64(builder, val);
        builder.ins().bor(int_flag, f64_flag)
    }

    /// Extracts an `i32` string index from a boxed JS value (SMI or IEEE-754 `f64`).
    ///
    /// - SMI: jumps to `have_idx_blk(idx_i32)`.
    /// - Boxed `f64`:
    ///   - `NaN`: jumps to `have_idx_blk(0i32)` (`ToIntegerOrInfinity(NaN) == 0`).
    ///   - `-1.0 < f < 2^31`: truncates toward zero (`-0.0`, `-0.5` -> `0`) and jumps to `have_idx_blk(idx_i32)`.
    ///   - Out of range (`<= -1.0`, `>= 2^31`, `±Infinity`): jumps to `out_of_range_blk`.
    /// - Non-number (`undefined`, string, object, bool, null): jumps to `slow_blk`.
    fn emit_extract_string_idx_i32(
        &self,
        builder: &mut FunctionBuilder<'_>,
        arg_v: Value,
        have_idx_blk: Block,
        out_of_range_blk: Block,
        slow_blk: Block,
    ) {
        let smi_idx_blk = builder.create_block();
        let f64_idx_blk = builder.create_block();
        let f64_val_blk = builder.create_block();
        let f64_range_blk = builder.create_block();
        let f64_in_range_blk = builder.create_block();
        let is_smi = self.is_int(builder, arg_v);
        builder
            .ins()
            .brif(is_smi, smi_idx_blk, &[], f64_idx_blk, &[]);

        builder.switch_to_block(smi_idx_blk);
        let smi_i32 = builder.ins().ireduce(types::I32, arg_v);
        builder
            .ins()
            .jump(have_idx_blk, &[BlockArg::Value(smi_i32)]);

        builder.switch_to_block(f64_idx_blk);
        let is_f64 = self.is_f64(builder, arg_v);
        builder.ins().brif(is_f64, f64_val_blk, &[], slow_blk, &[]);

        builder.switch_to_block(f64_val_blk);
        let f = builder
            .ins()
            .bitcast(types::F64, MemFlagsData::new(), arg_v);
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let zero_i32 = builder.ins().iconst(types::I32, 0);
        builder.ins().brif(
            is_nan,
            have_idx_blk,
            &[BlockArg::Value(zero_i32)],
            f64_range_blk,
            &[],
        );

        builder.switch_to_block(f64_range_blk);
        let neg_one = builder.ins().f64const(-1.0);
        let upper = builder.ins().f64const(2_147_483_648.0);
        let gt_neg_one = builder.ins().fcmp(FloatCC::GreaterThan, f, neg_one);
        let lt_upper = builder.ins().fcmp(FloatCC::LessThan, f, upper);
        let in_range = builder.ins().band(gt_neg_one, lt_upper);
        builder
            .ins()
            .brif(in_range, f64_in_range_blk, &[], out_of_range_blk, &[]);

        builder.switch_to_block(f64_in_range_blk);
        let trunc_i32 = builder.ins().fcvt_to_sint_sat(types::I32, f);
        builder
            .ins()
            .jump(have_idx_blk, &[BlockArg::Value(trunc_i32)]);
    }

    #[inline]
    fn box_i32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, val);
        let tag = builder.ins().iconst(types::I64, TAG_INT);
        builder.ins().bor(tag, ext)
    }

    #[inline]
    fn box_bool(&self, builder: &mut FunctionBuilder<'_>, flag: Value) -> Value {
        let ext = builder.ins().uextend(types::I64, flag);
        let tag = builder.ins().iconst(types::I64, TAG_BOOL);
        builder.ins().bor(tag, ext)
    }

    #[inline]
    fn box_f64(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        let is_nan = builder.ins().fcmp(FloatCC::Unordered, f, f);
        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), f);
        let canon = builder.ins().iconst(types::I64, CANONICAL_NAN);
        builder.ins().select(is_nan, canon, raw_bits)
    }

    fn box_u32(&self, builder: &mut FunctionBuilder<'_>, val: Value) -> Value {
        let is_high = builder.ins().icmp_imm_s(IntCC::SignedLessThan, val, 0);
        let f64_blk = builder.create_block();
        let smi_blk = builder.create_block();
        let done_blk = builder.create_block();
        let out_param = builder.append_block_param(done_blk, types::I64);
        builder.ins().brif(is_high, f64_blk, &[], smi_blk, &[]);

        builder.switch_to_block(f64_blk);
        let f = builder.ins().fcvt_from_uint(types::F64, val);
        let boxed_f = self.box_f64(builder, f);
        builder.ins().jump(done_blk, &[BlockArg::Value(boxed_f)]);

        builder.switch_to_block(smi_blk);
        let boxed_i = self.box_i32(builder, val);
        builder.ins().jump(done_blk, &[BlockArg::Value(boxed_i)]);

        builder.switch_to_block(done_blk);
        out_param
    }

    fn box_to_i64(&self, builder: &mut FunctionBuilder<'_>, val: Value, repr: Repr) -> Value {
        match repr {
            Repr::I32 => self.box_i32(builder, val),
            Repr::U32 => self.box_u32(builder, val),
            Repr::F64 => self.box_f64(builder, val),
            Repr::Bool => self.box_bool(builder, val),
            Repr::Boxed => val,
        }
    }

    fn unbox_to_f64(&self, builder: &mut FunctionBuilder<'_>, val: Value, repr: Repr) -> Value {
        match repr {
            Repr::F64 => val,
            Repr::I32 => builder.ins().fcvt_from_sint(types::F64, val),
            Repr::U32 => builder.ins().fcvt_from_uint(types::F64, val),
            Repr::Bool => {
                let ext = builder.ins().uextend(types::I32, val);
                builder.ins().fcvt_from_sint(types::F64, ext)
            }
            Repr::Boxed => {
                let is_i = self.is_int(builder, val);
                let int_blk = builder.create_block();
                let f64_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::F64);
                builder.ins().brif(is_i, int_blk, &[], f64_blk, &[]);

                builder.switch_to_block(int_blk);
                let iv = builder.ins().ireduce(types::I32, val);
                let fv = builder.ins().fcvt_from_sint(types::F64, iv);
                builder.ins().jump(done_blk, &[BlockArg::Value(fv)]);

                builder.switch_to_block(f64_blk);
                let dv = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
                builder.ins().jump(done_blk, &[BlockArg::Value(dv)]);

                builder.switch_to_block(done_blk);
                out_param
            }
        }
    }

    /// Converts a sequence index (`I32`, `U32`, `F64`, `Bool`, or `Boxed` int/integer-double)
    /// into an `I32`, deopting on non-integer or non-numeric boxed values instead of truncating
    /// raw IEEE-754 double bits.
    fn unbox_index_to_i32(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        repr: Repr,
        frame: u32,
    ) -> Value {
        match repr {
            Repr::I32 | Repr::U32 => val,
            Repr::F64 => {
                let iv = builder.ins().fcvt_to_sint_sat(types::I32, val);
                let back = builder.ins().fcvt_from_sint(types::F64, iv);
                let not_exact = builder.ins().fcmp(FloatCC::NotEqual, val, back);
                self.emit_deopt_if(builder, not_exact, frame);
                iv
            }
            Repr::Boxed => {
                let top16 = builder.ins().ushr_imm_u(val, 48);
                let is_int = builder.ins().icmp_imm_s(IntCC::Equal, top16, 0xfff9);
                let int_blk = builder.create_block();
                let non_int_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I32);
                builder.set_cold_block(non_int_blk);
                builder.ins().brif(is_int, int_blk, &[], non_int_blk, &[]);

                builder.switch_to_block(int_blk);
                let iv = builder.ins().ireduce(types::I32, val);
                builder.ins().jump(done_blk, &[BlockArg::Value(iv)]);

                builder.switch_to_block(non_int_blk);
                let not_num = builder
                    .ins()
                    .icmp_imm_u(IntCC::UnsignedGreaterThan, top16, 0xfff8);
                self.emit_deopt_if(builder, not_num, frame);
                let fv = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
                let f_iv = builder.ins().fcvt_to_sint_sat(types::I32, fv);
                let back = builder.ins().fcvt_from_sint(types::F64, f_iv);
                let not_exact = builder.ins().fcmp(FloatCC::NotEqual, fv, back);
                self.emit_deopt_if(builder, not_exact, frame);
                builder.ins().jump(done_blk, &[BlockArg::Value(f_iv)]);

                builder.switch_to_block(done_blk);
                out_param
            }
            Repr::Bool => self.convert_repr(builder, val, repr, Repr::I32),
        }
    }

    fn convert_repr(
        &self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        from: Repr,
        to: Repr,
    ) -> Value {
        if from == to {
            return val;
        }
        match (from, to) {
            (Repr::Boxed, Repr::I32) | (Repr::Boxed, Repr::U32) => {
                builder.ins().ireduce(types::I32, val)
            }
            (Repr::Boxed, Repr::F64) => self.unbox_to_f64(builder, val, Repr::Boxed),
            (Repr::Boxed, Repr::Bool) => {
                let bit = builder.ins().band_imm_u(val, 1);
                builder.ins().ireduce(types::I8, bit)
            }
            (_, Repr::Boxed) => self.box_to_i64(builder, val, from),
            (Repr::I32, Repr::F64) => builder.ins().fcvt_from_sint(types::F64, val),
            (Repr::U32, Repr::F64) => builder.ins().fcvt_from_uint(types::F64, val),
            (Repr::I32, Repr::U32) | (Repr::U32, Repr::I32) => val,
            (Repr::Bool, Repr::F64) => self.unbox_to_f64(builder, val, Repr::Bool),
            (Repr::Bool, Repr::I32) | (Repr::Bool, Repr::U32) => {
                builder.ins().uextend(types::I32, val)
            }
            (Repr::F64, Repr::I32) => self.f64_to_i32_trunc(builder, val),
            (Repr::F64, Repr::U32) => builder.ins().fcvt_to_uint_sat(types::I32, val),
            (Repr::I32, Repr::Bool) | (Repr::U32, Repr::Bool) => {
                builder.ins().icmp_imm_s(IntCC::NotEqual, val, 0)
            }
            (Repr::F64, Repr::Bool) => {
                let zero = builder.ins().f64const(0.0);
                let ne_zero = builder.ins().fcmp(FloatCC::NotEqual, val, zero);
                let not_nan = builder.ins().fcmp(FloatCC::Equal, val, val);
                builder.ins().band(ne_zero, not_nan)
            }
            (Repr::I32, Repr::I32)
            | (Repr::U32, Repr::U32)
            | (Repr::F64, Repr::F64)
            | (Repr::Bool, Repr::Bool) => val,
        }
    }

    fn f64_to_i32_trunc(&self, builder: &mut FunctionBuilder<'_>, f: Value) -> Value {
        // Truncate via i64 then reduce to i32 so values in [-2^52, 2^52] match JS `ToInt32`
        // modularly rather than saturating to i32::MAX / i32::MIN.
        let i64v = builder.ins().fcvt_to_sint_sat(types::I64, f);
        builder.ins().ireduce(types::I32, i64v)
    }

    /// Converts a value of any representation to `i32` per ECMA-262 `ToInt32` inline.
    /// Handles `I32`, `U32`, `Bool`, `null`, `undefined`, and finite `F64` in `[-2^31, 2^31 - 1]`
    /// without deopting; non-finite/out-of-range floats and other heap types deopt via `frame`.
    fn emit_to_i32_inline(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        val: Value,
        repr: Repr,
        frame: u32,
    ) -> Value {
        match repr {
            Repr::I32 | Repr::U32 => val,
            Repr::Bool => builder.ins().uextend(types::I32, val),
            Repr::F64 => {
                let min_v = builder.ins().f64const(-4_503_599_627_370_496.0);
                let max_v = builder.ins().f64const(4_503_599_627_370_496.0);
                let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, val, min_v);
                let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, val, max_v);
                let in_range = builder.ins().band(ge_min, le_max);
                self.emit_deopt_unless(builder, in_range, frame);
                self.f64_to_i32_trunc(builder, val)
            }
            Repr::Boxed => {
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I32);
                let int_blk = builder.create_block();
                let not_int_blk = builder.create_block();
                builder.set_cold_block(not_int_blk);

                let is_i = self.is_int(builder, val);
                builder.ins().brif(is_i, int_blk, &[], not_int_blk, &[]);

                builder.switch_to_block(int_blk);
                let iv = builder.ins().ireduce(types::I32, val);
                builder.ins().jump(done_blk, &[BlockArg::Value(iv)]);

                builder.switch_to_block(not_int_blk);
                let is_f = self.is_f64(builder, val);
                let f64_blk = builder.create_block();
                let deopt_blk = builder.create_block();
                builder.set_cold_block(f64_blk);
                builder.set_cold_block(deopt_blk);
                builder.ins().brif(is_f, f64_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(f64_blk);
                let fv = builder.ins().bitcast(types::F64, MemFlagsData::new(), val);
                let min_v = builder.ins().f64const(-4_503_599_627_370_496.0);
                let max_v = builder.ins().f64const(4_503_599_627_370_496.0);
                let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, fv, min_v);
                let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, fv, max_v);
                let in_range = builder.ins().band(ge_min, le_max);
                self.emit_deopt_unless(builder, in_range, frame);
                let fi = self.f64_to_i32_trunc(builder, fv);
                builder.ins().jump(done_blk, &[BlockArg::Value(fi)]);

                builder.switch_to_block(deopt_blk);
                let always = builder.ins().iconst(types::I8, 1);
                self.emit_deopt_if(builder, always, frame);
                let dummy = builder.ins().iconst(types::I32, 0);
                builder.ins().jump(done_blk, &[BlockArg::Value(dummy)]);

                builder.switch_to_block(done_blk);
                out_param
            }
        }
    }

    /// Stores `ctx.resume_pc` from `frame` and, when inside an inlined callee, records a
    /// [`DeoptSite`] and stores its index in `ctx.deopt_site_id` so stack trace capture
    /// observes the exact position and full inline frame chain.
    fn emit_push_inline_site(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        frame: u32,
    ) -> Option<Value> {
        let fs = self.graph.frames.get(frame as usize)?;
        let pc_v = builder.ins().iconst(types::I32, i64::from(fs.pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        if fs.caller.is_none() {
            let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX));
            builder.ins().store(
                MemFlagsData::trusted(),
                no_site,
                self.ctx_ptr,
                offset_of!(JitContext, deopt_site_id) as i32,
            );
            return None;
        }
        let (site_idx, _resume_pc) = self.record_deopt_site(frame, DeoptKind::Other);
        let prev = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
        builder.ins().store(
            MemFlagsData::trusted(),
            site_v,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        Some(prev)
    }

    /// Stores `ctx.resume_pc` from `frame` before calling a slow-path Rust helper.
    #[inline]
    fn store_resume_pc_for_frame(&self, builder: &mut FunctionBuilder<'_>, frame: u32) {
        if let Some(fs) = self.graph.frames.get(frame as usize) {
            let pc_v = builder.ins().iconst(types::I32, i64::from(fs.pc));
            builder.ins().store(
                MemFlagsData::trusted(),
                pc_v,
                self.ctx_ptr,
                offset_of!(JitContext, resume_pc) as i32,
            );
        }
    }

    /// Saves the current `ctx.jit_fp` and publishes this frame's native FP when
    /// `lazy_jit_fp` is enabled, so Rust helpers and stack unwinders observe the
    /// exact frame chain without paying a store/restore on the hot fast-call path.
    #[inline]
    fn push_lazy_jit_fp(&self, builder: &mut FunctionBuilder<'_>) -> Option<Value> {
        if !self.lazy_jit_fp {
            return None;
        }
        let old = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, jit_fp) as i32,
        );
        let fp = builder.ins().get_frame_pointer(self.ptr_ty);
        builder.ins().store(
            MemFlagsData::trusted(),
            fp,
            self.ctx_ptr,
            offset_of!(JitContext, jit_fp) as i32,
        );
        Some(old)
    }

    #[inline]
    fn pop_lazy_jit_fp(&self, builder: &mut FunctionBuilder<'_>, saved: Option<Value>) {
        if let Some(old) = saved {
            builder.ins().store(
                MemFlagsData::trusted(),
                old,
                self.ctx_ptr,
                offset_of!(JitContext, jit_fp) as i32,
            );
        }
    }

    /// Restores `ctx.jit_fp` to this frame's caller frame pointer (`*(fp + 0)`).
    #[inline]
    fn restore_jit_fp(&self, builder: &mut FunctionBuilder<'_>) {
        let fp = builder.ins().get_frame_pointer(self.ptr_ty);
        let caller_fp = builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::trusted(), fp, 0);
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_fp,
            self.ctx_ptr,
            offset_of!(JitContext, jit_fp) as i32,
        );
    }

    /// Restores `ctx.deopt_site_id` saved by [`Self::emit_push_inline_site`].
    fn emit_pop_inline_site(&self, builder: &mut FunctionBuilder<'_>, saved: Option<Value>) {
        if let Some(prev) = saved {
            builder.ins().store(
                MemFlagsData::trusted(),
                prev,
                self.ctx_ptr,
                offset_of!(JitContext, deopt_site_id) as i32,
            );
        }
    }

    /// Builds a [`DeoptSite`] walking `frame_idx`'s caller chain (outermost → innermost).
    fn record_deopt_site(&mut self, frame_idx: u32, kind: DeoptKind) -> (u32, u32) {
        let mut frames = Vec::new();
        let mut cur = self.graph.frames.get(frame_idx as usize);
        while let Some(fs) = cur {
            frames.push(DeoptFrame {
                proto_id: fs.proto_id,
                resume_pc: fs.pc,
            });
            cur = fs.caller.as_deref();
        }
        frames.reverse();
        if frames.is_empty() {
            frames.push(DeoptFrame {
                proto_id: self.graph.proto_id,
                resume_pc: 0,
            });
        }
        let resume_pc = frames.first().map_or(0, |f| f.resume_pc);
        let site_idx = self.deopt_sites.len() as u32;
        self.deopt_sites.push(DeoptSite {
            frames,
            check_pc: Some(self.current_check_pc),
            kind,
        });
        (site_idx, resume_pc)
    }

    /// Creates a cold deoptimization exit block that boxes live `FrameState` values ONLY
    /// on the cold path, writes `resume_pc` / `deopt_site_id` / `fuel`, and returns
    /// `JIT_STATUS_BAILOUT`.
    fn fill_cold_deopt_block(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        deopt_blk: Block,
        frame_idx: u32,
    ) {
        self.fill_cold_deopt_block_kind(builder, deopt_blk, frame_idx, DeoptKind::Other);
    }

    fn fill_cold_deopt_block_kind(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        deopt_blk: Block,
        frame_idx: u32,
        kind: DeoptKind,
    ) {
        builder.set_cold_block(deopt_blk);
        builder.switch_to_block(deopt_blk);
        self.flush_promoted_globals(builder);

        if self.fast_call_abi {
            self.emit_fast_call_cold_exit(builder, frame_idx, kind, JIT_STATUS_BAILOUT);
            return;
        }

        let (site_idx, resume_pc) = self.record_deopt_site(frame_idx, kind);

        // Box and store every live register from the outermost (caller) FrameState snapshot
        // ONLY in this cold block. When deopting from inside an inlined callee, `resume_pc`
        // points to the caller's call PC, so `ctx.regs_ptr` belongs to the caller frame.
        if let Some(mut fs) = self.graph.frames.get(frame_idx as usize) {
            while let Some(parent) = fs.caller.as_deref() {
                fs = parent;
            }
            let regs_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, regs_ptr) as i32,
            );
            let live: Vec<(u16, ValId)> = fs.live_regs.clone();
            let fs_proto_id = fs.proto_id;
            let fs_pc = fs.pc;
            for (reg, vid) in live {
                if let Some((val, repr)) = self.get_val(vid) {
                    let boxed = self.box_to_i64(builder, val, repr);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), boxed, regs_ptr, (reg as i32) * 8);
                } else {
                    debug_assert!(
                        false,
                        "fill_cold_deopt_block_kind: live reg r{reg} has no SSA value for {vid:?} (proto={fs_proto_id}, pc={fs_pc})"
                    );
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        undef_v,
                        regs_ptr,
                        (reg as i32) * 8,
                    );
                }
            }
        }

        self.flush_fuel(builder);
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
        builder.ins().store(
            MemFlagsData::trusted(),
            site_v,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        self.restore_jit_fp(builder);
        let status = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
        builder.ins().return_(&[status]);
    }

    fn emit_fuel_exhausted_return(
        &self,
        builder: &mut FunctionBuilder<'_>,
        resume_pc: u32,
        live_regs: &[(u16, Value, Repr)],
    ) {
        self.flush_promoted_globals(builder);
        if self.fast_call_abi {
            let rc = self.graph.reg_count;
            let regs_buf_ptr = if rc == 0 {
                builder.ins().iconst(self.ptr_ty, 0)
            } else {
                let slot =
                    builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                        cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                        u32::from(rc) * 8,
                        3,
                    ));
                let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                for r in 0..rc {
                    builder
                        .ins()
                        .stack_store(types::I64, undef, slot, (r as i32) * 8);
                }
                for &(reg, val, repr) in live_regs {
                    if reg < rc {
                        let boxed = self.box_to_i64(builder, val, repr);
                        builder
                            .ins()
                            .stack_store(types::I64, boxed, slot, (reg as i32) * 8);
                    }
                }
                builder.ins().stack_addr(self.ptr_ty, slot, 0)
            };
            self.flush_fuel(builder);
            self.emit_fast_call_depth_dec(builder);
            let helpers_ptr = self.helpers_ptr_cold(builder);
            let exit_fn = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted().with_readonly(),
                helpers_ptr,
                offset_of!(JitHelpers, fast_call_exit) as i32,
            );
            let pid_v = builder
                .ins()
                .iconst(types::I32, i64::from(self.graph.proto_id));
            let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
            let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX));
            let status_v = builder
                .ins()
                .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
            let rc_v = builder.ins().iconst(types::I32, i64::from(rc));
            let saved_fp = self.push_lazy_jit_fp(builder);
            let call = builder.ins().call_indirect(
                self.fast_call_exit_sig,
                exit_fn,
                &[
                    self.ctx_ptr,
                    pid_v,
                    pc_v,
                    no_site,
                    status_v,
                    self.this_bits,
                    regs_buf_ptr,
                    rc_v,
                ],
            );
            let res = builder.inst_results(call)[0];
            if let Some(old) = saved_fp {
                self.pop_lazy_jit_fp(builder, Some(old));
            } else {
                self.restore_jit_fp(builder);
            }
            builder.ins().return_(&[res]);
            return;
        }
        if !live_regs.is_empty() {
            let regs_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, regs_ptr) as i32,
            );
            for &(reg, val, repr) in live_regs {
                let boxed = self.box_to_i64(builder, val, repr);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), boxed, regs_ptr, (reg as i32) * 8);
            }
        }
        self.flush_fuel(builder);
        let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX));
        builder.ins().store(
            MemFlagsData::trusted(),
            no_site,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        self.restore_jit_fp(builder);
        let status = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_FUEL_EXHAUSTED));
        builder.ins().return_(&[status]);
    }

    fn emit_deopt_if(&mut self, builder: &mut FunctionBuilder<'_>, cond: Value, frame_idx: u32) {
        self.emit_deopt_if_kind(builder, cond, frame_idx, DeoptKind::Other);
    }

    fn emit_deopt_if_kind(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        cond: Value,
        frame_idx: u32,
        kind: DeoptKind,
    ) {
        let cond = if let (Some(seed), Some(sig)) = (self.opt_fail_seed, self.opt_fail_sig) {
            let site_idx = self.opt_fail_site_idx;
            self.opt_fail_site_idx = self.opt_fail_site_idx.wrapping_add(1);
            let slot = self.graph.proto_id.wrapping_mul(31).wrapping_add(site_idx) & 255;
            let threshold = opt_fail_mix(
                seed,
                u64::from(site_idx).wrapping_add(u64::from(self.graph.proto_id) << 32),
            );
            let fn_ptr = builder.ins().iconst(
                self.ptr_ty,
                opt_fail_should_deopt as *const () as usize as i64,
            );
            let slot_v = builder.ins().iconst(types::I32, i64::from(slot));
            let thr_v = builder.ins().iconst(types::I32, i64::from(threshold));
            let call = builder.ins().call_indirect(sig, fn_ptr, &[slot_v, thr_v]);
            let res = builder.inst_results(call)[0];
            let force_deopt = builder.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
            builder.ins().bor(cond, force_deopt)
        } else {
            cond
        };
        let deopt_blk = builder.create_block();
        let ok_blk = builder.create_block();
        builder.ins().brif(cond, deopt_blk, &[], ok_blk, &[]);
        self.fill_cold_deopt_block_kind(builder, deopt_blk, frame_idx, kind);
        builder.switch_to_block(ok_blk);
    }

    fn emit_deopt_unless(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        cond: Value,
        frame_idx: u32,
    ) {
        self.emit_deopt_unless_kind(builder, cond, frame_idx, DeoptKind::Other);
    }

    fn emit_deopt_unless_kind(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        cond: Value,
        frame_idx: u32,
        kind: DeoptKind,
    ) {
        if self.opt_fail_seed.is_some() && self.opt_fail_sig.is_some() {
            let not_ok = builder.ins().bxor_imm_u(cond, 1);
            self.emit_deopt_if_kind(builder, not_ok, frame_idx, kind);
            return;
        }
        let deopt_blk = builder.create_block();
        let ok_blk = builder.create_block();
        builder.ins().brif(cond, ok_blk, &[], deopt_blk, &[]);
        self.fill_cold_deopt_block_kind(builder, deopt_blk, frame_idx, kind);
        builder.switch_to_block(ok_blk);
    }

    #[inline]
    fn emit_arena_hdr(&self, builder: &mut FunctionBuilder<'_>, cell_off_i32: Value) -> Value {
        let off_ptr = if self.ptr_ty == types::I32 {
            cell_off_i32
        } else {
            builder.ins().uextend(self.ptr_ty, cell_off_i32)
        };
        let masked = builder.ins().band(off_ptr, self.arena_mask);
        let byte_off = builder.ins().ishl_imm_s(masked, 3);
        builder.ins().iadd(self.arena_base, byte_off)
    }

    /// Returns an `I8` boolean indicating whether `actual_proto == want_proto_idx`,
    /// or (when `want_proto_idx != 0`) `actual_proto` is a live non-dict
    /// `HeapKind::Object` whose own `[[Prototype]]` is a clean `Object.prototype`
    /// and whose shape has no accessor or read-only data slots.
    fn emit_proto_or_clean_obj_proto_ok(
        &self,
        builder: &mut FunctionBuilder<'_>,
        actual_proto: Value,
        want_proto_idx: u32,
    ) -> Value {
        let exact_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_proto, i64::from(want_proto_idx));
        if want_proto_idx == 0 {
            return exact_ok;
        }
        let fast_blk = builder.create_block();
        let check_clean_blk = builder.create_block();
        let check_hdr_blk = builder.create_block();
        let fail_blk = builder.create_block();
        let merge_blk = builder.create_block();
        builder.append_block_param(merge_blk, types::I8);

        builder
            .ins()
            .brif(exact_ok, fast_blk, &[], check_clean_blk, &[]);

        builder.switch_to_block(fast_blk);
        let one = builder.ins().iconst(types::I8, 1);
        builder.ins().jump(merge_blk, &[BlockArg::Value(one)]);

        builder.switch_to_block(check_clean_blk);
        let ap_nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, actual_proto, 0);
        let op_clean = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, object_proto_clean) as i32,
        );
        let op_clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, op_clean, 0);
        let op_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, object_proto_idx) as i32,
        );
        let op_idx_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, op_idx, 0);
        let arena_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let pre_ok1 = builder.ins().band(ap_nonzero, op_clean_ok);
        let pre_ok2 = builder.ins().band(op_idx_ok, arena_ok);
        let pre_ok = builder.ins().band(pre_ok1, pre_ok2);
        builder
            .ins()
            .brif(pre_ok, check_hdr_blk, &[], fail_blk, &[]);

        builder.switch_to_block(check_hdr_blk);
        let ap_hdr = self.emit_arena_hdr(builder, actual_proto);
        let ap_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ap_hdr, 0);
        let ap_kind = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), ap_hdr, 4);
        let ap_state = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), ap_hdr, 5);
        let ap_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), ap_hdr, 7);
        let ap_proto = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), ap_hdr, 8);
        let kind_ok = builder.ins().icmp_imm_s(
            IntCC::Equal,
            ap_kind,
            i64::from(crate::value::HeapKind::Object as u8),
        );
        let live_ok = builder.ins().icmp_imm_s(
            IntCC::NotEqual,
            ap_state,
            i64::from(crate::gc::header::CellState::Free as u8),
        );
        let dict_bits = builder.ins().band_imm_s(
            ap_flags,
            i64::from(crate::gc::header::CellFlags::DICT_MODE.bits()),
        );
        let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, dict_bits, 0);
        let proto_match = builder.ins().icmp(IntCC::Equal, ap_proto, op_idx);
        let bad_shape_bits = builder.ins().band_imm_s(
            ap_shape,
            i64::from(crate::shape::ShapeId::FLAG_ACCESSOR | crate::shape::ShapeId::FLAG_READONLY),
        );
        let shape_clean = builder.ins().icmp_imm_s(IntCC::Equal, bad_shape_bits, 0);
        let ok1 = builder.ins().band(kind_ok, live_ok);
        let ok2 = builder.ins().band(not_dict, proto_match);
        let ok3 = builder.ins().band(ok1, ok2);
        let ok = builder.ins().band(ok3, shape_clean);
        builder.ins().jump(merge_blk, &[BlockArg::Value(ok)]);

        builder.switch_to_block(fail_blk);
        let zero = builder.ins().iconst(types::I8, 0);
        builder.ins().jump(merge_blk, &[BlockArg::Value(zero)]);

        builder.switch_to_block(merge_blk);
        builder.block_params(merge_blk)[0]
    }

    /// Resolves the ASCII byte data pointer for an arena string header.
    /// Handles `STR_KIND_FLAT_ASCII`, depth-1 `STR_KIND_PART` over flat/large-flat ASCII,
    /// and `STR_KIND_LARGE_FLAT` with `STR_FLAG_ASCII`. Branches to `slow_blk` otherwise.
    fn emit_ascii_str_data_ptr(
        &self,
        builder: &mut FunctionBuilder<'_>,
        str_hdr: Value,
        slow_blk: Block,
    ) -> Value {
        let mem = MemFlagsData::trusted();
        let data_off = i64::from(STR_FLAT_DATA_BYTE_OFFSET);
        let hit_blk = builder.create_block();
        let data_param = builder.append_block_param(hit_blk, self.ptr_ty);

        let flags = builder.ins().load(types::I8, mem, str_hdr, 7);
        let ascii_bit = builder
            .ins()
            .band_imm_s(flags, i64::from(STR_FLAG_ASCII.bits()));
        let is_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
        let subkind_chk_blk = builder.create_block();
        builder
            .ins()
            .brif(is_ascii, subkind_chk_blk, &[], slow_blk, &[]);

        builder.switch_to_block(subkind_chk_blk);
        let subkind = builder.ins().band_imm_s(flags, i64::from(STR_KIND_MASK));
        let is_flat =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, subkind, i64::from(STR_KIND_FLAT_ASCII));
        let flat_blk = builder.create_block();
        let not_flat_blk = builder.create_block();
        builder
            .ins()
            .brif(is_flat, flat_blk, &[], not_flat_blk, &[]);

        builder.switch_to_block(flat_blk);
        let flat_ptr = builder.ins().iadd_imm_s(str_hdr, data_off);
        builder.ins().jump(hit_blk, &[BlockArg::Value(flat_ptr)]);

        builder.switch_to_block(not_flat_blk);
        let is_part = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, subkind, i64::from(STR_KIND_PART));
        let part_blk = builder.create_block();
        let not_part_blk = builder.create_block();
        builder
            .ins()
            .brif(is_part, part_blk, &[], not_part_blk, &[]);

        builder.switch_to_block(part_blk);
        let parent_idx =
            builder
                .ins()
                .load(types::I32, mem, str_hdr, STR_FLAT_DATA_BYTE_OFFSET as i32);
        let start = builder.ins().load(
            types::I32,
            mem,
            str_hdr,
            STR_FLAT_DATA_BYTE_OFFSET as i32 + 4,
        );
        let start_ext = if self.ptr_ty == types::I32 {
            start
        } else {
            builder.ins().uextend(self.ptr_ty, start)
        };
        let parent_hdr = self.emit_arena_hdr(builder, parent_idx);
        let p_flags = builder.ins().load(types::I8, mem, parent_hdr, 7);
        let p_subkind = builder.ins().band_imm_s(p_flags, i64::from(STR_KIND_MASK));
        let p_is_flat =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, p_subkind, i64::from(STR_KIND_FLAT_ASCII));
        let p_flat_blk = builder.create_block();
        let p_not_flat_blk = builder.create_block();
        builder
            .ins()
            .brif(p_is_flat, p_flat_blk, &[], p_not_flat_blk, &[]);

        builder.switch_to_block(p_flat_blk);
        let p_flat_base = builder.ins().iadd_imm_s(parent_hdr, data_off);
        let p_flat_ptr = builder.ins().iadd(p_flat_base, start_ext);
        builder.ins().jump(hit_blk, &[BlockArg::Value(p_flat_ptr)]);

        builder.switch_to_block(p_not_flat_blk);
        let p_is_large =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, p_subkind, i64::from(STR_KIND_LARGE_FLAT));
        let p_large_blk = builder.create_block();
        builder
            .ins()
            .brif(p_is_large, p_large_blk, &[], slow_blk, &[]);

        builder.switch_to_block(p_large_blk);
        let p_raw = builder.ins().load(
            self.ptr_ty,
            mem,
            parent_hdr,
            STR_FLAT_DATA_BYTE_OFFSET as i32,
        );
        let p_raw_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, p_raw, 0);
        let p_large_ok = builder.create_block();
        builder.ins().brif(p_raw_nz, p_large_ok, &[], slow_blk, &[]);

        builder.switch_to_block(p_large_ok);
        let p_large_ptr = builder.ins().iadd(p_raw, start_ext);
        builder.ins().jump(hit_blk, &[BlockArg::Value(p_large_ptr)]);

        builder.switch_to_block(not_part_blk);
        let is_large =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, subkind, i64::from(STR_KIND_LARGE_FLAT));
        let large_blk = builder.create_block();
        builder.ins().brif(is_large, large_blk, &[], slow_blk, &[]);

        builder.switch_to_block(large_blk);
        let raw_ptr =
            builder
                .ins()
                .load(self.ptr_ty, mem, str_hdr, STR_FLAT_DATA_BYTE_OFFSET as i32);
        let raw_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, raw_ptr, 0);
        builder
            .ins()
            .brif(raw_nz, hit_blk, &[BlockArg::Value(raw_ptr)], slow_blk, &[]);

        builder.switch_to_block(hit_blk);
        data_param
    }

    /// Emits one 4-word `SizeClass::W4` string cell (flat ASCII if `total_len <= 16` and both
    /// operands are `STR_KIND_FLAT_ASCII`, else `STR_KIND_ROPE`). Caller guarantees bump budget
    /// room for this cell, non-empty ASCII operands, and no `u32` overflow in `total_len`.
    /// Returns `(new_cell_i32, new_hdr, boxed_handle)`.
    #[allow(clippy::too_many_arguments)]
    fn emit_write_ascii_concat_cell(
        &self,
        builder: &mut FunctionBuilder<'_>,
        new_cell_i32: Value,
        a_idx: Value,
        b_idx: Value,
        a_hdr: Value,
        b_hdr: Value,
        flags_a: Value,
        flags_b: Value,
        len_a: Value,
        total_len: Value,
    ) -> (Value, Value, Value) {
        let mem = MemFlagsData::trusted();
        let data_off = STR_FLAT_DATA_BYTE_OFFSET as i32;
        let new_cell = builder.ins().uextend(types::I64, new_cell_i32);
        let byte_off = builder.ins().ishl_imm_s(new_cell, 3);
        let new_hdr = builder.ins().iadd(self.arena_base, byte_off);
        let total_u64 = builder.ins().uextend(types::I64, total_len);
        let word1 = builder.ins().ishl_imm_s(total_u64, 32);
        builder.ins().store(mem, word1, new_hdr, 8);

        let either_flags = builder.ins().bor(flags_a, flags_b);
        let either_kind = builder
            .ins()
            .band_imm_s(either_flags, i64::from(STR_KIND_MASK));
        let both_flat = builder.ins().icmp_imm_s(IntCC::Equal, either_kind, 0);
        let fits_flat = builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, total_len, 16);
        let do_flat = builder.ins().band(both_flat, fits_flat);

        let flat_blk = builder.create_block();
        let rope_blk = builder.create_block();
        let done_blk = builder.create_block();
        builder.ins().brif(do_flat, flat_blk, &[], rope_blk, &[]);

        builder.switch_to_block(flat_blk);
        let w0_flat = encode_word0(
            0,
            HeapKind::String as u8,
            CellState::New,
            0,
            CellFlags::from_bits(STR_KIND_FLAT_ASCII | STR_FLAG_ASCII.bits()),
        );
        let w0_flat_v = builder.ins().iconst(types::I64, w0_flat as i64);
        builder.ins().store(mem, w0_flat_v, new_hdr, 0);
        let a_w2 = builder.ins().load(types::I64, mem, a_hdr, data_off);
        let a_w3 = builder.ins().load(types::I64, mem, a_hdr, data_off + 8);
        let b_w2 = builder.ins().load(types::I64, mem, b_hdr, data_off);
        let b_w3 = builder.ins().load(types::I64, mem, b_hdr, data_off + 8);

        let la_lt8 = builder.ins().icmp_imm_s(IntCC::UnsignedLessThan, len_a, 8);
        let lt8_blk = builder.create_block();
        let ge8_blk = builder.create_block();
        let eq8_blk = builder.create_block();
        let gt8_blk = builder.create_block();
        builder.ins().brif(la_lt8, lt8_blk, &[], ge8_blk, &[]);

        builder.switch_to_block(lt8_blk);
        let sh_l = builder.ins().ishl_imm_s(len_a, 3);
        let sixty_four = builder.ins().iconst(types::I32, 64);
        let sh_r = builder.ins().isub(sixty_four, sh_l);
        let b2_lo = builder.ins().ishl(b_w2, sh_l);
        let out_w2_lt = builder.ins().bor(a_w2, b2_lo);
        let b2_hi = builder.ins().ushr(b_w2, sh_r);
        let b3_lo = builder.ins().ishl(b_w3, sh_l);
        let out_w3_lt = builder.ins().bor(b2_hi, b3_lo);
        builder.ins().store(mem, out_w2_lt, new_hdr, data_off);
        builder.ins().store(mem, out_w3_lt, new_hdr, data_off + 8);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(ge8_blk);
        let la_eq8 = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 8);
        builder.ins().brif(la_eq8, eq8_blk, &[], gt8_blk, &[]);

        builder.switch_to_block(eq8_blk);
        builder.ins().store(mem, a_w2, new_hdr, data_off);
        builder.ins().store(mem, b_w2, new_hdr, data_off + 8);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(gt8_blk);
        let la_m8 = builder.ins().iadd_imm_s(len_a, -8);
        let sh_l_gt = builder.ins().ishl_imm_s(la_m8, 3);
        let b2_gt = builder.ins().ishl(b_w2, sh_l_gt);
        let out_w3_gt = builder.ins().bor(a_w3, b2_gt);
        builder.ins().store(mem, a_w2, new_hdr, data_off);
        builder.ins().store(mem, out_w3_gt, new_hdr, data_off + 8);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(rope_blk);
        let w0_rope = encode_word0(
            0,
            HeapKind::String as u8,
            CellState::New,
            0,
            CellFlags::from_bits(STR_KIND_ROPE | STR_FLAG_ASCII.bits()),
        );
        let w0_rope_v = builder.ins().iconst(types::I64, w0_rope as i64);
        builder.ins().store(mem, w0_rope_v, new_hdr, 0);
        let a_u64 = builder.ins().uextend(types::I64, a_idx);
        let b_u64 = builder.ins().uextend(types::I64, b_idx);
        let b_hi = builder.ins().ishl_imm_s(b_u64, 32);
        let word2 = builder.ins().bor(a_u64, b_hi);
        builder.ins().store(mem, word2, new_hdr, data_off);
        builder.ins().store(mem, total_u64, new_hdr, data_off + 8);
        builder.ins().jump(done_blk, &[]);

        builder.switch_to_block(done_blk);
        let tag = builder
            .ins()
            .iconst(types::I64, ((STRING_HANDLE_PREFIX as u64) << 32) as i64);
        let boxed = builder.ins().bor(tag, new_cell);
        (new_cell_i32, new_hdr, boxed)
    }

    /// Checks young bump allocation availability for `n_cells` 4-word (`SizeClass::W4`) cells
    /// (`cursors != 0`, `cursor + 4*n <= end`, `allocated + 32*n < nursery_budget`,
    /// `live + side + 32*n < next_full_trigger`, `!gc_stress`). On success, advances bump cursor,
    /// `live_bytes`, and `allocated_since_gc`, returning the first allocated cell index (`I32`).
    /// Branches to `slow_blk` on any guard miss.
    fn emit_young_bump_str_cells(
        &self,
        builder: &mut FunctionBuilder<'_>,
        n_cells: i64,
        slow_blk: Block,
    ) -> Value {
        let mem = MemFlagsData::trusted();
        let ptr_ty = self.ptr_ty;
        let base = offset_of!(JitContext, alloc);
        let words = n_cells * 4;
        let bytes = n_cells * 32;

        let cursors = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, cursors)) as i32,
        );
        let cursors_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
        let guard_blk = builder.create_block();
        builder
            .ins()
            .brif(cursors_ok, guard_blk, &[], slow_blk, &[]);

        builder.switch_to_block(guard_blk);
        let cursor = builder.ins().load(types::I32, mem, cursors, 0);
        let end = builder.ins().load(types::I32, mem, cursors, 4);
        let room = builder.ins().isub(end, cursor);
        let room_ok = builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, room, words);

        let allocated_ptr = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, allocated_since_gc)) as i32,
        );
        let allocated = builder.ins().load(types::I64, mem, allocated_ptr, 0);
        let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
        let nursery = builder.ins().load(
            types::I64,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, nursery_budget)) as i32,
        );
        let nursery_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, allocated_next, nursery);

        let live_ptr = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, live_bytes)) as i32,
        );
        let live = builder.ins().load(types::I64, mem, live_ptr, 0);
        let live_next = builder.ins().iadd_imm_s(live, bytes);
        let side_ptr = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, side_bytes)) as i32,
        );
        let side = builder.ins().load(types::I64, mem, side_ptr, 0);
        let trigger_ptr = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, next_full_trigger)) as i32,
        );
        let trigger = builder.ins().load(types::I64, mem, trigger_ptr, 0);
        let total_live = builder.ins().iadd(live_next, side);
        let budget_ok = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, total_live, trigger);

        let stress_ptr = builder.ins().load(
            ptr_ty,
            mem,
            self.ctx_ptr,
            (base + offset_of!(JitAllocState, gc_stress)) as i32,
        );
        let stress = builder.ins().load(types::I8, mem, stress_ptr, 0);
        let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

        let ok = builder.ins().band(room_ok, nursery_ok);
        let ok = builder.ins().band(ok, budget_ok);
        let ok = builder.ins().band(ok, stress_off);
        let alloc_blk = builder.create_block();
        builder.ins().brif(ok, alloc_blk, &[], slow_blk, &[]);

        builder.switch_to_block(alloc_blk);
        let next_cursor = builder.ins().iadd_imm_s(cursor, words);
        builder.ins().store(mem, next_cursor, cursors, 0);
        builder.ins().store(mem, live_next, live_ptr, 0);
        builder.ins().store(mem, allocated_next, allocated_ptr, 0);
        cursor
    }

    /// Inline young bump allocation for concatenating two non-empty ASCII strings.
    #[allow(clippy::too_many_arguments)]
    fn emit_inline_ascii_concat_2(
        &self,
        builder: &mut FunctionBuilder<'_>,
        a_idx: Value,
        b_idx: Value,
        a_hdr: Value,
        b_hdr: Value,
        len_a: Value,
        len_b: Value,
        slow_blk: Block,
    ) -> Value {
        let mem = MemFlagsData::trusted();
        let flags_a = builder.ins().load(types::I8, mem, a_hdr, 7);
        let flags_b = builder.ins().load(types::I8, mem, b_hdr, 7);
        let both_flags = builder.ins().band(flags_a, flags_b);
        let ascii_bit = builder
            .ins()
            .band_imm_s(both_flags, i64::from(STR_FLAG_ASCII.bits()));
        let both_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
        let total_len = builder.ins().iadd(len_a, len_b);
        let no_ovf = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, total_len, len_a);
        let pre_ok = builder.ins().band(both_ascii, no_ovf);
        let bump_blk = builder.create_block();
        builder.ins().brif(pre_ok, bump_blk, &[], slow_blk, &[]);

        builder.switch_to_block(bump_blk);
        let cell = self.emit_young_bump_str_cells(builder, 1, slow_blk);
        let (_, _, boxed) = self.emit_write_ascii_concat_cell(
            builder, cell, a_idx, b_idx, a_hdr, b_hdr, flags_a, flags_b, len_a, total_len,
        );
        boxed
    }

    fn emit_arena_write_barrier(
        &self,
        builder: &mut FunctionBuilder<'_>,
        cell_off_i32: Value,
        hdr_ptr: Value,
        val_v: Value,
    ) {
        let hi = builder.ins().ushr_imm_u(val_v, 48);
        let is_handle = builder.ins().icmp_imm_s(IntCC::Equal, hi, 0xfffd);
        let check_state_blk = builder.create_block();
        let slow_wb_blk = builder.create_block();
        builder.set_cold_block(slow_wb_blk);
        let done_wb_blk = builder.create_block();
        builder
            .ins()
            .brif(is_handle, check_state_blk, &[], done_wb_blk, &[]);

        builder.switch_to_block(check_state_blk);
        let st = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hdr_ptr, 5);
        let is_old = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, st, i64::from(CellState::Old.bits()));
        builder
            .ins()
            .brif(is_old, slow_wb_blk, &[], done_wb_blk, &[]);

        builder.switch_to_block(slow_wb_blk);
        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, barrier_cell) as i32,
        );
        let _ = builder.ins().call_indirect(
            self.barrier_cell_sig,
            fn_ptr,
            &[self.ctx_ptr, cell_off_i32],
        );
        builder.ins().jump(done_wb_blk, &[]);

        builder.switch_to_block(done_wb_blk);
    }

    fn emit_check_object_hdr(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        obj_v: Value,
        forbidden_flags: u8,
        expected_shape: u32,
        frame: u32,
    ) -> (Value, Value) {
        let arena_bad = builder.ins().icmp_imm_s(IntCC::Equal, self.arena_base, 0);
        self.emit_deopt_if_kind(builder, arena_bad, frame, DeoptKind::Shape);
        let prefix = builder.ins().ushr_imm_u(obj_v, 32);
        let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
        let prefix_bad = builder.ins().icmp(IntCC::NotEqual, prefix, want_prefix);
        self.emit_deopt_if_kind(builder, prefix_bad, frame, DeoptKind::Shape);
        let cell_off = builder.ins().ireduce(types::I32, obj_v);
        let cell_bad = builder.ins().icmp_imm_s(IntCC::Equal, cell_off, 0);
        self.emit_deopt_if_kind(builder, cell_bad, frame, DeoptKind::Shape);

        let hdr = self.emit_arena_hdr(builder, cell_off);
        let flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hdr, 7);
        let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden_flags));
        let flags_bad = builder.ins().icmp_imm_s(IntCC::NotEqual, bad_flags, 0);
        self.emit_deopt_if_kind(builder, flags_bad, frame, DeoptKind::Shape);

        let actual_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 0);
        let want_shape = builder.ins().iconst(types::I32, i64::from(expected_shape));
        let shape_bad = builder
            .ins()
            .icmp(IntCC::NotEqual, actual_shape, want_shape);
        self.emit_deopt_if_kind(builder, shape_bad, frame, DeoptKind::Shape);
        (cell_off, hdr)
    }

    #[inline]
    fn bump_ic_hit(&self, builder: &mut FunctionBuilder<'_>) {
        let hits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, ic_hits) as i32,
        );
        let hits_next = builder.ins().iadd_imm_s(hits, 1);
        builder.ins().store(
            MemFlagsData::trusted(),
            hits_next,
            self.ctx_ptr,
            offset_of!(JitContext, ic_hits) as i32,
        );
    }

    fn emit_check_seq_hdr(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        obj_v: Value,
        frame: u32,
    ) -> (Value, Value, Value) {
        let arena_bad = builder.ins().icmp_imm_s(IntCC::Equal, self.arena_base, 0);
        self.emit_deopt_if_kind(builder, arena_bad, frame, DeoptKind::Shape);
        let cell_off = builder.ins().ireduce(types::I32, obj_v);
        let cell_bad = builder.ins().icmp_imm_s(IntCC::Equal, cell_off, 0);
        self.emit_deopt_if_kind(builder, cell_bad, frame, DeoptKind::Shape);
        let prefix = builder.ins().ushr_imm_u(obj_v, 32);
        let arr_pref = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
        let ta_pref = builder.ins().iconst(types::I64, TYPED_ARRAY_HANDLE_PREFIX);
        let str_pref = builder.ins().iconst(types::I64, 0xfffd_0000_u32 as i64);
        let is_arr_h = builder.ins().icmp(IntCC::Equal, prefix, arr_pref);
        let is_ta_h = builder.ins().icmp(IntCC::Equal, prefix, ta_pref);
        let is_str_h = builder.ins().icmp(IntCC::Equal, prefix, str_pref);
        let kind_ok = builder.ins().bor(is_arr_h, is_ta_h);
        let kind_ok = builder.ins().bor(kind_ok, is_str_h);
        self.emit_deopt_unless_kind(builder, kind_ok, frame, DeoptKind::Shape);

        let hdr = self.emit_arena_hdr(builder, cell_off);
        let shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 0);
        let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
        let inl_tag = builder
            .ins()
            .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
        let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);
        let is_inl = builder.ins().icmp(IntCC::Equal, shape, inl_tag);
        let is_dense_arr = builder.ins().bor(is_vec, is_inl);
        let ta_lo = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_I8));
        let ta_hi = builder
            .ins()
            .iconst(types::I32, i64::from(FAST_META_TA_F32));
        let ge_lo = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, shape, ta_lo);
        let le_hi = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, shape, ta_hi);
        let is_ta = builder.ins().band(ge_lo, le_hi);
        // Reject detached, resizable-buffer (RAB), and non-writable TypedArray views
        // whose cached `len`/`data_ptr` are zeroed in `ta_cached_fields`.
        let ta_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hdr, 7);
        let ta_writable = builder
            .ins()
            .band_imm_s(ta_flags, i64::from(TA_FLAG_WRITABLE.bits()));
        let ta_writable_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ta_writable, 0);
        let arr_ok = builder.ins().band(is_arr_h, is_dense_arr);
        let ta_ok = builder.ins().band(is_ta_h, is_ta);
        let ta_ok = builder.ins().band(ta_ok, ta_writable_ok);
        let ok = builder.ins().bor(arr_ok, ta_ok);
        let ok = builder.ins().bor(ok, is_str_h);
        self.emit_deopt_unless_kind(builder, ok, frame, DeoptKind::Shape);
        (cell_off, hdr, shape)
    }

    #[inline]
    fn emit_seq_data_ptr(
        &self,
        builder: &mut FunctionBuilder<'_>,
        hdr: Value,
        shape: Value,
    ) -> Value {
        let inl_tag = builder
            .ins()
            .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
        let is_inl = builder.ins().icmp(IntCC::Equal, shape, inl_tag);
        let vec_ptr = builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::trusted(), hdr, 24);
        let inl_ptr = builder.ins().iadd_imm_s(hdr, 16);
        builder.ins().select(is_inl, inl_ptr, vec_ptr)
    }

    #[inline]
    fn idx_to_ptr(&self, builder: &mut FunctionBuilder<'_>, idx_i32: Value) -> Value {
        if self.ptr_ty == types::I32 {
            idx_i32
        } else {
            builder.ins().uextend(self.ptr_ty, idx_i32)
        }
    }

    fn emit_bytecode_op(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        pc: u32,
        dst: Option<u16>,
        frame: u32,
        result_repr: Repr,
    ) {
        let out_v = self.emit_bytecode_op_inner(builder, pc, dst, frame);
        let _ = result_repr;
        self.set_val(id, out_v, Repr::Boxed);
    }

    fn emit_bytecode_op_inner(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        pc: u32,
        dst: Option<u16>,
        frame: u32,
    ) -> Value {
        self.emit_frame_flush(builder, frame);
        self.flush_promoted_globals(builder);
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, exec_single_op) as i32,
        );
        let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
        let saved_site = self.emit_push_inline_site(builder, frame);
        let call =
            builder
                .ins()
                .call_indirect(self.exec_single_op_sig, fn_ptr, &[self.ctx_ptr, pc_v]);
        let status = builder.inst_results(call)[0];
        self.emit_pop_inline_site(builder, saved_site);
        if self.has_fuel_limit {
            self.reload_fuel(builder);
        }
        self.reload_promoted_globals(builder, frame);
        let is_ok = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_OK));
        let ok_blk = builder.create_block();
        let exit_blk = builder.create_block();
        builder.set_cold_block(exit_blk);
        builder.ins().brif(is_ok, ok_blk, &[], exit_blk, &[]);

        builder.switch_to_block(exit_blk);
        let is_bail = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_BAILOUT));
        let bail_blk = builder.create_block();
        let not_bail_blk = builder.create_block();
        builder.set_cold_block(bail_blk);
        builder.set_cold_block(not_bail_blk);
        builder
            .ins()
            .brif(is_bail, bail_blk, &[], not_bail_blk, &[]);

        builder.switch_to_block(bail_blk);
        let rpc = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let no_site = builder.ins().iconst(types::I32, i64::from(u32::MAX));
        builder.ins().store(
            MemFlagsData::trusted(),
            no_site,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            rpc,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        self.restore_jit_fp(builder);
        let bail_code = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_BAILOUT));
        builder.ins().return_(&[bail_code]);

        builder.switch_to_block(not_bail_blk);
        let is_ret = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(SINGLE_OP_RETURN));
        let ret_blk = builder.create_block();
        let err_blk = builder.create_block();
        builder.set_cold_block(ret_blk);
        builder.set_cold_block(err_blk);
        builder.ins().brif(is_ret, ret_blk, &[], err_blk, &[]);

        builder.switch_to_block(ret_blk);
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        self.restore_jit_fp(builder);
        let ok_code = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
        builder.ins().return_(&[ok_code]);

        builder.switch_to_block(err_blk);
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        self.emit_error_return(builder, frame);

        builder.switch_to_block(ok_blk);
        let fresh_regs_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        if let Some(d) = dst {
            builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                fresh_regs_ptr,
                (d as i32) * 8,
            )
        } else {
            builder.ins().iconst(types::I64, TAG_UNDEFINED)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_helper_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        callee_v: Value,
        this_v: Value,
        arg_vals: &[Value],
        call_ic_idx: Option<u32>,
        frame: u32,
        done_blk: Block,
    ) {
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        let args_ptr = if arg_vals.is_empty() {
            builder.ins().iconst(self.ptr_ty, 0)
        } else {
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                (arg_vals.len() * 8) as u32,
                3,
            ));
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .stack_store(types::I64, av, slot, (i * 8) as i32);
            }
            builder.ins().stack_addr(self.ptr_ty, slot, 0)
        };
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let call_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, call) as i32,
        );
        let slow_argc = builder.ins().iconst(types::I32, arg_vals.len() as i64);
        let ic_bits = call_ic_idx.unwrap_or(u32::MAX);
        let slow_ic = builder.ins().iconst(types::I32, i64::from(ic_bits));
        let old_pid = self.emit_fast_call_save_proto_id(builder);
        let saved_site = self.emit_push_inline_site(builder, frame);
        let saved_fp = self.push_lazy_jit_fp(builder);
        let slow_call = builder.ins().call_indirect(
            self.call_sig,
            call_fn,
            &[self.ctx_ptr, callee_v, this_v, args_ptr, slow_argc, slow_ic],
        );
        let slow_ret = builder.inst_results(slow_call)[0];
        self.pop_lazy_jit_fp(builder, saved_fp);
        self.emit_pop_inline_site(builder, saved_site);
        self.emit_fast_call_restore_proto_id(builder, old_pid);
        self.bb_dt_entry_cache = None;
        self.emit_check_helper_error_to(builder, frame, done_blk, &[BlockArg::Value(slow_ret)]);
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_helper_call_with_err_blk(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        callee_v: Value,
        this_v: Value,
        arg_vals: &[Value],
        call_ic_idx: Option<u32>,
        frame: u32,
        done_blk: Block,
        err_blk: Block,
    ) {
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        let args_ptr = if arg_vals.is_empty() {
            builder.ins().iconst(self.ptr_ty, 0)
        } else {
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                (arg_vals.len() * 8) as u32,
                3,
            ));
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .stack_store(types::I64, av, slot, (i * 8) as i32);
            }
            builder.ins().stack_addr(self.ptr_ty, slot, 0)
        };
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let call_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, call) as i32,
        );
        let slow_argc = builder.ins().iconst(types::I32, arg_vals.len() as i64);
        let ic_bits = call_ic_idx.unwrap_or(u32::MAX);
        let slow_ic = builder.ins().iconst(types::I32, i64::from(ic_bits));
        let old_pid = self.emit_fast_call_save_proto_id(builder);
        let saved_site = self.emit_push_inline_site(builder, frame);
        let saved_fp = self.push_lazy_jit_fp(builder);
        let slow_call = builder.ins().call_indirect(
            self.call_sig,
            call_fn,
            &[self.ctx_ptr, callee_v, this_v, args_ptr, slow_argc, slow_ic],
        );
        let slow_ret = builder.inst_results(slow_call)[0];
        self.pop_lazy_jit_fp(builder, saved_fp);
        self.emit_pop_inline_site(builder, saved_site);
        self.emit_fast_call_restore_proto_id(builder, old_pid);
        self.bb_dt_entry_cache = None;
        self.reload_fuel(builder);
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        builder
            .ins()
            .brif(is_err, err_blk, &[], done_blk, &[BlockArg::Value(slow_ret)]);
    }

    /// Plans a branch-free specialized copy of `lp.body`, returning an optional dedicated exit
    /// block and the deterministic list of escaping `(ValId, Repr)` values that must be threaded
    /// through extra Cranelift exit block parameters.
    #[allow(clippy::type_complexity)]
    fn plan_pure_for_in_specialization(
        &self,
        lp: &super::PureForInLoop,
        dom: &DomTree,
    ) -> Option<(Option<BlockId>, Vec<(ValId, Repr)>)> {
        if lp.body.is_empty() {
            return None;
        }
        let body_set: HashSet<BlockId> = lp.body.iter().copied().collect();
        // Skip nested pure `for..in` loops.
        for other in &self.graph.pure_for_in_loops {
            if other.header != lp.header
                && (body_set.contains(&other.header) || body_set.contains(&other.preheader))
            {
                return None;
            }
        }
        // Only `lp.header` may have predecessors outside `lp.body`, and its only outside
        // predecessor must be `lp.preheader`.
        for &bb in &lp.body {
            for &pred in &self.graph.blocks[bb.idx()].preds {
                if !body_set.contains(&pred) && (bb != lp.header || pred != lp.preheader) {
                    return None;
                }
            }
        }
        let mut body_defs: HashMap<ValId, (BlockId, Repr)> = HashMap::new();
        for &bb in &lp.body {
            for phi in &self.graph.blocks[bb.idx()].phis {
                body_defs.insert(phi.id, (bb, phi.repr));
            }
            for inst in &self.graph.blocks[bb.idx()].insts {
                body_defs.insert(inst.id, (bb, inst.repr));
            }
        }
        let mut escaping: Vec<(ValId, Repr)> = Vec::new();
        let mut escaping_seen: HashSet<ValId> = HashSet::new();
        let mut record = |v: ValId| {
            if let Some(&(_, repr)) = body_defs.get(&v)
                && escaping_seen.insert(v)
            {
                escaping.push((v, repr));
            }
        };
        let record_frame = |frame_idx: u32, record: &mut dyn FnMut(ValId)| {
            let mut cur = self.graph.frames.get(frame_idx as usize);
            while let Some(fs) = cur {
                for &(_, v) in &fs.live_regs {
                    record(v);
                }
                cur = fs.caller.as_deref();
            }
        };
        for bb in &self.graph.blocks {
            if body_set.contains(&bb.id) {
                continue;
            }
            for phi in &bb.phis {
                for &(pred, v) in &phi.args {
                    if !body_set.contains(&pred) {
                        record(v);
                    }
                }
            }
            for inst in &bb.insts {
                super::visit_op_operands(&inst.op, |v| {
                    record(v);
                });
                if let Some(frame_idx) = super::op_frame(&inst.op) {
                    record_frame(frame_idx, &mut record);
                }
            }
            match bb.term {
                Terminator::Branch { cond, .. } => record(cond),
                Terminator::Return(v) => record(v),
                Terminator::Deopt { frame } => record_frame(frame, &mut record),
                _ => {}
            }
        }
        if escaping.is_empty() {
            return Some((None, Vec::new()));
        }
        let mut exit_bbs: Vec<BlockId> = Vec::new();
        for &bb in &lp.body {
            match self.graph.blocks[bb.idx()].term {
                Terminator::Jump(dst) => {
                    if !body_set.contains(&dst) && !exit_bbs.contains(&dst) {
                        exit_bbs.push(dst);
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if !body_set.contains(&then_bb) && !exit_bbs.contains(&then_bb) {
                        exit_bbs.push(then_bb);
                    }
                    if !body_set.contains(&else_bb) && !exit_bbs.contains(&else_bb) {
                        exit_bbs.push(else_bb);
                    }
                }
                _ => {}
            }
        }
        if exit_bbs.len() != 1 {
            return None;
        }
        let exit_bb = exit_bbs[0];
        if !self.graph.blocks[exit_bb.idx()]
            .preds
            .iter()
            .all(|pred| body_set.contains(pred))
        {
            return None;
        }
        for &(v, _) in &escaping {
            let &(def_bb, _) = body_defs.get(&v)?;
            for &pred in &self.graph.blocks[exit_bb.idx()].preds {
                if !dom.dominates(def_bb, pred) {
                    return None;
                }
            }
        }
        Some((Some(exit_bb), escaping))
    }

    /// Emits the pure `for..in` preheader guard and returns `(pass_blk, fail_blk, hdr)`.
    fn emit_pure_for_in_guard_check(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        lp: &super::PureForInLoop,
    ) -> Option<(
        cranelift_codegen::ir::Block,
        cranelift_codegen::ir::Block,
        Value,
    )> {
        let (Some((ov, or)), Some((ssv, ssr)), Some((spv, spr)), Some((kv, kr))) = (
            self.get_val(lp.obj),
            self.get_val(lp.snap_shape),
            self.get_val(lp.snap_packed),
            self.get_val(lp.keys),
        ) else {
            return None;
        };
        let ob = self.box_to_i64(builder, ov, or);
        let snap_shape_b = self.box_to_i64(builder, ssv, ssr);
        let snap_packed_b = self.box_to_i64(builder, spv, spr);
        let kb = self.box_to_i64(builder, kv, kr);

        let ok_hdr_blk = builder.create_block();
        let ok_check_blk = builder.create_block();
        let pass_blk = builder.create_block();
        let fail_blk = builder.create_block();
        builder.set_cold_block(fail_blk);

        let pfx_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
        let ss_pfx = builder.ins().band(snap_shape_b, pfx_mask);
        let ss_is_int = builder.ins().icmp_imm_s(IntCC::Equal, ss_pfx, TAG_INT);
        let sp_valid = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, snap_packed_b, TAG_UNDEFINED);
        let arena_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let obj_pfx = builder.ins().ushr_imm_u(ob, 32);
        let want_obj_pfx = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
        let obj_pfx_ok = builder.ins().icmp(IntCC::Equal, obj_pfx, want_obj_pfx);
        let obj_cell = builder.ins().ireduce(types::I32, ob);
        let obj_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, obj_cell, 0);
        let keys_pfx = builder.ins().ushr_imm_u(kb, 32);
        let want_arr_pfx = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
        let keys_pfx_ok = builder.ins().icmp(IntCC::Equal, keys_pfx, want_arr_pfx);
        let keys_cell = builder.ins().ireduce(types::I32, kb);
        let keys_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, keys_cell, 0);
        let pre_ok = builder.ins().band(ss_is_int, sp_valid);
        let pre_ok = builder.ins().band(pre_ok, arena_ok);
        let pre_ok = builder.ins().band(pre_ok, obj_pfx_ok);
        let pre_ok = builder.ins().band(pre_ok, obj_cell_ok);
        let global_this = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_this_bits) as i32,
        );
        let not_global = builder.ins().icmp(IntCC::NotEqual, ob, global_this);
        let pre_ok = builder.ins().band(pre_ok, keys_pfx_ok);
        let pre_ok = builder.ins().band(pre_ok, keys_cell_ok);
        let pre_ok = builder.ins().band(pre_ok, not_global);
        builder.ins().brif(pre_ok, ok_hdr_blk, &[], fail_blk, &[]);

        builder.switch_to_block(ok_hdr_blk);
        let hdr = self.emit_arena_hdr(builder, obj_cell);
        let flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), hdr, 7);
        let bad_mask = CellFlags::DICT_MODE.bits()
            | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits()
            | CellFlags::HAS_HOST_DATA.bits();
        let bad_flags = builder.ins().band_imm_s(flags, i64::from(bad_mask));
        let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
        let cur_shape = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 0);
        let snap_shape_i32 = builder.ins().ireduce(types::I32, snap_shape_b);
        let shape_eq = builder.ins().icmp(IntCC::Equal, cur_shape, snap_shape_i32);
        let non_packed = builder.ins().band_imm_u(
            cur_shape,
            i64::from(crate::shape::ShapeId::FLAG_NON_PACKED_ENUM),
        );
        let packed_ok = builder.ins().icmp_imm_s(IntCC::Equal, non_packed, 0);
        let cur_proto_idx = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
        let proto_clean = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, for_in_proto_clean) as i32,
        );
        let want_proto_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, object_proto_idx) as i32,
        );
        let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
        let proto_eq = builder
            .ins()
            .icmp(IntCC::Equal, cur_proto_idx, want_proto_idx);
        let chk0 = builder.ins().band(flags_ok, shape_eq);
        let chk0 = builder.ins().band(chk0, packed_ok);
        let chk0 = builder.ins().band(chk0, clean_ok);
        let chk0 = builder.ins().band(chk0, proto_eq);
        builder.ins().brif(chk0, ok_check_blk, &[], fail_blk, &[]);

        builder.switch_to_block(ok_check_blk);
        let slot_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            hdr,
            (OBJ_SLOT_LEN_OFFSET * 8) as i32,
        );
        let keys_hdr = self.emit_arena_hdr(builder, keys_cell);
        let keys_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), keys_hdr, 12);
        let keys_nn = builder
            .ins()
            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, keys_len, 0);
        let keys_le_inline = builder.ins().icmp_imm_u(
            IntCC::UnsignedLessThanOrEqual,
            keys_len,
            INLINE_PROP_SLOTS as i64,
        );
        let keys_le_slots = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, keys_len, slot_len);
        let len_ok = builder.ins().band(keys_nn, keys_le_inline);
        let len_ok = builder.ins().band(len_ok, keys_le_slots);
        builder.ins().brif(len_ok, pass_blk, &[], fail_blk, &[]);

        Some((pass_blk, fail_blk, hdr))
    }

    /// Emits a preheader guard for a pure `for..in` loop and records `(flag, hdr)`
    /// for all blocks in the loop body.
    fn emit_pure_for_in_preheader_guard(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        lp: &super::PureForInLoop,
    ) {
        let Some((pass_blk, fail_blk, hdr)) = self.emit_pure_for_in_guard_check(builder, lp) else {
            return;
        };
        let merge_blk = builder.create_block();
        let flag_param = builder.append_block_param(merge_blk, types::I8);
        let hdr_param = builder.append_block_param(merge_blk, self.ptr_ty);

        builder.switch_to_block(pass_blk);
        let one = builder.ins().iconst(types::I8, 1);
        builder
            .ins()
            .jump(merge_blk, &[BlockArg::Value(one), BlockArg::Value(hdr)]);

        builder.switch_to_block(fail_blk);
        let zero = builder.ins().iconst(types::I8, 0);
        let zero_ptr = builder.ins().iconst(self.ptr_ty, 0);
        builder.ins().jump(
            merge_blk,
            &[BlockArg::Value(zero), BlockArg::Value(zero_ptr)],
        );

        builder.switch_to_block(merge_blk);
        let flag_var = builder.declare_var(types::I8);
        builder.def_var(flag_var, flag_param);
        for &bb in &lp.body {
            self.pure_for_in_by_bb.insert(
                bb,
                (
                    lp.obj,
                    lp.snap_shape,
                    lp.snap_packed,
                    Some(flag_var),
                    hdr_param,
                ),
            );
        }
        for &dead_id in &lp.dead_key_loads {
            self.pure_for_in_dead_keys.insert(dead_id);
        }
    }

    fn lower_specialized_loop_body(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        body_set: &HashSet<BlockId>,
        rpo: &[BlockId],
        has_non_branch_use: &[bool],
        mark_lowered: bool,
    ) -> Option<()> {
        for &bb_id in rpo {
            if !body_set.contains(&bb_id) {
                continue;
            }
            self.known_obj_hdr.clear();
            self.verified_cells.clear();
            self.bb_dt_entry_cache = None;
            self.cur_bb = bb_id;
            let bi = bb_id.idx();
            let cl_blk = self.cl_blocks[bi];
            builder.switch_to_block(cl_blk);

            let insts = &self.graph.blocks[bi].insts;
            let term = self.graph.blocks[bi].term;
            let fused_cmp = match (term, insts.last()) {
                (Terminator::Branch { cond, .. }, Some(last))
                    if last.id == cond
                        && matches!(last.op, Op::CmpI32 { .. })
                        && !has_non_branch_use
                            .get(cond.0 as usize)
                            .copied()
                            .unwrap_or(true) =>
                {
                    Some(last.op.clone())
                }
                _ => None,
            };
            let end = if fused_cmp.is_some() {
                insts.len() - 1
            } else {
                insts.len()
            };
            for inst in &insts[..end] {
                if !self.lower_inst(builder, inst.id, &inst.op, inst.repr, inst.pc) {
                    return None;
                }
                if super::op_effects(&inst.op)
                    .intersects(super::Effects::SHAPES.union(super::Effects::CALLS_JS))
                {
                    self.verified_cells.clear();
                }
            }
            self.lower_terminator(builder, bb_id, term, fused_cmp.as_ref())?;
            if mark_lowered {
                self.already_lowered_bbs.insert(bb_id);
            }
        }
        Some(())
    }

    /// Lowers a branch-free specialized copy of `lp.body` entered from `pass_blk`,
    /// and immediately lowers the unspecialized fallback copy entered from `fail_blk`,
    /// adding exit block parameters for any values escaping `lp.body`.
    #[allow(clippy::too_many_arguments)]
    fn emit_specialized_pure_for_in_loop(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        lp: &super::PureForInLoop,
        preheader: BlockId,
        pass_blk: cranelift_codegen::ir::Block,
        fail_blk: cranelift_codegen::ir::Block,
        hdr: Value,
        exit_plan: (Option<BlockId>, Vec<(ValId, Repr)>),
        rpo: &[BlockId],
        has_non_branch_use: &[bool],
    ) -> Option<()> {
        let body_set: HashSet<BlockId> = lp.body.iter().copied().collect();
        let saved_cl_blocks: Vec<(BlockId, cranelift_codegen::ir::Block)> = lp
            .body
            .iter()
            .map(|&bb| (bb, self.cl_blocks[bb.idx()]))
            .collect();
        let saved_vals = self.values.clone();
        let saved_pure_by_bb = self.pure_for_in_by_bb.clone();
        let saved_dead_keys = self.pure_for_in_dead_keys.clone();
        let saved_cur_bb = self.cur_bb;
        let saved_known_hdr = self.known_obj_hdr.clone();
        let saved_verified = self.verified_cells.clone();

        let (exit_bb_opt, escaping) = exit_plan;
        let mut exit_param_vals: Vec<(ValId, Value, Repr)> = Vec::new();
        if let Some(exit_bb) = exit_bb_opt
            && !escaping.is_empty()
        {
            let exit_cl = self.cl_blocks[exit_bb.idx()];
            exit_param_vals.reserve(escaping.len());
            for &(v, repr) in &escaping {
                let p = builder.append_block_param(exit_cl, repr_to_cl_type(repr));
                exit_param_vals.push((v, p, repr));
            }
            self.extra_exit_params.insert(exit_bb, escaping);
        }

        let mut fast_phi_vals: Vec<(ValId, Value, Repr)> = Vec::new();
        for &bb in &lp.body {
            let fast_blk = builder.create_block();
            for phi in &self.graph.blocks[bb.idx()].phis {
                let ty = repr_to_cl_type(phi.repr);
                let param = builder.append_block_param(fast_blk, ty);
                fast_phi_vals.push((phi.id, param, phi.repr));
            }
            self.cl_blocks[bb.idx()] = fast_blk;
        }
        for (vid, param, repr) in fast_phi_vals {
            self.set_val(vid, param, repr);
        }

        // Enter the fast loop copy from `pass_blk`.
        builder.switch_to_block(pass_blk);
        self.emit_jump_edge(builder, preheader, lp.header)?;

        for &bb in &lp.body {
            self.pure_for_in_by_bb
                .insert(bb, (lp.obj, lp.snap_shape, lp.snap_packed, None, hdr));
        }
        for &dead_id in &lp.dead_key_loads {
            self.pure_for_in_dead_keys.insert(dead_id);
        }

        self.lower_specialized_loop_body(builder, &body_set, rpo, has_non_branch_use, false)?;

        // Restore state for the unspecialized fallback loop.
        for (bb, old_blk) in saved_cl_blocks {
            self.cl_blocks[bb.idx()] = old_blk;
        }
        self.values = saved_vals;
        self.pure_for_in_by_bb = saved_pure_by_bb;
        self.pure_for_in_dead_keys = saved_dead_keys;
        self.bb_dt_entry_cache = None;
        self.cur_bb = saved_cur_bb;
        self.known_obj_hdr = saved_known_hdr;
        self.verified_cells = saved_verified;

        // Branch `fail_blk` to the unspecialized fallback loop header and lower it now.
        builder.switch_to_block(fail_blk);
        self.emit_jump_edge(builder, preheader, lp.header)?;

        self.lower_specialized_loop_body(builder, &body_set, rpo, has_non_branch_use, true)?;

        if let Some(exit_bb) = exit_bb_opt {
            self.extra_exit_params.remove(&exit_bb);
            for (v, p, repr) in exit_param_vals {
                self.set_val(v, p, repr);
            }
        }
        Some(())
    }

    /// Clears the active pure `for..in` loop fast-path flag when a slow path may run user JS.
    #[inline]
    fn clear_pure_for_in_flag(&mut self, builder: &mut FunctionBuilder<'_>) {
        if let Some(&(_, _, _, Some(pflag_var), _)) = self.pure_for_in_by_bb.get(&self.cur_bb) {
            let zero = builder.ins().iconst(types::I8, 0);
            builder.def_var(pflag_var, zero);
        }
    }

    /// Fast path for `globalThis.<name> = val` via `ctx.global_ics_ptr`.
    /// Branches to `done_blk` after storing `val_bits` directly when `ob == global_this`,
    /// `realm_index == 0`, `name_idx` is a non-lexical writable data property on the global
    /// object, and `global_struct_epoch` matches. Otherwise jumps to `not_global_blk`.
    fn emit_try_global_this_set_fast(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        ob: Value,
        name_idx: u16,
        val_bits: Value,
        done_blk: Block,
        not_global_blk: Block,
    ) {
        let check_ics_blk = builder.create_block();
        let check_slot_blk = builder.create_block();
        let check_var_blk = builder.create_block();
        let var_arena_blk = builder.create_block();
        let var_dict_blk = builder.create_block();
        let var_dict_addr_blk = builder.create_block();
        let var_store_blk = builder.create_block();
        let var_ptr_param = builder.append_block_param(var_store_blk, self.ptr_ty);

        let global_this = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_this_bits) as i32,
        );
        let is_global = builder.ins().icmp(IntCC::Equal, ob, global_this);
        let realm_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, realm_index) as i32,
        );
        let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
        let g_ok = builder.ins().band(is_global, is_realm0);
        builder
            .ins()
            .brif(g_ok, check_ics_blk, &[], not_global_blk, &[]);

        builder.switch_to_block(check_ics_blk);
        let ics_len = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_len) as i32,
        );
        let idx_c = builder.ins().iconst(self.ptr_ty, i64::from(name_idx));
        let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
        let ics_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_ptr) as i32,
        );
        let ics_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
        let both = builder.ins().band(in_b, ics_ok);
        builder
            .ins()
            .brif(both, check_slot_blk, &[], not_global_blk, &[]);

        builder.switch_to_block(check_slot_blk);
        let byte_off = builder.ins().iconst(
            self.ptr_ty,
            (usize::from(name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
        );
        let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
        // Must NOT be a lexical binding (`let`/`const`): `globalThis.x` accesses the global object.
        let lex_slot = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            slot_ptr,
            offset_of!(GlobalIcSlot, lex_slot) as i32,
        );
        let not_lex = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, lex_slot, i64::from(u32::MAX as i32));
        let var_writable = builder.ins().load(
            types::I8,
            MemFlagsData::trusted(),
            slot_ptr,
            offset_of!(GlobalIcSlot, var_writable) as i32,
        );
        let var_writable_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_writable, 0);
        let ok0 = builder.ins().band(not_lex, var_writable_ok);
        builder
            .ins()
            .brif(ok0, check_var_blk, &[], not_global_blk, &[]);

        builder.switch_to_block(check_var_blk);
        let struct_epoch_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_struct_epoch_ptr) as i32,
        );
        let cur_struct_epoch =
            builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
        let var_struct_epoch = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            slot_ptr,
            offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
        );
        let se_nz = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
        let se_eq = builder
            .ins()
            .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
        let se_ok = builder.ins().band(se_nz, se_eq);
        builder
            .ins()
            .brif(se_ok, var_arena_blk, &[], not_global_blk, &[]);

        builder.switch_to_block(var_arena_blk);
        let var_cell_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            slot_ptr,
            offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
        );
        let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
        builder.ins().brif(
            var_ptr_ok,
            var_store_blk,
            &[BlockArg::Value(var_cell_ptr)],
            var_dict_blk,
            &[],
        );

        builder.switch_to_block(var_dict_blk);
        let var_dict_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            slot_ptr,
            offset_of!(GlobalIcSlot, var_dict_idx) as i32,
        );
        let dict_idx_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, var_dict_idx, i64::from(u32::MAX as i32));
        let dict_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_dict_entries_ptr) as i32,
        );
        let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
        let dict_len = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_dict_entries_len) as i32,
        );
        let dict_ib = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
        let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
        let dict_ok = builder.ins().band(dict_ok, dict_ib);
        builder
            .ins()
            .brif(dict_ok, var_dict_addr_blk, &[], not_global_blk, &[]);

        builder.switch_to_block(var_dict_addr_blk);
        let dict_idx_ext = self.idx_to_ptr(builder, var_dict_idx);
        let stride = builder.ins().iconst(
            self.ptr_ty,
            crate::heap::DictProperties::ENTRY_STRIDE as i64,
        );
        let entry_off = builder.ins().imul(dict_idx_ext, stride);
        let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
        let dict_val_ptr = builder.ins().iadd_imm_s(
            entry_ptr,
            crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
        );
        builder
            .ins()
            .jump(var_store_blk, &[BlockArg::Value(dict_val_ptr)]);

        builder.switch_to_block(var_store_blk);
        builder
            .ins()
            .store(MemFlagsData::trusted(), val_bits, var_ptr_param, 0);
        builder.ins().jump(done_blk, &[]);
    }

    /// Writes back all promoted globals active at `self.cur_bb` to their global slot cells.
    fn flush_promoted_globals(&self, builder: &mut FunctionBuilder<'_>) {
        for pg in &self.active_promoted_globals {
            if pg.body_set.contains(&self.cur_bb) {
                let slot_ptr = builder.use_var(pg.slot_ptr_var);
                let fval = builder.use_var(pg.val_var);
                let boxed = self.box_f64(builder, fval);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), boxed, slot_ptr, 0);
            }
        }
    }

    /// Writes back any promoted globals whose loop is exited by the edge `src_bb -> dst_bb`.
    fn flush_promoted_globals_on_edge(
        &self,
        builder: &mut FunctionBuilder<'_>,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) {
        for pg in &self.active_promoted_globals {
            if pg.body_set.contains(&src_bb) && !pg.body_set.contains(&dst_bb) {
                let slot_ptr = builder.use_var(pg.slot_ptr_var);
                let fval = builder.use_var(pg.val_var);
                let boxed = self.box_f64(builder, fval);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), boxed, slot_ptr, 0);
            }
        }
    }

    /// Reloads all promoted globals active at `self.cur_bb` after a slow runtime call
    /// that may have run user JS; deopts if any promoted global is no longer a number.
    fn reload_promoted_globals(&mut self, builder: &mut FunctionBuilder<'_>, frame: u32) {
        let active: Vec<(Variable, Variable)> = self
            .active_promoted_globals
            .iter()
            .filter(|pg| pg.body_set.contains(&self.cur_bb))
            .map(|pg| (pg.slot_ptr_var, pg.val_var))
            .collect();
        if active.is_empty() {
            return;
        }
        let fail_blk = builder.create_block();
        let mut cur_ok = None;
        for (slot_ptr_var, val_var) in active {
            let slot_ptr = builder.use_var(slot_ptr_var);
            let raw_bits = builder
                .ins()
                .load(types::I64, MemFlagsData::trusted(), slot_ptr, 0);
            let is_i = self.is_int(builder, raw_bits);
            let is_f = self.is_f64(builder, raw_bits);
            let is_num = builder.ins().bor(is_i, is_f);
            let ok_blk = builder.create_block();
            builder.ins().brif(is_num, ok_blk, &[], fail_blk, &[]);
            builder.switch_to_block(ok_blk);
            let vi = builder.ins().ireduce(types::I32, raw_bits);
            let vf_i = builder.ins().fcvt_from_sint(types::F64, vi);
            let vf_f = builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), raw_bits);
            let fval = builder.ins().select(is_i, vf_i, vf_f);
            builder.def_var(val_var, fval);
            cur_ok = Some(ok_blk);
        }
        self.fill_cold_deopt_block_kind(builder, fail_blk, frame, DeoptKind::Other);
        if let Some(blk) = cur_ok {
            builder.switch_to_block(blk);
        }
    }

    /// Returns `true` if any promoted global loop is exited by the edge `src_bb -> dst_bb`.
    #[inline]
    fn edge_exits_promoted_global(&self, src_bb: BlockId, dst_bb: BlockId) -> bool {
        self.active_promoted_globals
            .iter()
            .any(|pg| pg.body_set.contains(&src_bb) && !pg.body_set.contains(&dst_bb))
    }

    /// Fast path for a promoted `globalThis.<prop> = v` write inside a promoted-global loop.
    /// Returns `None` when `name_idx` is not promoted as a `globalThis` write at `self.cur_bb`.
    fn try_emit_promoted_global_this_set(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        name_idx: u16,
        val: ValId,
        frame: u32,
    ) -> Option<bool> {
        let val_var = self
            .active_promoted_globals
            .iter()
            .find(|pg| {
                pg.name_idx == name_idx
                    && pg.is_global_this_write
                    && pg.body_set.contains(&self.cur_bb)
            })
            .map(|pg| pg.val_var)?;
        let Some((vv, vr)) = self.get_val(val) else {
            return Some(false);
        };
        if matches!(vr, Repr::F64 | Repr::I32 | Repr::U32 | Repr::Bool) {
            let fval = self.unbox_to_f64(builder, vv, vr);
            builder.def_var(val_var, fval);
        } else {
            let is_i = self.is_int(builder, vv);
            let is_f = self.is_f64(builder, vv);
            let is_num = builder.ins().bor(is_i, is_f);
            let num_blk = builder.create_block();
            let slow_blk = builder.create_block();
            builder.ins().brif(is_num, num_blk, &[], slow_blk, &[]);
            self.fill_cold_deopt_block_kind(builder, slow_blk, frame, DeoptKind::Other);
            builder.switch_to_block(num_blk);
            let vi = builder.ins().ireduce(types::I32, vv);
            let vf_i = builder.ins().fcvt_from_sint(types::F64, vi);
            let vf_f = builder.ins().bitcast(types::F64, MemFlagsData::new(), vv);
            let fval = builder.ins().select(is_i, vf_i, vf_f);
            builder.def_var(val_var, fval);
        }
        self.set_val(id, vv, vr);
        Some(true)
    }

    /// Emits preheader guards for every global in `lp.name_idxs`, resolving each global's
    /// writable data slot address and initial unboxed `f64` value into Cranelift variables.
    fn emit_promoted_global_preheader_guard(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        lp: &super::PromotedGlobalLoop,
    ) {
        // Pre-resolve any dominating receiver values before emitting IR.
        let mut dom_recvs: Vec<(ValId, Value, Repr)> = Vec::new();
        for w in &lp.global_this_writes {
            if w.recv_global_name_idx.is_none()
                && !dom_recvs.iter().any(|(v, _, _)| *v == w.obj_val)
            {
                let Some((ov, or)) = self.get_val(w.obj_val) else {
                    return;
                };
                dom_recvs.push((w.obj_val, ov, or));
            }
        }

        let fail_blk = builder.create_block();
        let mut resolved: Vec<(u16, Value, Value, bool)> = Vec::with_capacity(lp.name_idxs.len());

        // Guard `globalThis` receivers for any promoted `globalThis.<prop> = v` writes.
        if !lp.global_this_writes.is_empty() {
            let global_this = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_this_bits) as i32,
            );
            for (_val_id, ov, or) in dom_recvs {
                let ob = self.box_to_i64(builder, ov, or);
                let is_gt = builder.ins().icmp(IntCC::Equal, ob, global_this);
                let ok_blk = builder.create_block();
                builder.ins().brif(is_gt, ok_blk, &[], fail_blk, &[]);
                builder.switch_to_block(ok_blk);
            }
            for &gt_name_idx in &lp.global_this_get_name_idxs {
                let check_ics_blk = builder.create_block();
                let check_slot_blk = builder.create_block();
                let check_var_blk = builder.create_block();
                let var_arena_blk = builder.create_block();
                let var_dict_blk = builder.create_block();
                let var_dict_addr_blk = builder.create_block();
                let ready_blk = builder.create_block();
                let gt_val_ptr_param = builder.append_block_param(ready_blk, self.ptr_ty);
                let ok_blk = builder.create_block();

                let realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
                builder
                    .ins()
                    .brif(is_realm0, check_ics_blk, &[], fail_blk, &[]);

                builder.switch_to_block(check_ics_blk);
                let ics_len = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_ics_len) as i32,
                );
                let idx_c = builder.ins().iconst(self.ptr_ty, i64::from(gt_name_idx));
                let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
                let ics_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_ics_ptr) as i32,
                );
                let ics_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
                let both = builder.ins().band(in_b, ics_ok);
                builder.ins().brif(both, check_slot_blk, &[], fail_blk, &[]);

                builder.switch_to_block(check_slot_blk);
                let byte_off = builder.ins().iconst(
                    self.ptr_ty,
                    (usize::from(gt_name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
                );
                let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
                let lex_slot = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, lex_slot) as i32,
                );
                let not_lex =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, lex_slot, i64::from(u32::MAX as i32));
                builder
                    .ins()
                    .brif(not_lex, check_var_blk, &[], fail_blk, &[]);

                builder.switch_to_block(check_var_blk);
                let struct_epoch_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_struct_epoch_ptr) as i32,
                );
                let cur_struct_epoch =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
                let var_struct_epoch = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
                );
                let se_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
                let se_eq = builder
                    .ins()
                    .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
                let se_ok = builder.ins().band(se_nz, se_eq);
                builder.ins().brif(se_ok, var_arena_blk, &[], fail_blk, &[]);

                builder.switch_to_block(var_arena_blk);
                let var_cell_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
                );
                let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
                builder.ins().brif(
                    var_ptr_ok,
                    ready_blk,
                    &[BlockArg::Value(var_cell_ptr)],
                    var_dict_blk,
                    &[],
                );

                builder.switch_to_block(var_dict_blk);
                let var_dict_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_dict_idx) as i32,
                );
                let dict_idx_ok = builder.ins().icmp_imm_s(
                    IntCC::NotEqual,
                    var_dict_idx,
                    i64::from(u32::MAX as i32),
                );
                let dict_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_ptr) as i32,
                );
                let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
                let dict_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_len) as i32,
                );
                let dict_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
                let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
                let dict_ok = builder.ins().band(dict_ok, dict_ib);
                builder
                    .ins()
                    .brif(dict_ok, var_dict_addr_blk, &[], fail_blk, &[]);

                builder.switch_to_block(var_dict_addr_blk);
                let dict_idx_ext = self.idx_to_ptr(builder, var_dict_idx);
                let stride = builder.ins().iconst(
                    self.ptr_ty,
                    crate::heap::DictProperties::ENTRY_STRIDE as i64,
                );
                let entry_off = builder.ins().imul(dict_idx_ext, stride);
                let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
                let dict_val_ptr = builder.ins().iadd_imm_s(
                    entry_ptr,
                    crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
                );
                builder
                    .ins()
                    .jump(ready_blk, &[BlockArg::Value(dict_val_ptr)]);

                builder.switch_to_block(ready_blk);
                let gt_val_bits =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), gt_val_ptr_param, 0);
                let is_gt = builder.ins().icmp(IntCC::Equal, gt_val_bits, global_this);
                builder.ins().brif(is_gt, ok_blk, &[], fail_blk, &[]);
                builder.switch_to_block(ok_blk);
            }
        }

        for &name_idx in &lp.name_idxs {
            let is_gt_write = lp
                .global_this_writes
                .iter()
                .any(|w| w.prop_name_idx == name_idx);
            let check_lex_blk = builder.create_block();
            let lex_slot_blk = builder.create_block();
            let check_var_blk = builder.create_block();
            let var_arena_blk = builder.create_block();
            let var_dict_blk = builder.create_block();
            let var_dict_addr_blk = builder.create_block();
            let ready_blk = builder.create_block();
            let slot_val_ptr_param = builder.append_block_param(ready_blk, self.ptr_ty);
            let ok_blk = builder.create_block();

            let ics_len = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_len) as i32,
            );
            let idx_c = builder.ins().iconst(self.ptr_ty, i64::from(name_idx));
            let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
            builder.ins().brif(in_b, check_lex_blk, &[], fail_blk, &[]);

            builder.switch_to_block(check_lex_blk);
            let ics_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_ptr) as i32,
            );
            let ics_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
            builder.ins().brif(ics_ok, lex_slot_blk, &[], fail_blk, &[]);

            builder.switch_to_block(lex_slot_blk);
            let byte_off = builder.ins().iconst(
                self.ptr_ty,
                (usize::from(name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
            );
            let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
            let lex_slot = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                slot_ptr,
                offset_of!(GlobalIcSlot, lex_slot) as i32,
            );
            let is_lex =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
            if is_gt_write {
                // `globalThis.x = v` writes the global object property, never a lexical binding.
                builder
                    .ins()
                    .brif(is_lex, fail_blk, &[], check_var_blk, &[]);
            } else {
                let lex_probe_blk = builder.create_block();
                let lex_cell_blk = builder.create_block();
                let lex_ready_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_lex, lex_probe_blk, &[], check_var_blk, &[]);

                builder.switch_to_block(lex_probe_blk);
                let realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
                let lex_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_ptr) as i32,
                );
                let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
                let lex_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_len) as i32,
                );
                let lex_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
                let lex_ok = builder.ins().band(is_realm0, lex_ptr_ok);
                let lex_ok = builder.ins().band(lex_ok, lex_ib);
                builder.ins().brif(lex_ok, lex_cell_blk, &[], fail_blk, &[]);

                builder.switch_to_block(lex_cell_blk);
                let lex_slot_ext = self.idx_to_ptr(builder, lex_slot);
                let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
                let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
                let init_b = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, initialized) as i32,
                );
                let is_const = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, is_const) as i32,
                );
                let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, init_b, 0);
                let not_const = builder.ins().icmp_imm_s(IntCC::Equal, is_const, 0);
                let can_rw = builder.ins().band(is_init, not_const);
                builder
                    .ins()
                    .brif(can_rw, lex_ready_blk, &[], fail_blk, &[]);

                builder.switch_to_block(lex_ready_blk);
                let lex_val_ptr = builder
                    .ins()
                    .iadd_imm_s(cell_ptr, offset_of!(GlobalLexCell, value_bits) as i64);
                builder
                    .ins()
                    .jump(ready_blk, &[BlockArg::Value(lex_val_ptr)]);
            }

            builder.switch_to_block(check_var_blk);
            let var_realm = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, realm_index) as i32,
            );
            let var_realm_ok = builder.ins().icmp_imm_s(IntCC::Equal, var_realm, 0);
            let var_writable = builder.ins().load(
                types::I8,
                MemFlagsData::trusted(),
                slot_ptr,
                offset_of!(GlobalIcSlot, var_writable) as i32,
            );
            let var_writable_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_writable, 0);
            let struct_epoch_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_struct_epoch_ptr) as i32,
            );
            let cur_struct_epoch =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
            let var_struct_epoch = builder.ins().load(
                types::I64,
                MemFlagsData::trusted(),
                slot_ptr,
                offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
            );
            let se_nz = builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
            let se_eq = builder
                .ins()
                .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
            let var_ok = builder.ins().band(var_realm_ok, var_writable_ok);
            let var_ok = builder.ins().band(var_ok, se_nz);
            let var_ok = builder.ins().band(var_ok, se_eq);
            builder
                .ins()
                .brif(var_ok, var_arena_blk, &[], fail_blk, &[]);

            builder.switch_to_block(var_arena_blk);
            let var_cell_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                slot_ptr,
                offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
            );
            let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
            builder.ins().brif(
                var_ptr_ok,
                ready_blk,
                &[BlockArg::Value(var_cell_ptr)],
                var_dict_blk,
                &[],
            );

            builder.switch_to_block(var_dict_blk);
            let var_dict_idx = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                slot_ptr,
                offset_of!(GlobalIcSlot, var_dict_idx) as i32,
            );
            let dict_idx_ok =
                builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, var_dict_idx, i64::from(u32::MAX as i32));
            let dict_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_dict_entries_ptr) as i32,
            );
            let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
            let dict_len = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, global_dict_entries_len) as i32,
            );
            let dict_ib = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
            let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
            let dict_ok = builder.ins().band(dict_ok, dict_ib);
            builder
                .ins()
                .brif(dict_ok, var_dict_addr_blk, &[], fail_blk, &[]);

            builder.switch_to_block(var_dict_addr_blk);
            let dict_idx_ext = self.idx_to_ptr(builder, var_dict_idx);
            let stride = builder.ins().iconst(
                self.ptr_ty,
                crate::heap::DictProperties::ENTRY_STRIDE as i64,
            );
            let entry_off = builder.ins().imul(dict_idx_ext, stride);
            let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
            let dict_val_ptr = builder.ins().iadd_imm_s(
                entry_ptr,
                crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
            );
            builder
                .ins()
                .jump(ready_blk, &[BlockArg::Value(dict_val_ptr)]);

            builder.switch_to_block(ready_blk);
            let init_bits =
                builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), slot_val_ptr_param, 0);
            let is_i = self.is_int(builder, init_bits);
            let is_f = self.is_f64(builder, init_bits);
            let is_num = builder.ins().bor(is_i, is_f);
            builder.ins().brif(is_num, ok_blk, &[], fail_blk, &[]);

            builder.switch_to_block(ok_blk);
            let li = builder.ins().ireduce(types::I32, init_bits);
            let lf_i = builder.ins().fcvt_from_sint(types::F64, li);
            let lf_f = builder
                .ins()
                .bitcast(types::F64, MemFlagsData::new(), init_bits);
            let init_f64 = builder.ins().select(is_i, lf_i, lf_f);
            resolved.push((name_idx, slot_val_ptr_param, init_f64, is_gt_write));
        }

        let cont_blk = builder.current_block();
        self.fill_cold_deopt_block_kind(builder, fail_blk, lp.preheader_frame, DeoptKind::Other);
        if let Some(blk) = cont_blk {
            builder.switch_to_block(blk);
        }

        let body_set: HashSet<BlockId> = lp.body.iter().copied().collect();
        for (name_idx, slot_val_ptr, init_f64, is_gt_write) in resolved {
            let slot_ptr_var = builder.declare_var(self.ptr_ty);
            let val_var = builder.declare_var(types::F64);
            builder.def_var(slot_ptr_var, slot_val_ptr);
            builder.def_var(val_var, init_f64);
            self.active_promoted_globals.push(ActivePromotedGlobal {
                name_idx,
                slot_ptr_var,
                val_var,
                body_set: body_set.clone(),
                is_global_this_write: is_gt_write,
            });
        }
        for &gt_name_idx in &lp.global_this_get_name_idxs {
            self.active_promoted_global_this_gets
                .push((gt_name_idx, body_set.clone()));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_weakmap_get_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        callee: ValId,
        this_val: ValId,
        arg0: ValId,
        call_ic_idx: Option<u32>,
        frame: u32,
    ) -> bool {
        let (Some((callee_raw, callee_repr)), Some((this_raw, this_repr)), Some((a0_raw, a0_repr))) = (
            self.get_val(callee),
            self.get_val(this_val),
            self.get_val(arg0),
        ) else {
            return false;
        };
        let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
        let this_v = self.box_to_i64(builder, this_raw, this_repr);
        let arg0_v = self.box_to_i64(builder, a0_raw, a0_repr);

        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let result_param = builder.append_block_param(done_blk, types::I64);

        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, weakmap_get) as i32,
        );
        let call = builder.ins().call_indirect(
            self.ctx_val_3_sig,
            fn_ptr,
            &[self.ctx_ptr, callee_v, this_v, arg0_v],
        );
        let fast_ret = builder.inst_results(call)[0];
        let fast_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, fast_ret, TAG_EMPTY);
        builder.ins().brif(
            fast_ok,
            done_blk,
            &[BlockArg::Value(fast_ret)],
            slow_blk,
            &[],
        );

        builder.switch_to_block(slow_blk);
        self.emit_helper_call(
            builder,
            callee_v,
            this_v,
            &[arg0_v],
            call_ic_idx,
            frame,
            done_blk,
        );

        builder.switch_to_block(done_blk);
        self.set_val(id, result_param, Repr::Boxed);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_string_trim_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        callee: ValId,
        this_val: ValId,
        call_ic_idx: Option<u32>,
        frame: u32,
    ) -> bool {
        let Some((callee_raw, callee_repr)) = self.get_val(callee) else {
            return false;
        };
        let Some((this_raw, this_repr)) = self.get_val(this_val) else {
            return false;
        };
        let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
        let this_v = self.box_to_i64(builder, this_raw, this_repr);

        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let result_param = builder.append_block_param(done_blk, types::I64);

        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, string_trim) as i32,
        );
        let call = builder.ins().call_indirect(
            self.array_push_one_sig,
            fn_ptr,
            &[self.ctx_ptr, callee_v, this_v],
        );
        let fast_ret = builder.inst_results(call)[0];
        let fast_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, fast_ret, TAG_EMPTY);
        builder.ins().brif(
            fast_ok,
            done_blk,
            &[BlockArg::Value(fast_ret)],
            slow_blk,
            &[],
        );

        builder.switch_to_block(slow_blk);
        self.emit_helper_call(builder, callee_v, this_v, &[], call_ic_idx, frame, done_blk);

        builder.switch_to_block(done_blk);
        self.set_val(id, result_param, Repr::Boxed);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_array_index_of_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        callee: ValId,
        this_val: ValId,
        args: &[ValId],
        call_ic_idx: Option<u32>,
        frame: u32,
    ) -> bool {
        let Some((callee_raw, callee_repr)) = self.get_val(callee) else {
            return false;
        };
        let Some((this_raw, this_repr)) = self.get_val(this_val) else {
            return false;
        };
        let mut arg_vals = Vec::with_capacity(args.len());
        for &a in args {
            let Some((av, ar)) = self.get_val(a) else {
                return false;
            };
            arg_vals.push(self.box_to_i64(builder, av, ar));
        }
        let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
        let this_v = self.box_to_i64(builder, this_raw, this_repr);

        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let result_param = builder.append_block_param(done_blk, types::I64);

        let has_from_v = builder
            .ins()
            .iconst(types::I32, i64::from(arg_vals.len() >= 2));
        let from_v = if arg_vals.len() >= 2 {
            arg_vals[1]
        } else {
            builder.ins().iconst(types::I64, TAG_UNDEFINED)
        };
        let fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, array_index_of) as i32,
        );
        let call = builder.ins().call_indirect(
            self.array_index_of_sig,
            fn_ptr,
            &[
                self.ctx_ptr,
                callee_v,
                this_v,
                arg_vals[0],
                has_from_v,
                from_v,
            ],
        );
        let fast_ret = builder.inst_results(call)[0];
        let fast_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, fast_ret, TAG_EMPTY);
        builder.ins().brif(
            fast_ok,
            done_blk,
            &[BlockArg::Value(fast_ret)],
            slow_blk,
            &[],
        );

        builder.switch_to_block(slow_blk);
        self.emit_helper_call(
            builder,
            callee_v,
            this_v,
            &arg_vals,
            call_ic_idx,
            frame,
            done_blk,
        );

        builder.switch_to_block(done_blk);
        self.set_val(id, result_param, Repr::Boxed);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        callee: ValId,
        this_val: ValId,
        args: &[ValId],
        call_ic_idx: Option<u32>,
        expected_proto: Option<u32>,
        pc: u32,
        frame: u32,
    ) -> bool {
        if args.len() > 8 {
            let dst = self.graph.pc_dst.get(pc as usize).copied().flatten();
            let out_v = self.emit_bytecode_op_inner(builder, pc, dst, frame);
            self.set_val(id, out_v, Repr::Boxed);
            return true;
        }
        let Some((callee_raw, callee_repr)) = self.get_val(callee) else {
            return false;
        };
        let Some((this_raw, this_repr)) = self.get_val(this_val) else {
            return false;
        };
        let mut arg_vals = Vec::with_capacity(args.len());
        for &a in args {
            let Some((av, ar)) = self.get_val(a) else {
                return false;
            };
            arg_vals.push(self.box_to_i64(builder, av, ar));
        }
        let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
        let this_v = self.box_to_i64(builder, this_raw, this_repr);

        let Some(callee_pid) = expected_proto else {
            let done_blk = builder.create_block();
            let result_param = builder.append_block_param(done_blk, types::I64);
            self.emit_helper_call(
                builder,
                callee_v,
                this_v,
                &arg_vals,
                call_ic_idx,
                frame,
                done_blk,
            );
            builder.switch_to_block(done_blk);
            self.set_val(id, result_param, Repr::Boxed);
            return true;
        };

        // Pure self-global fast path: external entry already verified the global
        // binding resolves to this direct, non-bound, same-realm function. Pass
        // `TAG_EMPTY` as `this_bits` so recursive calls skip both `Op::GetGlobal`
        // and all callee header/realm/bound checks.
        if let (Some(spec), Some(self_fref)) = (self.self_global_spec, self.self_func_ref)
            && callee_pid == self.graph.proto_id
            && arg_vals.len() <= 4
        {
            let done_blk = builder.create_block();
            let result_param = builder.append_block_param(done_blk, types::I64);
            let fc_empty_blk = builder.create_block();
            builder.set_cold_block(fc_empty_blk);
            let shared_call_err_blk = builder.create_block();
            builder.set_cold_block(shared_call_err_blk);
            let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            let self_token = builder.ins().iconst(types::I64, TAG_EMPTY);
            let a0 = arg_vals.first().copied().unwrap_or(undef);
            let a1 = arg_vals.get(1).copied().unwrap_or(undef);
            let a2 = arg_vals.get(2).copied().unwrap_or(undef);
            let a3 = arg_vals.get(3).copied().unwrap_or(undef);

            if let Some(valid_var) = self.self_global_valid_var {
                let self_call_blk = builder.create_block();
                let recheck_blk = builder.create_block();
                builder.set_cold_block(recheck_blk);
                let is_valid = builder.use_var(valid_var);
                builder
                    .ins()
                    .brif(is_valid, self_call_blk, &[], recheck_blk, &[]);

                builder.switch_to_block(recheck_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, frame);
                let helpers_ptr = self.helpers_ptr_cold(builder);
                let gg_fn = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    helpers_ptr,
                    offset_of!(JitHelpers, get_global) as i32,
                );
                let ni_v = builder.ins().iconst(types::I32, i64::from(spec.name_idx));
                let allow_v = builder.ins().iconst(types::I32, 0);
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let gg_call = builder.ins().call_indirect(
                    self.get_global_3_sig,
                    gg_fn,
                    &[self.ctx_ptr, ni_v, allow_v],
                );
                let gg_val = builder.inst_results(gg_call)[0];
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                let gg_has_err = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, has_error) as i32,
                );
                let gg_is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, gg_has_err, 0);
                let recheck_call_blk = builder.create_block();
                builder
                    .ins()
                    .brif(gg_is_err, shared_call_err_blk, &[], recheck_call_blk, &[]);
                builder.switch_to_block(recheck_call_blk);
                self.emit_helper_call_with_err_blk(
                    builder,
                    gg_val,
                    this_v,
                    &arg_vals,
                    call_ic_idx,
                    frame,
                    done_blk,
                    shared_call_err_blk,
                );

                builder.switch_to_block(self_call_blk);
            }

            if self.has_fuel_limit {
                self.flush_fuel(builder);
            }
            let fc_inst = builder
                .ins()
                .call(self_fref, &[self.ctx_ptr, self_token, a0, a1, a2, a3]);
            let fc_ret = builder.inst_results(fc_inst)[0];
            if self.has_fuel_limit {
                self.reload_fuel(builder);
            }
            let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fc_ret, TAG_EMPTY);
            if let (Some(valid_var), Some(epoch_var)) =
                (self.self_global_valid_var, self.self_global_epoch_var)
            {
                let post_chk_blk = builder.create_block();
                let invalidate_blk = builder.create_block();
                builder.set_cold_block(invalidate_blk);
                builder
                    .ins()
                    .brif(is_empty, fc_empty_blk, &[], post_chk_blk, &[]);
                builder.switch_to_block(post_chk_blk);
                let ep_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_epoch_ptr) as i32,
                );
                let post_ep = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ep_ptr, 0);
                let entry_ep = builder.use_var(epoch_var);
                let ep_eq = builder.ins().icmp(IntCC::Equal, post_ep, entry_ep);
                builder.ins().brif(
                    ep_eq,
                    done_blk,
                    &[BlockArg::Value(fc_ret)],
                    invalidate_blk,
                    &[],
                );
                builder.switch_to_block(invalidate_blk);
                let zero_i8 = builder.ins().iconst(types::I8, 0);
                builder.def_var(valid_var, zero_i8);
                builder.ins().jump(done_blk, &[BlockArg::Value(fc_ret)]);
            } else {
                builder.ins().brif(
                    is_empty,
                    fc_empty_blk,
                    &[],
                    done_blk,
                    &[BlockArg::Value(fc_ret)],
                );
            }

            builder.switch_to_block(fc_empty_blk);
            let has_err = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, has_error) as i32,
            );
            let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
            let unwind_blk = builder.create_block();
            builder.set_cold_block(unwind_blk);
            builder
                .ins()
                .brif(is_err, shared_call_err_blk, &[], unwind_blk, &[]);

            builder.switch_to_block(unwind_blk);
            if !self.lazy_jit_fp {
                self.restore_jit_fp(builder);
            }
            self.emit_fast_call_depth_dec(builder);
            let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
            builder.ins().return_(&[empty_v]);

            builder.switch_to_block(shared_call_err_blk);
            self.emit_error_exit(builder, frame);

            builder.switch_to_block(done_blk);
            self.bb_dt_entry_cache = None;
            self.set_val(id, result_param, Repr::Boxed);
            return true;
        }

        let slow_blk = builder.create_block();
        builder.set_cold_block(slow_blk);
        let done_blk = builder.create_block();
        let result_param = builder.append_block_param(done_blk, types::I64);

        // 1. Guard arena_base != 0, callee is Function handle with cell_off != 0.
        let arena_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let prefix = builder.ins().ushr_imm_u(callee_v, 32);
        let is_fn = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
        let cell_off = builder.ins().ireduce(types::I32, callee_v);
        let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
        let g1_ok = builder.ins().band(arena_ok, is_fn);
        let g1_ok = builder.ins().band(g1_ok, off_nz);
        self.branch_if_false(builder, g1_ok, slow_blk);

        // 2. Guard hdr.proto_id == callee_pid, FN_FLAG_DIRECT != 0, same realm,
        //    and not a bound-this function.
        let fn_hdr = self.emit_arena_hdr(builder, cell_off);
        let actual_proto_id = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
        let proto_ok =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, actual_proto_id, i64::from(callee_pid));
        let fn_flags = builder
            .ins()
            .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
        let direct_bit = builder
            .ins()
            .band_imm_s(fn_flags, i64::from(FN_FLAG_DIRECT.bits()));
        let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
        let fn_state =
            builder
                .ins()
                .load(types::I32, MemFlagsData::trusted(), fn_hdr, FN_STATE_OFFSET);
        let fn_realm_idx = builder
            .ins()
            .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
        let ctx_realm_idx = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, realm_index) as i32,
        );
        let same_realm = builder
            .ins()
            .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
        let bound_bit = builder
            .ins()
            .band_imm_s(fn_state, i64::from(FN_STATE_BOUND_THIS));
        let not_bound = builder.ins().icmp_imm_s(IntCC::Equal, bound_bit, 0);
        let g2_ok = builder.ins().band(proto_ok, is_direct);
        let g2_ok = builder.ins().band(g2_ok, same_realm);
        let g2_ok = builder.ins().band(g2_ok, not_bound);
        self.branch_if_false(builder, g2_ok, slow_blk);

        // Fast path for self-recursive calls under `fast_call_abi`: emit a direct
        // PC-relative `call self` (patched to offset 0 in `cranelift.rs`) with zero
        // `DirectCallTarget` lookup or indirect branch.
        if let Some(self_fref) = self.self_func_ref
            && callee_pid == self.graph.proto_id
            && arg_vals.len() <= 4
        {
            let shared_call_err_blk = builder.create_block();
            builder.set_cold_block(shared_call_err_blk);
            let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            let a0 = arg_vals.first().copied().unwrap_or(undef);
            let a1 = arg_vals.get(1).copied().unwrap_or(undef);
            let a2 = arg_vals.get(2).copied().unwrap_or(undef);
            let a3 = arg_vals.get(3).copied().unwrap_or(undef);
            if self.has_fuel_limit {
                self.flush_fuel(builder);
            }
            let fc_inst = builder
                .ins()
                .call(self_fref, &[self.ctx_ptr, this_v, a0, a1, a2, a3]);
            let fc_ret = builder.inst_results(fc_inst)[0];
            if self.has_fuel_limit {
                self.reload_fuel(builder);
            }
            let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fc_ret, TAG_EMPTY);
            let fc_empty_blk = builder.create_block();
            builder.set_cold_block(fc_empty_blk);
            builder.ins().brif(
                is_empty,
                fc_empty_blk,
                &[],
                done_blk,
                &[BlockArg::Value(fc_ret)],
            );

            builder.switch_to_block(fc_empty_blk);
            let has_err = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, has_error) as i32,
            );
            let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
            builder
                .ins()
                .brif(is_err, shared_call_err_blk, &[], slow_blk, &[]);

            builder.switch_to_block(slow_blk);
            self.emit_helper_call_with_err_blk(
                builder,
                callee_v,
                this_v,
                &arg_vals,
                call_ic_idx,
                frame,
                done_blk,
                shared_call_err_blk,
            );

            builder.switch_to_block(shared_call_err_blk);
            self.emit_error_exit(builder, frame);

            builder.switch_to_block(done_blk);
            self.bb_dt_entry_cache = None;
            self.set_val(id, result_param, Repr::Boxed);
            return true;
        }

        // 3. Guard direct_targets_len > callee_pid and target.fn_ptr != 0.
        // Reuse a per-basic-block verified entry (e.g. from `Op::GetGlobal` right
        // before a self-call) when no call/helper ran in between.
        let target_ptr = if let Some((cached_pid, cached_ptr)) = self.bb_dt_entry_cache
            && cached_pid == callee_pid
        {
            cached_ptr
        } else {
            let dt_len = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, direct_targets_len) as i32,
            );
            let proto_idx_v = builder.ins().iconst(self.ptr_ty, i64::from(callee_pid));
            let dt_in_bounds = builder
                .ins()
                .icmp(IntCC::UnsignedLessThan, proto_idx_v, dt_len);
            let load_target_blk = builder.create_block();
            builder
                .ins()
                .brif(dt_in_bounds, load_target_blk, &[], slow_blk, &[]);

            builder.switch_to_block(load_target_blk);
            let dt_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, direct_targets_ptr) as i32,
            );
            let dt_stride = builder
                .ins()
                .iconst(self.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
            let dt_off = builder.ins().imul(proto_idx_v, dt_stride);
            builder.ins().iadd(dt_ptr, dt_off)
        };
        let shared_call_err_blk = builder.create_block();
        builder.set_cold_block(shared_call_err_blk);
        if arg_vals.len() <= 4 {
            let fast_fn_ptr = builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                target_ptr,
                offset_of!(DirectCallTarget, fast_fn_ptr) as i32,
            );
            let fast_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fast_fn_ptr, 0);
            let fast_call_blk = builder.create_block();
            let normal_direct_blk = builder.create_block();
            builder.set_cold_block(normal_direct_blk);
            builder
                .ins()
                .brif(fast_nz, fast_call_blk, &[], normal_direct_blk, &[]);

            builder.switch_to_block(fast_call_blk);
            let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
            let a0 = arg_vals.first().copied().unwrap_or(undef);
            let a1 = arg_vals.get(1).copied().unwrap_or(undef);
            let a2 = arg_vals.get(2).copied().unwrap_or(undef);
            let a3 = arg_vals.get(3).copied().unwrap_or(undef);
            if self.has_fuel_limit {
                self.flush_fuel(builder);
            }
            let fc_inst = builder.ins().call_indirect(
                self.fast_call_sig,
                fast_fn_ptr,
                &[self.ctx_ptr, this_v, a0, a1, a2, a3],
            );
            let fc_ret = builder.inst_results(fc_inst)[0];
            if self.has_fuel_limit {
                self.reload_fuel(builder);
            }
            let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fc_ret, TAG_EMPTY);
            let fc_empty_blk = builder.create_block();
            builder.set_cold_block(fc_empty_blk);
            builder.ins().brif(
                is_empty,
                fc_empty_blk,
                &[],
                done_blk,
                &[BlockArg::Value(fc_ret)],
            );

            builder.switch_to_block(fc_empty_blk);
            let has_err = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, has_error) as i32,
            );
            let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
            builder
                .ins()
                .brif(is_err, shared_call_err_blk, &[], slow_blk, &[]);

            builder.switch_to_block(normal_direct_blk);
        }
        let target_fn_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, fn_ptr) as i32,
        );
        let fn_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, target_fn_ptr, 0);
        let has_rest_flags = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, has_rest) as i32,
        );
        let bad_flags = builder
            .ins()
            .band_imm_s(has_rest_flags, i64::from(DT_FLAG_IS_BASELINE));
        let not_baseline = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
        let rest_bit = builder
            .ins()
            .band_imm_s(has_rest_flags, i64::from(DT_FLAG_HAS_REST));
        let is_has_rest = builder.ins().icmp_imm_s(IntCC::NotEqual, rest_bit, 0);
        let uargs_bit = builder
            .ins()
            .band_imm_s(has_rest_flags, i64::from(DT_FLAG_UNESCAPED_ARGS));
        let is_unescaped_args = builder.ins().icmp_imm_s(IntCC::NotEqual, uargs_bit, 0);
        let g3_ok = builder.ins().band(fn_ptr_nz, not_baseline);
        self.branch_if_false(builder, g3_ok, slow_blk);

        // 4. Guard frame depth, native stack limit, reg_stack_cap, argc <= reg_count,
        //    sloppy `this` acceptability, and fuel != 0.
        let frame_stack = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, frame_stack) as i32,
        );
        let jf_len_ptr = builder
            .ins()
            .iadd_imm_s(frame_stack, offset_of!(FrameStackRaw, len) as i64);
        let old_jf_len = builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::trusted(), jf_len_ptr, 0);
        let jf_cap = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, cap) as i32,
        );
        let depth_ok_len = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, old_jf_len, jf_cap);
        let stack_limit = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, native_stack_limit) as i32,
        );
        let probe_slot =
            builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                8,
                3,
            ));
        let cur_sp = builder.ins().stack_addr(self.ptr_ty, probe_slot, 0);
        let stack_ok = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, cur_sp, stack_limit);
        let target_reg_count_32 = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, reg_count) as i32,
        );
        let target_reg_count = if self.ptr_ty == types::I32 {
            target_reg_count_32
        } else {
            builder.ins().uextend(self.ptr_ty, target_reg_count_32)
        };
        let reg_top_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_top_ptr) as i32,
        );
        let caller_top = builder
            .ins()
            .load(self.ptr_ty, MemFlagsData::trusted(), reg_top_ptr, 0);
        let reg_stack_cap = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_cap) as i32,
        );
        let argc_v32 = builder.ins().iconst(types::I32, arg_vals.len() as i64);
        let argc_ptr_guard = builder.ins().iconst(self.ptr_ty, arg_vals.len() as i64);
        let zero_ptr_guard = builder.ins().iconst(self.ptr_ty, 0);
        let frame_end = builder.ins().iadd(caller_top, target_reg_count);
        let extra_args_slots =
            builder
                .ins()
                .select(is_unescaped_args, argc_ptr_guard, zero_ptr_guard);
        let new_top = builder.ins().iadd(frame_end, extra_args_slots);
        let no_wrap = builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, new_top, caller_top);
        let fits_stack = builder
            .ins()
            .icmp(IntCC::UnsignedLessThanOrEqual, new_top, reg_stack_cap);
        let target_param_count_32 = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, param_count) as i32,
        );
        let argc_fits_regs = builder.ins().icmp(
            IntCC::UnsignedGreaterThanOrEqual,
            target_reg_count_32,
            argc_v32,
        );
        let argc_fits_params = builder.ins().icmp(
            IntCC::UnsignedGreaterThanOrEqual,
            target_param_count_32,
            argc_v32,
        );
        let is_strict = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, is_strict) as i32,
        );
        let is_sloppy = builder.ins().icmp_imm_s(IntCC::Equal, is_strict, 0);
        let is_strict_b = builder.ins().bxor_imm_u(is_sloppy, 1);
        let is_null = builder.ins().icmp_imm_s(IntCC::Equal, this_v, TAG_NULL);
        let is_undef = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, this_v, TAG_UNDEFINED);
        let is_nullish = builder.ins().bor(is_null, is_undef);
        let mut this_ok = builder.ins().bor(is_strict_b, is_nullish);
        let this_prefix = builder.ins().ushr_imm_u(this_v, 32);
        for p in [
            OBJECT_HANDLE_PREFIX,
            FUNCTION_HANDLE_PREFIX,
            ARRAY_HANDLE_PREFIX,
        ] {
            let eq = builder.ins().icmp_imm_s(IntCC::Equal, this_prefix, p);
            this_ok = builder.ins().bor(this_ok, eq);
        }
        let argc_fits_both = builder.ins().band(argc_fits_regs, argc_fits_params);
        let is_varargs = builder.ins().bor(is_unescaped_args, is_has_rest);
        let argc_ok = builder.ins().bor(argc_fits_both, is_varargs);
        let g4_ok = builder.ins().band(stack_ok, no_wrap);
        let g4_ok = builder.ins().band(g4_ok, argc_ok);
        let g4_ok = builder.ins().band(g4_ok, this_ok);
        let g4_ok = if self.has_fuel_limit {
            let fuel = builder.use_var(self.fuel_var);
            let has_fuel = builder.ins().icmp_imm_s(IntCC::NotEqual, fuel, 0);
            builder.ins().band(g4_ok, has_fuel)
        } else {
            g4_ok
        };
        self.branch_if_false(builder, g4_ok, slow_blk);
        let cap_ok = builder.ins().band(depth_ok_len, fits_stack);
        let grow_blk = builder.create_block();
        builder.set_cold_block(grow_blk);
        let push_blk = builder.create_block();
        builder.ins().brif(cap_ok, push_blk, &[], grow_blk, &[]);

        builder.switch_to_block(grow_blk);
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let grow_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, grow_call_buffers) as i32,
        );
        let saved_grow_fp = self.push_lazy_jit_fp(builder);
        let grow_call = builder.ins().call_indirect(
            self.grow_call_buffers_sig,
            grow_fn,
            &[self.ctx_ptr, new_top],
        );
        let grew = builder.inst_results(grow_call)[0];
        self.pop_lazy_jit_fp(builder, saved_grow_fp);
        let grew_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, grew, 0);
        builder.ins().brif(grew_ok, push_blk, &[], slow_blk, &[]);

        // Fast path: direct native-to-native call.
        builder.switch_to_block(push_blk);
        if self.has_fuel_limit {
            let fuel = builder.use_var(self.fuel_var);
            let next_fuel = builder.ins().iadd_imm_s(fuel, -1);
            builder.def_var(self.fuel_var, next_fuel);
            self.flush_fuel(builder);
        }

        let callee_ctx = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
        let has_ctx = builder.ins().icmp_imm_s(IntCC::NotEqual, callee_ctx, 0);
        let no_context = builder
            .ins()
            .iconst(types::I32, i64::from(crate::vm::NO_CONTEXT as i32));
        let frame_context = builder.ins().select(has_ctx, callee_ctx, no_context);
        let ctx_wide = builder.ins().uextend(types::I64, callee_ctx);
        let ctx_tag = JsValue::from_handle(Handle::new(HeapKind::Context, 0)).to_bits();
        let ctx_tag_v = builder.ins().iconst(types::I64, ctx_tag as i64);
        let tagged_ctx = builder.ins().bor(ctx_wide, ctx_tag_v);
        let no_ctx_bits = builder.ins().iconst(types::I64, 0);
        let child_context_bits = builder.ins().select(has_ctx, tagged_ctx, no_ctx_bits);

        let global_this_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_this_bits) as i32,
        );
        let gt_defined = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, global_this_bits, TAG_UNDEFINED);
        let coerce_this = builder.ins().band(is_sloppy, is_nullish);
        let coerce_this = builder.ins().band(coerce_this, gt_defined);
        let effective_this = builder.ins().select(coerce_this, global_this_bits, this_v);

        let rs_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let eight = builder.ins().iconst(self.ptr_ty, 8);
        let caller_top_bytes = builder.ins().imul(caller_top, eight);
        let callee_regs_ptr = builder.ins().iadd(rs_base, caller_top_bytes);
        if !arg_vals.is_empty() {
            let copy_all_blk = builder.create_block();
            let copy_clamped_blk = builder.create_block();
            builder.set_cold_block(copy_clamped_blk);
            let copy_done_blk = builder.create_block();
            builder
                .ins()
                .brif(argc_fits_params, copy_all_blk, &[], copy_clamped_blk, &[]);

            builder.switch_to_block(copy_all_blk);
            builder.seal_block(copy_all_blk);
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, callee_regs_ptr, (i * 8) as i32);
            }
            builder.ins().jump(copy_done_blk, &[]);

            builder.switch_to_block(copy_clamped_blk);
            builder.seal_block(copy_clamped_blk);
            for (i, &av) in arg_vals.iter().enumerate() {
                let store_blk = builder.create_block();
                let in_params = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    target_param_count_32,
                    i as i64,
                );
                builder
                    .ins()
                    .brif(in_params, store_blk, &[], copy_done_blk, &[]);
                builder.switch_to_block(store_blk);
                builder.seal_block(store_blk);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, callee_regs_ptr, (i * 8) as i32);
            }
            builder.ins().jump(copy_done_blk, &[]);

            builder.switch_to_block(copy_done_blk);
            builder.seal_block(copy_done_blk);
        }
        let argc_ptr = builder.ins().iconst(self.ptr_ty, arg_vals.len() as i64);
        let one = builder.ins().iconst(self.ptr_ty, 1);
        let skip_local_bit = builder
            .ins()
            .band_imm_s(has_rest_flags, i64::from(DT_FLAG_SKIP_LOCAL_INIT));
        let skip_local_init = builder.ins().icmp_imm_s(IntCC::NotEqual, skip_local_bit, 0);
        let target_param_count = if self.ptr_ty == types::I32 {
            target_param_count_32
        } else {
            builder.ins().uextend(self.ptr_ty, target_param_count_32)
        };
        let fill_start = builder
            .ins()
            .select(argc_fits_params, argc_ptr, target_param_count);
        let fill_limit =
            builder
                .ins()
                .select(skip_local_init, target_param_count, target_reg_count);
        let need_fill = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, fill_start, fill_limit);
        let fill_body = builder.create_block();
        builder.set_cold_block(fill_body);
        let fill_done = builder.create_block();
        let fill_idx_var = builder.declare_var(self.ptr_ty);
        builder.def_var(fill_idx_var, fill_start);
        builder
            .ins()
            .brif(need_fill, fill_body, &[], fill_done, &[]);
        builder.switch_to_block(fill_body);
        let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
        let cur_fill = builder.use_var(fill_idx_var);
        let fill_off = builder.ins().imul(cur_fill, eight);
        let fill_addr = builder.ins().iadd(callee_regs_ptr, fill_off);
        builder
            .ins()
            .store(MemFlagsData::trusted(), undef_v, fill_addr, 0);
        let next_fill = builder.ins().iadd(cur_fill, one);
        builder.def_var(fill_idx_var, next_fill);
        let more_fill = builder
            .ins()
            .icmp(IntCC::UnsignedLessThan, next_fill, fill_limit);
        builder
            .ins()
            .brif(more_fill, fill_body, &[], fill_done, &[]);
        builder.switch_to_block(fill_done);

        // Populate the callee's unescaped-arguments tail (`reg_base + reg_count .. +argc`)
        // when `DT_FLAG_UNESCAPED_ARGS` is set.
        if !arg_vals.is_empty() {
            let uargs_blk = builder.create_block();
            builder.set_cold_block(uargs_blk);
            let after_uargs_blk = builder.create_block();
            builder
                .ins()
                .brif(is_unescaped_args, uargs_blk, &[], after_uargs_blk, &[]);
            builder.switch_to_block(uargs_blk);
            builder.seal_block(uargs_blk);
            let uargs_off = builder.ins().imul(target_reg_count, eight);
            let uargs_dst_ptr = builder.ins().iadd(callee_regs_ptr, uargs_off);
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, uargs_dst_ptr, (i * 8) as i32);
            }
            builder.ins().jump(after_uargs_blk, &[]);
            builder.switch_to_block(after_uargs_blk);
            builder.seal_block(after_uargs_blk);
        }

        // Push callee JitFrame.
        let jf_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, ptr) as i32,
        );
        let jf_stride = builder
            .ins()
            .iconst(self.ptr_ty, std::mem::size_of::<JitFrame>() as i64);
        let jf_off = builder.ins().imul(old_jf_len, jf_stride);
        let jf_entry = builder.ins().iadd(jf_ptr, jf_off);
        let target_proto_v32 = builder.ins().iconst(types::I32, i64::from(callee_pid));
        builder.ins().store(
            MemFlagsData::trusted(),
            target_proto_v32,
            jf_entry,
            offset_of!(JitFrame, proto_id) as i32,
        );
        let flags_v = builder
            .ins()
            .iconst(types::I16, i64::from(crate::vm::FRAME_JIT));
        builder.ins().store(
            MemFlagsData::trusted(),
            flags_v,
            jf_entry,
            offset_of!(JitFrame, flags) as i32,
        );
        let argc_v16 = builder.ins().iconst(types::I16, arg_vals.len() as i64);
        builder.ins().store(
            MemFlagsData::trusted(),
            argc_v16,
            jf_entry,
            offset_of!(JitFrame, argc) as i32,
        );
        let zero_ptr = builder.ins().iconst(self.ptr_ty, 0);
        builder.ins().store(
            MemFlagsData::trusted(),
            zero_ptr,
            jf_entry,
            offset_of!(JitFrame, ip) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_top,
            jf_entry,
            offset_of!(JitFrame, reg_base) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            target_reg_count,
            jf_entry,
            offset_of!(JitFrame, reg_count) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            effective_this,
            jf_entry,
            offset_of!(JitFrame, this_val) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            callee_v,
            jf_entry,
            offset_of!(JitFrame, callee) as i32,
        );
        let no_extras_v = builder.ins().iconst(types::I32, i64::from(u32::MAX));
        builder.ins().store(
            MemFlagsData::trusted(),
            no_extras_v,
            jf_entry,
            offset_of!(JitFrame, extras) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            frame_context,
            jf_entry,
            offset_of!(JitFrame, context) as i32,
        );
        let new_jf_len = builder.ins().iadd(old_jf_len, one);
        builder
            .ins()
            .store(MemFlagsData::trusted(), new_jf_len, jf_len_ptr, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), new_top, reg_top_ptr, 0);

        // Build rest-parameter array when `DT_FLAG_HAS_REST` is set. At this point
        // the callee frame is live on the VM stack.
        let callee_regs_ptr_var = builder.declare_var(self.ptr_ty);
        builder.def_var(callee_regs_ptr_var, callee_regs_ptr);
        let rest_blk = builder.create_block();
        builder.set_cold_block(rest_blk);
        let after_rest_blk = builder.create_block();
        builder
            .ins()
            .brif(is_has_rest, rest_blk, &[], after_rest_blk, &[]);
        builder.switch_to_block(rest_blk);
        builder.seal_block(rest_blk);
        let has_trailing =
            builder
                .ins()
                .icmp(IntCC::UnsignedGreaterThan, argc_v32, target_param_count_32);
        let diff_rest = builder.ins().isub(argc_v32, target_param_count_32);
        let zero_rest = builder.ins().iconst(types::I32, 0);
        let rest_count_32 = builder.ins().select(has_trailing, diff_rest, zero_rest);
        let param_off_bytes = builder.ins().imul(target_param_count, eight);
        let rest_src_ptr = if !arg_vals.is_empty() {
            let rest_slot =
                builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                    cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                    (arg_vals.len() * 8) as u32,
                    3,
                ));
            let rest_slot_ptr = builder.ins().stack_addr(self.ptr_ty, rest_slot, 0);
            for (i, &av) in arg_vals.iter().enumerate() {
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), av, rest_slot_ptr, (i * 8) as i32);
            }
            builder.ins().iadd(rest_slot_ptr, param_off_bytes)
        } else {
            builder.ins().iconst(self.ptr_ty, 0)
        };
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let rest_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, alloc_rest_array) as i32,
        );
        let rest_inst = builder.ins().call_indirect(
            self.new_array_sig,
            rest_fn,
            &[self.ctx_ptr, rest_src_ptr, rest_count_32],
        );
        let rest_arr_val = builder.inst_results(rest_inst)[0];
        let post_rest_rs_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let post_rest_callee_regs = builder.ins().iadd(post_rest_rs_base, caller_top_bytes);
        builder.def_var(callee_regs_ptr_var, post_rest_callee_regs);
        let rest_failed = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, rest_arr_val, TAG_EMPTY);
        let rest_err_blk = builder.create_block();
        builder.set_cold_block(rest_err_blk);
        let rest_ok_blk = builder.create_block();
        builder
            .ins()
            .brif(rest_failed, rest_err_blk, &[], rest_ok_blk, &[]);
        builder.switch_to_block(rest_err_blk);
        builder.seal_block(rest_err_blk);
        builder
            .ins()
            .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
        let rest_has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let rest_is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, rest_has_err, 0);
        builder
            .ins()
            .brif(rest_is_err, shared_call_err_blk, &[], slow_blk, &[]);
        builder.switch_to_block(rest_ok_blk);
        builder.seal_block(rest_ok_blk);
        let rest_dst_addr = builder.ins().iadd(post_rest_callee_regs, param_off_bytes);
        builder
            .ins()
            .store(MemFlagsData::trusted(), rest_arr_val, rest_dst_addr, 0);
        builder.ins().jump(after_rest_blk, &[]);
        builder.switch_to_block(after_rest_blk);
        builder.seal_block(after_rest_blk);
        let final_callee_regs_ptr = builder.use_var(callee_regs_ptr_var);

        // Save caller dynamic fields before swapping JitContext.
        // `proto_id` and `reg_count` are compile-time constants except standalone unit-test
        // compilations (`u32::MAX`) and `fast_call_abi` frames (where `ctx` still holds the
        // enclosing non-fast-call caller's `proto_id` and `reg_count`).
        let saved_caller_proto_id = if self.graph.proto_id == u32::MAX || self.fast_call_abi {
            Some(builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, proto_id) as i32,
            ))
        } else {
            None
        };
        let saved_caller_reg_count = if self.graph.proto_id == u32::MAX || self.fast_call_abi {
            Some(builder.ins().load(
                self.ptr_ty,
                MemFlagsData::trusted(),
                self.ctx_ptr,
                offset_of!(JitContext, reg_count) as i32,
            ))
        } else {
            None
        };
        let caller_frame_idx = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, frame_idx) as i32,
        );
        let caller_context_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, context_bits) as i32,
        );
        let caller_this_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, this_bits) as i32,
        );
        let caller_reg_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_base) as i32,
        );
        let caller_cur_args_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, cur_args_base) as i32,
        );
        let caller_cur_argc = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, cur_argc) as i32,
        );
        let child_cur_args_base =
            builder
                .ins()
                .select(is_unescaped_args, frame_end, caller_cur_args_base);
        let child_cur_argc = builder
            .ins()
            .select(is_unescaped_args, argc_v32, caller_cur_argc);
        let caller_gics_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_ptr) as i32,
        );
        let caller_gics_len = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_len) as i32,
        );

        let shadow_frame_idx = builder.ins().iconst(self.ptr_ty, -1i64);
        let target_gics_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, global_ics_ptr) as i32,
        );
        let target_gics_len = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, global_ics_len) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            target_proto_v32,
            self.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            target_reg_count,
            self.ctx_ptr,
            offset_of!(JitContext, reg_count) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            shadow_frame_idx,
            self.ctx_ptr,
            offset_of!(JitContext, frame_idx) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            child_context_bits,
            self.ctx_ptr,
            offset_of!(JitContext, context_bits) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            child_cur_args_base,
            self.ctx_ptr,
            offset_of!(JitContext, cur_args_base) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            child_cur_argc,
            self.ctx_ptr,
            offset_of!(JitContext, cur_argc) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            effective_this,
            self.ctx_ptr,
            offset_of!(JitContext, this_bits) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            caller_top,
            self.ctx_ptr,
            offset_of!(JitContext, reg_base) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            final_callee_regs_ptr,
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            target_gics_ptr,
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_ptr) as i32,
        );
        builder.ins().store(
            MemFlagsData::trusted(),
            target_gics_len,
            self.ctx_ptr,
            offset_of!(JitContext, global_ics_len) as i32,
        );

        // Count direct calls on the already-hot `DirectCallTarget` cache line only
        // when `run_limit != u32::MAX` (avoids dirtying the cache line for Tier-2 targets).
        let run_limit = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, run_limit) as i32,
        );
        let runs_enabled =
            builder
                .ins()
                .icmp_imm_s(IntCC::NotEqual, run_limit, i64::from(u32::MAX as i32));
        let count_runs_blk = builder.create_block();
        builder.set_cold_block(count_runs_blk);
        let report_hot_blk = builder.create_block();
        builder.set_cold_block(report_hot_blk);
        let after_runs_blk = builder.create_block();
        builder
            .ins()
            .brif(runs_enabled, count_runs_blk, &[], after_runs_blk, &[]);
        builder.switch_to_block(count_runs_blk);
        builder.seal_block(count_runs_blk);
        let prev_runs = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            target_ptr,
            offset_of!(DirectCallTarget, runs) as i32,
        );
        let next_runs = builder.ins().iadd_imm_s(prev_runs, 1);
        builder.ins().store(
            MemFlagsData::trusted(),
            next_runs,
            target_ptr,
            offset_of!(DirectCallTarget, runs) as i32,
        );
        let hit_run_limit = builder.ins().icmp(IntCC::Equal, next_runs, run_limit);
        builder
            .ins()
            .brif(hit_run_limit, report_hot_blk, &[], after_runs_blk, &[]);
        builder.switch_to_block(report_hot_blk);
        builder.seal_block(report_hot_blk);
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let report_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, report_direct_call_hot) as i32,
        );
        let saved_report_fp = self.push_lazy_jit_fp(builder);
        builder.ins().call_indirect(
            self.barrier_cell_sig,
            report_fn,
            &[self.ctx_ptr, target_proto_v32],
        );
        self.pop_lazy_jit_fp(builder, saved_report_fp);
        builder.ins().jump(after_runs_blk, &[]);
        builder.switch_to_block(after_runs_blk);
        builder.seal_block(after_runs_blk);

        let saved_direct_fp = self.push_lazy_jit_fp(builder);
        let call_inst =
            builder
                .ins()
                .call_indirect(self.direct_fn_sig, target_fn_ptr, &[self.ctx_ptr]);
        let status = builder.inst_results(call_inst)[0];
        self.pop_lazy_jit_fp(builder, saved_direct_fp);

        let emit_restore = |b: &mut FunctionBuilder<'_>| {
            let caller_proto_id = saved_caller_proto_id
                .unwrap_or_else(|| b.ins().iconst(types::I32, i64::from(self.graph.proto_id)));
            let caller_reg_count = saved_caller_reg_count
                .unwrap_or_else(|| b.ins().iconst(self.ptr_ty, i64::from(self.graph.reg_count)));
            b.ins().store(
                MemFlagsData::trusted(),
                caller_proto_id,
                self.ctx_ptr,
                offset_of!(JitContext, proto_id) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_reg_count,
                self.ctx_ptr,
                offset_of!(JitContext, reg_count) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_frame_idx,
                self.ctx_ptr,
                offset_of!(JitContext, frame_idx) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_context_bits,
                self.ctx_ptr,
                offset_of!(JitContext, context_bits) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_this_bits,
                self.ctx_ptr,
                offset_of!(JitContext, this_bits) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_reg_base,
                self.ctx_ptr,
                offset_of!(JitContext, reg_base) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_cur_args_base,
                self.ctx_ptr,
                offset_of!(JitContext, cur_args_base) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_cur_argc,
                self.ctx_ptr,
                offset_of!(JitContext, cur_argc) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_gics_ptr,
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_ptr) as i32,
            );
            b.ins().store(
                MemFlagsData::trusted(),
                caller_gics_len,
                self.ctx_ptr,
                offset_of!(JitContext, global_ics_len) as i32,
            );
        };

        let is_ok = builder
            .ins()
            .icmp_imm_s(IntCC::Equal, status, i64::from(JIT_STATUS_OK_INT));
        let ok_blk = builder.create_block();
        let capture_child_blk = builder.create_block();
        builder.set_cold_block(capture_child_blk);
        let after_restore_blk = builder.create_block();
        let raw_ret_param = builder.append_block_param(after_restore_blk, types::I64);
        builder
            .ins()
            .brif(is_ok, ok_blk, &[], capture_child_blk, &[]);

        builder.switch_to_block(ok_blk);
        emit_restore(builder);
        let ok_jf_ptr = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            frame_stack,
            offset_of!(FrameStackRaw, ptr) as i32,
        );
        let ok_jf_entry = builder.ins().iadd(ok_jf_ptr, jf_off);
        let ok_extras = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            ok_jf_entry,
            offset_of!(JitFrame, extras) as i32,
        );
        let no_extras =
            builder
                .ins()
                .icmp_imm_s(IntCC::Equal, ok_extras, i64::from(u32::MAX as i32));
        let release_extras_blk = builder.create_block();
        builder.set_cold_block(release_extras_blk);
        let after_release_blk = builder.create_block();
        builder
            .ins()
            .brif(no_extras, after_release_blk, &[], release_extras_blk, &[]);
        builder.switch_to_block(release_extras_blk);
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let rel_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, release_frame_extras) as i32,
        );
        builder.ins().call_indirect(
            self.release_frame_extras_sig,
            rel_fn,
            &[self.ctx_ptr, old_jf_len],
        );
        builder.ins().jump(after_release_blk, &[]);
        builder.switch_to_block(after_release_blk);
        builder
            .ins()
            .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
        let new_rs_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let p_reg_off = builder.ins().imul(caller_reg_base, eight);
        let p_regs_ptr = builder.ins().iadd(new_rs_base, p_reg_off);
        builder.ins().store(
            MemFlagsData::trusted(),
            p_regs_ptr,
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let out_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, out_bits) as i32,
        );
        builder
            .ins()
            .jump(after_restore_blk, &[BlockArg::Value(out_bits)]);

        // Cold path: capture child identity BEFORE restoring caller fields.
        builder.switch_to_block(capture_child_blk);
        let child_proto_id = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, proto_id) as i32,
        );
        let child_reg_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_base) as i32,
        );
        let child_reg_count = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_count) as i32,
        );
        let child_this_bits = builder.ins().load(
            types::I64,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, this_bits) as i32,
        );
        emit_restore(builder);
        let pre_rs_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let pre_reg_off = builder.ins().imul(caller_reg_base, eight);
        let pre_regs_ptr = builder.ins().iadd(pre_rs_base, pre_reg_off);
        builder.ins().store(
            MemFlagsData::trusted(),
            pre_regs_ptr,
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        self.emit_frame_flush(builder, frame);
        if let Some(fs) = self.graph.frames.get(frame as usize) {
            let caller_pc_v = builder.ins().iconst(types::I32, i64::from(fs.pc));
            builder.ins().store(
                MemFlagsData::trusted(),
                caller_pc_v,
                self.ctx_ptr,
                offset_of!(JitContext, caller_call_pc) as i32,
            );
        }
        let helpers_ptr = self.helpers_ptr_cold(builder);
        let resume_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            helpers_ptr,
            offset_of!(JitHelpers, resume_child_in_place) as i32,
        );
        let saved_resume_fp = self.push_lazy_jit_fp(builder);
        let resume_inst = builder.ins().call_indirect(
            self.resume_child_in_place_sig,
            resume_fn,
            &[
                self.ctx_ptr,
                status,
                child_proto_id,
                child_reg_base,
                child_reg_count,
                child_this_bits,
            ],
        );
        let resume_ret = builder.inst_results(resume_inst)[0];
        self.pop_lazy_jit_fp(builder, saved_resume_fp);
        builder
            .ins()
            .store(MemFlagsData::trusted(), old_jf_len, jf_len_ptr, 0);
        builder
            .ins()
            .store(MemFlagsData::trusted(), caller_top, reg_top_ptr, 0);
        let err_rs_base = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, reg_stack_base_ptr) as i32,
        );
        let err_reg_off = builder.ins().imul(caller_reg_base, eight);
        let err_regs_ptr = builder.ins().iadd(err_rs_base, err_reg_off);
        builder.ins().store(
            MemFlagsData::trusted(),
            err_regs_ptr,
            self.ctx_ptr,
            offset_of!(JitContext, regs_ptr) as i32,
        );
        let has_err = builder.ins().load(
            types::I32,
            MemFlagsData::trusted(),
            self.ctx_ptr,
            offset_of!(JitContext, has_error) as i32,
        );
        let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
        let ret_err_blk = builder.create_block();
        builder.set_cold_block(ret_err_blk);
        let no_err_blk = builder.create_block();
        builder.set_cold_block(no_err_blk);
        builder
            .ins()
            .brif(is_err, ret_err_blk, &[], no_err_blk, &[]);
        builder.switch_to_block(ret_err_blk);
        self.emit_frame_flush(builder, frame);
        if self.has_fuel_limit {
            self.flush_fuel(builder);
        }
        let (err_site_idx, err_resume_pc) = self.record_deopt_site(frame, DeoptKind::Other);
        let err_pc_v = builder.ins().iconst(types::I32, i64::from(err_resume_pc));
        builder.ins().store(
            MemFlagsData::trusted(),
            err_pc_v,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc) as i32,
        );
        let err_site_v = builder.ins().iconst(types::I32, i64::from(err_site_idx));
        builder.ins().store(
            MemFlagsData::trusted(),
            err_site_v,
            self.ctx_ptr,
            offset_of!(JitContext, deopt_site_id) as i32,
        );
        let one_exact = builder.ins().iconst(types::I32, 1);
        builder.ins().store(
            MemFlagsData::trusted(),
            one_exact,
            self.ctx_ptr,
            offset_of!(JitContext, resume_pc_is_next) as i32,
        );
        self.restore_jit_fp(builder);
        let err_status = builder
            .ins()
            .iconst(types::I32, i64::from(JIT_STATUS_ERROR));
        builder.ins().return_(&[err_status]);
        builder.switch_to_block(no_err_blk);
        builder
            .ins()
            .jump(after_restore_blk, &[BlockArg::Value(resume_ret)]);

        builder.switch_to_block(after_restore_blk);
        if self.has_fuel_limit {
            self.reload_fuel(builder);
        }
        builder
            .ins()
            .jump(done_blk, &[BlockArg::Value(raw_ret_param)]);

        // Cold fallback: call `JitHelpers::call` directly (avoids `exec_single_op`).
        builder.switch_to_block(slow_blk);
        self.emit_helper_call_with_err_blk(
            builder,
            callee_v,
            this_v,
            &arg_vals,
            call_ic_idx,
            frame,
            done_blk,
            shared_call_err_blk,
        );

        builder.switch_to_block(shared_call_err_blk);
        self.emit_error_exit(builder, frame);

        builder.switch_to_block(done_blk);
        self.bb_dt_entry_cache = None;
        self.set_val(id, result_param, Repr::Boxed);
        true
    }

    fn set_inst_srcloc(&mut self, builder: &mut FunctionBuilder<'_>, inst_pc: u32, op: &Op) {
        let (outer_pc, chain_id) = if let Some(fi) = super::op_frame(op)
            && let Some(fs) = self.graph.frames.get(fi as usize)
            && fs.caller.is_some()
        {
            let mut chain: Vec<(u32, u32)> = Vec::new();
            let mut cur = Some(fs);
            while let Some(f) = cur {
                chain.push((f.proto_id, f.pc));
                cur = f.caller.as_deref();
            }
            let outer_pc = chain.pop().map_or(inst_pc, |(_, pc)| pc);
            let cid = if chain.is_empty() {
                u32::MAX
            } else {
                let key = chain.into_boxed_slice();
                if let Some(&existing) = self.inline_chain_cache.get(&key) {
                    existing
                } else {
                    let next = u32::try_from(self.srclocs.inline_chains.len()).unwrap_or(u32::MAX);
                    if next != u32::MAX {
                        self.inline_chain_cache.insert(key.clone(), next);
                        self.srclocs.inline_chains.push(key);
                    }
                    next
                }
            };
            (outer_pc, cid)
        } else {
            (inst_pc, u32::MAX)
        };
        let tag = if let Some(&t) = self.srcloc_cache.get(&(outer_pc, chain_id)) {
            t
        } else if let Ok(idx) = u32::try_from(self.srclocs.entries.len())
            && let Some(t) = idx.checked_add(1)
        {
            self.srclocs.entries.push((outer_pc, chain_id));
            self.srcloc_cache.insert((outer_pc, chain_id), t);
            t
        } else {
            0
        };
        builder.set_srcloc(cranelift_codegen::ir::SourceLoc::new(tag));
    }

    fn lower_inst(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        op: &Op,
        result_repr: Repr,
        inst_pc: u32,
    ) -> bool {
        self.current_check_pc = inst_pc;
        self.set_inst_srcloc(builder, inst_pc, op);
        let ok = self.lower_inst_inner(builder, id, op, result_repr, inst_pc);
        builder.set_srcloc(cranelift_codegen::ir::SourceLoc::default());
        ok
    }

    fn lower_inst_inner(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        id: ValId,
        op: &Op,
        result_repr: Repr,
        inst_pc: u32,
    ) -> bool {
        match op {
            Op::ConstI32(v) => {
                let cv = builder.ins().iconst(types::I32, i64::from(*v));
                self.set_val(id, cv, Repr::I32);
            }
            Op::ConstF64(v) => {
                let cv = builder.ins().f64const(*v);
                self.set_val(id, cv, Repr::F64);
            }
            Op::ConstBool(v) => {
                let cv = builder.ins().iconst(types::I8, i64::from(*v));
                self.set_val(id, cv, Repr::Bool);
            }
            Op::ConstUndef => {
                let cv = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::ConstNull => {
                let cv = builder.ins().iconst(types::I64, TAG_NULL);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::ConstBoxed(bits) => {
                let cv = builder.ins().iconst(types::I64, *bits as i64);
                self.set_val(id, cv, Repr::Boxed);
            }
            Op::Param(reg) => {
                let v = if self.fast_call_abi {
                    self.fast_call_params
                        .get(*reg as usize)
                        .copied()
                        .flatten()
                        .unwrap_or_else(|| builder.ins().iconst(types::I64, TAG_UNDEFINED))
                } else {
                    builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        self.regs_ptr,
                        (*reg as i32) * 8,
                    )
                };
                self.set_val(id, v, Repr::Boxed);
            }
            Op::LoadReg { reg } => {
                let v = if self.fast_call_abi {
                    self.fast_call_params
                        .get(*reg as usize)
                        .copied()
                        .flatten()
                        .unwrap_or_else(|| builder.ins().iconst(types::I64, TAG_UNDEFINED))
                } else {
                    let regs_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, regs_ptr) as i32,
                    );
                    builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        regs_ptr,
                        (*reg as i32) * 8,
                    )
                };
                self.set_val(id, v, Repr::Boxed);
            }
            Op::BytecodeOp { pc, dst, frame } => {
                self.emit_bytecode_op(builder, id, *pc, *dst, *frame, Repr::Boxed);
            }
            Op::ColdThrow { pc, frame } => {
                let throw_blk = builder.create_block();
                builder.set_cold_block(throw_blk);
                builder.ins().jump(throw_blk, &[]);
                builder.switch_to_block(throw_blk);
                if self.fast_call_abi {
                    self.emit_fast_call_cold_exit(
                        builder,
                        *frame,
                        DeoptKind::Other,
                        JIT_STATUS_BAILOUT,
                    );
                    // The exit returned; anything after the throw is unreachable.
                    let dead_blk = builder.create_block();
                    builder.set_cold_block(dead_blk);
                    builder.switch_to_block(dead_blk);
                    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    self.set_val(id, undef, Repr::Boxed);
                } else {
                    let out_v = self.emit_bytecode_op_inner(builder, *pc, None, *frame);
                    self.set_val(id, out_v, Repr::Boxed);
                }
            }
            Op::NewObject { frame } => {
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                if let Some(class) = SizeClass::for_words(OBJ_CELL_WORDS) {
                    let words = class.words();
                    let bytes = i64::from(words) * 8;
                    let flags = MemFlagsData::trusted();
                    let base = offset_of!(JitContext, alloc);
                    let ptr_ty = self.ptr_ty;

                    let cursors = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, cursors)) as i32,
                    );
                    let enabled = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
                    let ready_blk = builder.create_block();
                    builder.ins().brif(enabled, ready_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(ready_blk);

                    let window_off = i32::from(class.index()) * 8;
                    let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
                    let end = builder
                        .ins()
                        .load(types::I32, flags, cursors, window_off + 4);
                    let room = builder.ins().isub(end, cursor);
                    let room_ok = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThanOrEqual,
                        room,
                        i64::from(words),
                    );

                    let allocated_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, allocated_since_gc)) as i32,
                    );
                    let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
                    let nursery = builder.ins().load(
                        types::I64,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, nursery_budget)) as i32,
                    );
                    let nursery_ok =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThan, allocated, nursery);

                    let live_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, live_bytes)) as i32,
                    );
                    let live = builder.ins().load(types::I64, flags, live_ptr, 0);
                    let side_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, side_bytes)) as i32,
                    );
                    let side = builder.ins().load(types::I64, flags, side_ptr, 0);
                    let trigger_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, next_full_trigger)) as i32,
                    );
                    let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
                    let total = builder.ins().iadd(live, side);
                    let total = builder.ins().iadd_imm_s(total, bytes);
                    let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

                    let proto = builder.ins().load(
                        types::I64,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, object_proto)) as i32,
                    );
                    let proto_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto, 0);
                    let stress_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, gc_stress)) as i32,
                    );
                    let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
                    let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

                    let ok = builder.ins().band(room_ok, nursery_ok);
                    let ok = builder.ins().band(ok, budget_ok);
                    let ok = builder.ins().band(ok, proto_ok);
                    let ok = builder.ins().band(ok, stress_off);
                    let fast_blk = builder.create_block();
                    builder.ins().brif(ok, fast_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(fast_blk);

                    let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
                    builder.ins().store(flags, next, cursors, window_off);
                    let live_next = builder.ins().iadd_imm_s(live, bytes);
                    builder.ins().store(flags, live_next, live_ptr, 0);
                    let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
                    builder.ins().store(flags, allocated_next, allocated_ptr, 0);

                    let cell = builder.ins().uextend(types::I64, cursor);
                    let byte_off = builder.ins().ishl_imm_s(cell, 3);
                    let hdr = builder.ins().iadd(self.arena_base, byte_off);
                    let word0 = encode_word0(
                        crate::shape::ShapeId::ROOT.0,
                        HeapKind::Object as u8,
                        CellState::New,
                        class.index(),
                        CellFlags::EXTENSIBLE,
                    );
                    let word0 = builder.ins().iconst(types::I64, word0 as i64);
                    builder.ins().store(flags, word0, hdr, 0);
                    // Word 1 holds the proto in the low half and no out-of-line storage.
                    builder.ins().store(flags, proto, hdr, 8);
                    let zero = builder.ins().iconst(types::I64, 0);
                    for i in 0..(words as usize - 2) {
                        builder.ins().store(flags, zero, hdr, (16 + i * 8) as i32);
                    }

                    let tag = builder
                        .ins()
                        .iconst(types::I64, ((OBJECT_HANDLE_PREFIX as u64) << 32) as i64);
                    let fast_val = builder.ins().bor(tag, cell);
                    builder.ins().jump(done_blk, &[BlockArg::Value(fast_val)]);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                }

                builder.switch_to_block(slow_blk);
                if self.has_fuel_limit {
                    self.flush_fuel(builder);
                }
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, new_object) as i32,
                );
                let call =
                    builder
                        .ins()
                        .call_indirect(self.new_object_sig, fn_ptr, &[self.ctx_ptr]);
                let ret = builder.inst_results(call)[0];
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(ret)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::NewObjectWithShape {
                final_shape,
                fields,
                frame,
            } => {
                let mut boxed_fields = Vec::with_capacity(fields.len());
                for &(slot, fv) in fields.iter() {
                    let Some((v, r)) = self.get_val(fv) else {
                        return false;
                    };
                    boxed_fields.push((slot, self.box_to_i64(builder, v, r)));
                }

                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let slow_init_blk = builder.create_block();
                builder.set_cold_block(slow_init_blk);
                let slow_ret_param = builder.append_block_param(slow_init_blk, types::I64);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let flags = MemFlagsData::trusted();
                let slot_len_off = (OBJ_SLOT_LEN_OFFSET * 8) as i32;

                if let Some(class) = SizeClass::for_words(OBJ_CELL_WORDS) {
                    let words = class.words();
                    let bytes = i64::from(words) * 8;
                    let base = offset_of!(JitContext, alloc);
                    let ptr_ty = self.ptr_ty;

                    let cursors = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, cursors)) as i32,
                    );
                    let enabled = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
                    let ready_blk = builder.create_block();
                    builder.ins().brif(enabled, ready_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(ready_blk);

                    let window_off = i32::from(class.index()) * 8;
                    let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
                    let end = builder
                        .ins()
                        .load(types::I32, flags, cursors, window_off + 4);
                    let room = builder.ins().isub(end, cursor);
                    let room_ok = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThanOrEqual,
                        room,
                        i64::from(words),
                    );

                    let allocated_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, allocated_since_gc)) as i32,
                    );
                    let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
                    let nursery = builder.ins().load(
                        types::I64,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, nursery_budget)) as i32,
                    );
                    let nursery_ok =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThan, allocated, nursery);

                    let live_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, live_bytes)) as i32,
                    );
                    let live = builder.ins().load(types::I64, flags, live_ptr, 0);
                    let side_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, side_bytes)) as i32,
                    );
                    let side = builder.ins().load(types::I64, flags, side_ptr, 0);
                    let trigger_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, next_full_trigger)) as i32,
                    );
                    let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
                    let total = builder.ins().iadd(live, side);
                    let total = builder.ins().iadd_imm_s(total, bytes);
                    let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

                    let proto = builder.ins().load(
                        types::I64,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, object_proto)) as i32,
                    );
                    let proto_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto, 0);
                    let stress_ptr = builder.ins().load(
                        ptr_ty,
                        flags,
                        self.ctx_ptr,
                        (base + offset_of!(JitAllocState, gc_stress)) as i32,
                    );
                    let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
                    let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

                    let ok = builder.ins().band(room_ok, nursery_ok);
                    let ok = builder.ins().band(ok, budget_ok);
                    let ok = builder.ins().band(ok, proto_ok);
                    let ok = builder.ins().band(ok, stress_off);
                    let fast_blk = builder.create_block();
                    builder.ins().brif(ok, fast_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(fast_blk);

                    let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
                    builder.ins().store(flags, next, cursors, window_off);
                    let live_next = builder.ins().iadd_imm_s(live, bytes);
                    builder.ins().store(flags, live_next, live_ptr, 0);
                    let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
                    builder.ins().store(flags, allocated_next, allocated_ptr, 0);

                    let cell = builder.ins().uextend(types::I64, cursor);
                    let byte_off = builder.ins().ishl_imm_s(cell, 3);
                    let hdr = builder.ins().iadd(self.arena_base, byte_off);
                    let word0 = encode_word0(
                        *final_shape,
                        HeapKind::Object as u8,
                        CellState::New,
                        class.index(),
                        CellFlags::EXTENSIBLE,
                    );
                    let word0 = builder.ins().iconst(types::I64, word0 as i64);
                    builder.ins().store(flags, word0, hdr, 0);
                    builder.ins().store(flags, proto, hdr, 8);
                    let zero = builder.ins().iconst(types::I64, 0);
                    let slot_len_word = (OBJ_SLOT_LEN_OFFSET - 2) as usize;
                    for i in 0..(words as usize - 2) {
                        if i == slot_len_word
                            || boxed_fields.iter().any(|&(slot, _)| slot as usize == i)
                        {
                            continue;
                        }
                        builder.ins().store(flags, zero, hdr, (16 + i * 8) as i32);
                    }
                    let slot_len_v = builder.ins().iconst(types::I64, boxed_fields.len() as i64);
                    builder.ins().store(flags, slot_len_v, hdr, slot_len_off);
                    for &(slot, val_v) in &boxed_fields {
                        builder
                            .ins()
                            .store(flags, val_v, hdr, (16 + slot as usize * 8) as i32);
                    }

                    let tag = builder
                        .ins()
                        .iconst(types::I64, ((OBJECT_HANDLE_PREFIX as u64) << 32) as i64);
                    let fast_val = builder.ins().bor(tag, cell);
                    builder.ins().jump(done_blk, &[BlockArg::Value(fast_val)]);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                }

                builder.switch_to_block(slow_blk);
                if self.has_fuel_limit {
                    self.flush_fuel(builder);
                }
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, new_object) as i32,
                );
                let call =
                    builder
                        .ins()
                        .call_indirect(self.new_object_sig, fn_ptr, &[self.ctx_ptr]);
                let ret = builder.inst_results(call)[0];
                self.emit_check_helper_error_to(
                    builder,
                    *frame,
                    slow_init_blk,
                    &[BlockArg::Value(ret)],
                );

                builder.switch_to_block(slow_init_blk);
                let cell = builder.ins().ireduce(types::I32, slow_ret_param);
                let hdr = self.emit_arena_hdr(builder, cell);
                let shape_v = builder.ins().iconst(types::I32, *final_shape as i64);
                builder.ins().store(flags, shape_v, hdr, 0);
                let slot_len_v = builder.ins().iconst(types::I64, boxed_fields.len() as i64);
                builder.ins().store(flags, slot_len_v, hdr, slot_len_off);
                for &(slot, val_v) in &boxed_fields {
                    builder
                        .ins()
                        .store(flags, val_v, hdr, (16 + slot as usize * 8) as i32);
                }
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(slow_ret_param)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::NewArray { elems, frame } => {
                let count = elems.len();
                let mut boxed_elems = Vec::with_capacity(count);
                for &ev in elems {
                    let Some((v, r)) = self.get_val(ev) else {
                        return false;
                    };
                    boxed_elems.push(self.box_to_i64(builder, v, r));
                }

                if count <= INLINE_ARRAY_CAP {
                    let slow_blk = builder.create_block();
                    builder.set_cold_block(slow_blk);
                    let done_blk = builder.create_block();
                    let out_param = builder.append_block_param(done_blk, types::I64);

                    if let Some(class) = SizeClass::for_words(inline_array_cell_words(count as u32))
                    {
                        let words = class.words();
                        let bytes = i64::from(words) * 8;
                        let flags = MemFlagsData::trusted();
                        let base = offset_of!(JitContext, alloc);
                        let ptr_ty = self.ptr_ty;

                        let cursors = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, cursors)) as i32,
                        );
                        let cursors_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cursors, 0);
                        let realm_idx = builder.ins().load(
                            types::I32,
                            flags,
                            self.ctx_ptr,
                            offset_of!(JitContext, realm_index) as i32,
                        );
                        let is_root_realm = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
                        let enabled = builder.ins().band(cursors_ok, is_root_realm);
                        let ready_blk = builder.create_block();
                        builder.ins().brif(enabled, ready_blk, &[], slow_blk, &[]);
                        builder.switch_to_block(ready_blk);

                        let window_off = i32::from(class.index()) * 8;
                        let cursor = builder.ins().load(types::I32, flags, cursors, window_off);
                        let end = builder
                            .ins()
                            .load(types::I32, flags, cursors, window_off + 4);
                        let room = builder.ins().isub(end, cursor);
                        let room_ok = builder.ins().icmp_imm_s(
                            IntCC::UnsignedGreaterThanOrEqual,
                            room,
                            i64::from(words),
                        );

                        let allocated_ptr = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, allocated_since_gc)) as i32,
                        );
                        let allocated = builder.ins().load(types::I64, flags, allocated_ptr, 0);
                        let nursery = builder.ins().load(
                            types::I64,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, nursery_budget)) as i32,
                        );
                        let nursery_ok =
                            builder
                                .ins()
                                .icmp(IntCC::UnsignedLessThan, allocated, nursery);

                        let live_ptr = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, live_bytes)) as i32,
                        );
                        let live = builder.ins().load(types::I64, flags, live_ptr, 0);
                        let side_ptr = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, side_bytes)) as i32,
                        );
                        let side = builder.ins().load(types::I64, flags, side_ptr, 0);
                        let trigger_ptr = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, next_full_trigger)) as i32,
                        );
                        let trigger = builder.ins().load(types::I64, flags, trigger_ptr, 0);
                        let total = builder.ins().iadd(live, side);
                        let total = builder.ins().iadd_imm_s(total, bytes);
                        let budget_ok = builder.ins().icmp(IntCC::UnsignedLessThan, total, trigger);

                        let stress_ptr = builder.ins().load(
                            ptr_ty,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, gc_stress)) as i32,
                        );
                        let stress = builder.ins().load(types::I8, flags, stress_ptr, 0);
                        let stress_off = builder.ins().icmp_imm_s(IntCC::Equal, stress, 0);

                        let ok = builder.ins().band(room_ok, nursery_ok);
                        let ok = builder.ins().band(ok, budget_ok);
                        let ok = builder.ins().band(ok, stress_off);
                        let fast_blk = builder.create_block();
                        builder.ins().brif(ok, fast_blk, &[], slow_blk, &[]);
                        builder.switch_to_block(fast_blk);

                        let next = builder.ins().iadd_imm_s(cursor, i64::from(words));
                        builder.ins().store(flags, next, cursors, window_off);
                        let live_next = builder.ins().iadd_imm_s(live, bytes);
                        builder.ins().store(flags, live_next, live_ptr, 0);
                        let allocated_next = builder.ins().iadd_imm_s(allocated, bytes);
                        builder.ins().store(flags, allocated_next, allocated_ptr, 0);

                        let cell = builder.ins().uextend(types::I64, cursor);
                        let byte_off = builder.ins().ishl_imm_s(cell, 3);
                        let hdr = builder.ins().iadd(self.arena_base, byte_off);
                        let word0 = encode_word0(
                            FAST_META_INLINE_ARRAY,
                            HeapKind::Array as u8,
                            CellState::New,
                            class.index(),
                            CellFlags::EXTENSIBLE.with(ARRAY_FLAG_INLINE),
                        );
                        let word0 = builder.ins().iconst(types::I64, word0 as i64);
                        builder.ins().store(flags, word0, hdr, 0);
                        let arr_proto_64 = builder.ins().load(
                            types::I64,
                            flags,
                            self.ctx_ptr,
                            (base + offset_of!(JitAllocState, array_proto)) as i32,
                        );
                        let arr_proto_32 = builder.ins().ireduce(types::I32, arr_proto_64);
                        let arr_len_32 = builder.ins().iconst(types::I32, count as i64);
                        builder.ins().store(flags, arr_proto_32, hdr, 8);
                        builder.ins().store(flags, arr_len_32, hdr, 12);
                        let zero = builder.ins().iconst(types::I64, 0);
                        for i in 0..(words as usize - 2) {
                            let word = boxed_elems.get(i).copied().unwrap_or(zero);
                            builder.ins().store(flags, word, hdr, (16 + i * 8) as i32);
                        }

                        let tag = builder
                            .ins()
                            .iconst(types::I64, ((ARRAY_HANDLE_PREFIX as u64) << 32) as i64);
                        let fast_val = builder.ins().bor(tag, cell);
                        builder.ins().jump(done_blk, &[BlockArg::Value(fast_val)]);
                    } else {
                        builder.ins().jump(slow_blk, &[]);
                    }

                    builder.switch_to_block(slow_blk);
                    let elems_ptr = if count > 0 {
                        let slot = builder.create_sized_stack_slot(
                            cranelift_codegen::ir::StackSlotData::new(
                                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                                (count * 8) as u32,
                                3,
                            ),
                        );
                        for (i, &boxed) in boxed_elems.iter().enumerate() {
                            builder
                                .ins()
                                .stack_store(self.ptr_ty, boxed, slot, (i * 8) as i32);
                        }
                        builder.ins().stack_addr(self.ptr_ty, slot, 0)
                    } else {
                        builder.ins().iconst(self.ptr_ty, 0)
                    };
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, new_array) as i32,
                    );
                    let count_v = builder.ins().iconst(types::I32, count as i64);
                    let call = builder.ins().call_indirect(
                        self.new_array_sig,
                        fn_ptr,
                        &[self.ctx_ptr, elems_ptr, count_v],
                    );
                    let ret = builder.inst_results(call)[0];
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(ret)],
                    );

                    builder.switch_to_block(done_blk);
                    self.set_val(id, out_param, Repr::Boxed);
                } else {
                    let elems_ptr = if count > 0 {
                        let slot = builder.create_sized_stack_slot(
                            cranelift_codegen::ir::StackSlotData::new(
                                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                                (count * 8) as u32,
                                3,
                            ),
                        );
                        for (i, &boxed) in boxed_elems.iter().enumerate() {
                            builder
                                .ins()
                                .stack_store(self.ptr_ty, boxed, slot, (i * 8) as i32);
                        }
                        builder.ins().stack_addr(self.ptr_ty, slot, 0)
                    } else {
                        builder.ins().iconst(self.ptr_ty, 0)
                    };
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, new_array) as i32,
                    );
                    let count_v = builder.ins().iconst(types::I32, count as i64);
                    let call = builder.ins().call_indirect(
                        self.new_array_sig,
                        fn_ptr,
                        &[self.ctx_ptr, elems_ptr, count_v],
                    );
                    let ret = builder.inst_results(call)[0];
                    let done_blk = builder.create_block();
                    self.emit_check_helper_error_to(builder, *frame, done_blk, &[]);
                    builder.switch_to_block(done_blk);
                    self.set_val(id, ret, Repr::Boxed);
                }
            }
            Op::PushTry {
                catch_target,
                catch_reg,
                finally_target,
            } => {
                if !self.omit_try_ops {
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, push_try) as i32,
                    );
                    let catch_v = builder.ins().iconst(types::I32, i64::from(*catch_target));
                    let reg_v = builder.ins().iconst(types::I32, i64::from(*catch_reg));
                    let finally_v = builder.ins().iconst(types::I32, i64::from(*finally_target));
                    builder.ins().call_indirect(
                        self.push_try_sig,
                        fn_ptr,
                        &[self.ctx_ptr, catch_v, reg_v, finally_v],
                    );
                }
                let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.set_val(id, undef, Repr::Boxed);
            }
            Op::PopTry => {
                if !self.omit_try_ops {
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, pop_try) as i32,
                    );
                    builder
                        .ins()
                        .call_indirect(self.pop_try_sig, fn_ptr, &[self.ctx_ptr]);
                }
                let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.set_val(id, undef, Repr::Boxed);
            }
            Op::Typeof { val } => {
                let Some((v, r)) = self.get_val(*val) else {
                    return false;
                };
                let typeof_base = offset_of!(JitContext, typeof_bits) as i32;
                let static_slot = match r {
                    Repr::Bool => Some(1),
                    Repr::I32 | Repr::U32 | Repr::F64 => Some(2),
                    Repr::Boxed => None,
                };
                let boxed = self.box_to_i64(builder, v, r);
                let fast_blk = builder.create_block();
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let undef_ty = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    typeof_base,
                );
                let ready = builder.ins().icmp_imm_s(IntCC::NotEqual, undef_ty, 0);

                if let Some(slot_idx) = static_slot {
                    builder.ins().brif(ready, fast_blk, &[], slow_blk, &[]);
                    builder.switch_to_block(fast_blk);
                    let res = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        typeof_base + slot_idx * 8,
                    );
                    builder.ins().jump(done_blk, &[BlockArg::Value(res)]);
                } else {
                    let is_num = self.is_number(builder, boxed);
                    let is_bool = self.is_bool(builder, boxed);
                    let is_undef = builder.ins().icmp_imm_s(IntCC::Equal, boxed, TAG_UNDEFINED);
                    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, boxed, TAG_NULL);
                    let prefix = builder.ins().ushr_imm_u(boxed, 32);
                    let is_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                    let sym_pref = 0xfffd_0000_u32 as i64 | i64::from(HeapKind::Symbol as u8);
                    let is_sym = builder.ins().icmp_imm_s(IntCC::Equal, prefix, sym_pref);
                    let is_bi =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, BIGINT_HANDLE_PREFIX);
                    let is_fn =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
                    let is_obj_h =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, OBJECT_HANDLE_PREFIX);
                    let is_arr_h =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                    let is_obj = builder.ins().bor(is_null, is_obj_h);
                    let is_obj = builder.ins().bor(is_obj, is_arr_h);

                    let known = builder.ins().bor(is_num, is_bool);
                    let known = builder.ins().bor(known, is_undef);
                    let known = builder.ins().bor(known, is_str);
                    let known = builder.ins().bor(known, is_sym);
                    let known = builder.ins().bor(known, is_bi);
                    let known = builder.ins().bor(known, is_fn);
                    let known = builder.ins().bor(known, is_obj);
                    let fast_ok = builder.ins().band(known, ready);
                    builder.ins().brif(fast_ok, fast_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(fast_blk);
                    let c0 = builder.ins().iconst(types::I32, 0);
                    let c1 = builder.ins().iconst(types::I32, 8);
                    let c2 = builder.ins().iconst(types::I32, 16);
                    let c3 = builder.ins().iconst(types::I32, 24);
                    let c4 = builder.ins().iconst(types::I32, 32);
                    let c5 = builder.ins().iconst(types::I32, 40);
                    let c6 = builder.ins().iconst(types::I32, 48);
                    let c7 = builder.ins().iconst(types::I32, 56);
                    let off = builder.ins().select(is_bool, c1, c0);
                    let off = builder.ins().select(is_num, c2, off);
                    let off = builder.ins().select(is_str, c3, off);
                    let off = builder.ins().select(is_sym, c4, off);
                    let off = builder.ins().select(is_bi, c5, off);
                    let off = builder.ins().select(is_fn, c6, off);
                    let off = builder.ins().select(is_obj, c7, off);
                    let off_ptr = if self.ptr_ty == types::I32 {
                        off
                    } else {
                        builder.ins().uextend(self.ptr_ty, off)
                    };
                    let addr = builder.ins().iadd(self.ctx_ptr, off_ptr);
                    let res =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), addr, typeof_base);
                    builder.ins().jump(done_blk, &[BlockArg::Value(res)]);
                }

                builder.switch_to_block(slow_blk);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, typeof_val) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.typeof_val_sig,
                    fn_ptr,
                    &[self.ctx_ptr, boxed],
                );
                let ret = builder.inst_results(call)[0];
                builder.ins().jump(done_blk, &[BlockArg::Value(ret)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::Call {
                callee,
                this_val,
                args,
                call_ic_idx,
                expected_proto,
                has_own_prop_kind,
                pc,
                frame,
                ..
            } => {
                let ok = if expected_proto.is_none()
                    && ((*has_own_prop_kind == 1 && args.len() == 1)
                        || (*has_own_prop_kind == 2 && args.len() == 2))
                {
                    self.emit_has_own_prop_call(
                        builder,
                        id,
                        *callee,
                        *this_val,
                        args,
                        *call_ic_idx,
                        *has_own_prop_kind,
                        *frame,
                    )
                } else if expected_proto.is_none() && *has_own_prop_kind == 3 && args.is_empty() {
                    self.emit_string_trim_call(
                        builder,
                        id,
                        *callee,
                        *this_val,
                        *call_ic_idx,
                        *frame,
                    )
                } else if expected_proto.is_none()
                    && *has_own_prop_kind == 4
                    && matches!(args.len(), 1 | 2)
                {
                    self.emit_array_index_of_call(
                        builder,
                        id,
                        *callee,
                        *this_val,
                        args,
                        *call_ic_idx,
                        *frame,
                    )
                } else if expected_proto.is_none() && *has_own_prop_kind == 5 && args.len() == 1 {
                    self.emit_weakmap_get_call(
                        builder,
                        id,
                        *callee,
                        *this_val,
                        args[0],
                        *call_ic_idx,
                        *frame,
                    )
                } else {
                    self.emit_call(
                        builder,
                        id,
                        *callee,
                        *this_val,
                        args,
                        *call_ic_idx,
                        *expected_proto,
                        *pc,
                        *frame,
                    )
                };
                if !ok {
                    return false;
                }
            }
            Op::DirectNativeCall {
                callee,
                this_val,
                args,
                builtin_id,
                call_ic_idx,
                frame,
            } => {
                let Some((callee_raw, callee_repr)) = self.get_val(*callee) else {
                    return false;
                };
                let Some((this_raw, this_repr)) = self.get_val(*this_val) else {
                    return false;
                };
                let mut arg_vals = Vec::with_capacity(args.len());
                for &a in args.iter() {
                    let Some((av, ar)) = self.get_val(a) else {
                        return false;
                    };
                    arg_vals.push(self.box_to_i64(builder, av, ar));
                }
                let callee_v = self.box_to_i64(builder, callee_raw, callee_repr);
                let this_v = self.box_to_i64(builder, this_raw, this_repr);

                let fast_blk = builder.create_block();
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                // Guard: `callee_v == ctx.builtin_fn_bits[id.index()] && expected_bits != 0`.
                let b_off =
                    (offset_of!(JitContext, builtin_fn_bits) + builtin_id.index() * 8) as i32;
                let expected_bits =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), self.ctx_ptr, b_off);
                let nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, expected_bits, 0);
                let eq = builder.ins().icmp(IntCC::Equal, callee_v, expected_bits);
                let callee_ok = builder.ins().band(nonzero, eq);
                builder.ins().brif(callee_ok, fast_blk, &[], slow_blk, &[]);

                builder.switch_to_block(fast_blk);
                if matches!(
                    (*builtin_id, arg_vals.len()),
                    (BuiltinId::MathMin | BuiltinId::MathMax, 2)
                ) {
                    let is_min = *builtin_id == BuiltinId::MathMin;
                    let a_v = arg_vals[0];
                    let b_v = arg_vals[1];
                    let a_is_int = self.is_int(builder, a_v);
                    let b_is_int = self.is_int(builder, b_v);
                    let both_int = builder.ins().band(a_is_int, b_is_int);
                    let smi_blk = builder.create_block();
                    builder.ins().brif(both_int, smi_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(smi_blk);
                    let ia = builder.ins().ireduce(types::I32, a_v);
                    let ib = builder.ins().ireduce(types::I32, b_v);
                    let cc = if is_min {
                        IntCC::SignedLessThan
                    } else {
                        IntCC::SignedGreaterThan
                    };
                    let cmp = builder.ins().icmp(cc, ia, ib);
                    let res = builder.ins().select(cmp, a_v, b_v);
                    builder.ins().jump(done_blk, &[BlockArg::Value(res)]);
                } else if (*builtin_id, arg_vals.len()) == (BuiltinId::StringCtor, 1) {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(arg0_v, 32);
                    let is_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                    let str_blk = builder.create_block();
                    let not_str_blk = builder.create_block();
                    let smi_blk = builder.create_block();
                    let other_blk = builder.create_block();
                    builder.set_cold_block(other_blk);

                    builder.ins().brif(is_str, str_blk, &[], not_str_blk, &[]);
                    builder.switch_to_block(str_blk);
                    builder.ins().jump(done_blk, &[BlockArg::Value(arg0_v)]);

                    builder.switch_to_block(not_str_blk);
                    let is_smi = self.is_int(builder, arg0_v);
                    builder.ins().brif(is_smi, smi_blk, &[], other_blk, &[]);

                    builder.switch_to_block(smi_blk);
                    let arg0_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let small_int_tbl_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, small_int_strs_ptr) as i32,
                    );
                    let has_tbl = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, small_int_tbl_ptr, 0);
                    let in_range = builder.ins().icmp_imm_s(
                        IntCC::UnsignedLessThan,
                        arg0_i32,
                        crate::vm::SMALL_INT_STR_CACHE_LEN as i64,
                    );
                    let cache_ok = builder.ins().band(has_tbl, in_range);
                    let smi_hit_blk = builder.create_block();
                    let smi_miss_blk = builder.create_block();
                    builder.set_cold_block(smi_miss_blk);
                    builder
                        .ins()
                        .brif(cache_ok, smi_hit_blk, &[], smi_miss_blk, &[]);

                    builder.switch_to_block(smi_hit_blk);
                    let idx_ext = if self.ptr_ty == types::I32 {
                        arg0_i32
                    } else {
                        builder.ins().uextend(self.ptr_ty, arg0_i32)
                    };
                    let off = builder.ins().ishl_imm_s(idx_ext, 3);
                    let entry_ptr = builder.ins().iadd(small_int_tbl_ptr, off);
                    let cached_bits =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), entry_ptr, 0);
                    builder
                        .ins()
                        .jump(done_blk, &[BlockArg::Value(cached_bits)]);

                    builder.switch_to_block(smi_miss_blk);
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let smi_fn = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, i32_to_str) as i32,
                    );
                    let smi_call = builder.ins().call_indirect(
                        self.i32_to_str_sig,
                        smi_fn,
                        &[self.ctx_ptr, arg0_i32],
                    );
                    let smi_ret = builder.inst_results(smi_call)[0];
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(smi_ret)],
                    );

                    builder.switch_to_block(other_blk);
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let other_fn = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, string_ctor_1) as i32,
                    );
                    let other_call = builder.ins().call_indirect(
                        self.typeof_val_sig,
                        other_fn,
                        &[self.ctx_ptr, arg0_v],
                    );
                    let other_ret = builder.inst_results(other_call)[0];
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(other_ret)],
                    );
                } else if (*builtin_id, arg_vals.len()) == (BuiltinId::StringCharAt, 1) {
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, prefix, want_str);
                    let check_idx_blk = builder.create_block();
                    let call_blk = builder.create_block();
                    let idx_i32 = builder.append_block_param(call_blk, types::I32);
                    builder
                        .ins()
                        .brif(is_str, check_idx_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_idx_blk);
                    self.emit_extract_string_idx_i32(builder, arg0_v, call_blk, slow_blk, slow_blk);

                    builder.switch_to_block(call_blk);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, string_char_at) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.string_char_at_sig,
                        fn_ptr,
                        &[self.ctx_ptr, this_v, idx_i32],
                    );
                    let call_ret = builder.inst_results(call)[0];
                    let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
                    let is_miss = builder.ins().icmp(IntCC::Equal, call_ret, empty_v);
                    builder.ins().brif(
                        is_miss,
                        slow_blk,
                        &[],
                        done_blk,
                        &[BlockArg::Value(call_ret)],
                    );
                } else if (*builtin_id, arg_vals.len()) == (BuiltinId::StringSlice, 2) {
                    let arg0_v = arg_vals[0];
                    let arg1_v = arg_vals[1];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, prefix, want_str);
                    let s0 = self.is_int(builder, arg0_v);
                    let s1 = self.is_int(builder, arg1_v);
                    let smis_ok = builder.ins().band(s0, s1);
                    let ok = builder.ins().band(is_str, smis_ok);
                    let call_blk = builder.create_block();
                    let err_or_miss_blk = builder.create_block();
                    builder.set_cold_block(err_or_miss_blk);
                    builder.ins().brif(ok, call_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(call_blk);
                    let start_i32 = builder.ins().ireduce(types::I32, arg0_v);
                    let end_i32 = builder.ins().ireduce(types::I32, arg1_v);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, string_slice) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.string_slice_sig,
                        fn_ptr,
                        &[self.ctx_ptr, this_v, start_i32, end_i32],
                    );
                    let call_ret = builder.inst_results(call)[0];
                    let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
                    let is_miss = builder.ins().icmp(IntCC::Equal, call_ret, empty_v);
                    builder.ins().brif(
                        is_miss,
                        err_or_miss_blk,
                        &[],
                        done_blk,
                        &[BlockArg::Value(call_ret)],
                    );
                    builder.switch_to_block(err_or_miss_blk);
                    self.emit_check_helper_error_to(builder, *frame, slow_blk, &[]);
                } else if (*builtin_id, arg_vals.len()) == (BuiltinId::StringCharCodeAt, 1) {
                    let mem = MemFlagsData::trusted();
                    let arg0_v = arg_vals[0];
                    let prefix = builder.ins().ushr_imm_u(this_v, 32);
                    let want_str = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let is_str = builder.ins().icmp(IntCC::Equal, prefix, want_str);
                    let check_idx_blk = builder.create_block();
                    let have_idx_blk = builder.create_block();
                    let idx_i32 = builder.append_block_param(have_idx_blk, types::I32);
                    let check_meta_blk = builder.create_block();
                    let fast_load_blk = builder.create_block();
                    let nan_blk = builder.create_block();
                    let call_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(is_str, check_idx_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_idx_blk);
                    self.emit_extract_string_idx_i32(
                        builder,
                        arg0_v,
                        have_idx_blk,
                        nan_blk,
                        slow_blk,
                    );

                    // Inline ASCII fast path via String arena header (STR_FLAG_ASCII + data_ptr != 0).
                    builder.switch_to_block(have_idx_blk);
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let cell_off = builder.ins().ireduce(types::I32, this_v);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    let addr_ok = builder.ins().band(arena_ok, cell_ok);
                    builder
                        .ins()
                        .brif(addr_ok, check_meta_blk, &[], call_blk, &[]);

                    builder.switch_to_block(check_meta_blk);
                    let str_hdr = self.emit_arena_hdr(builder, cell_off);
                    let len_u32 = builder.ins().load(
                        types::I32,
                        mem,
                        str_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let idx_nonneg =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, idx_i32, 0);
                    let idx_lt_len = builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThan, idx_i32, len_u32);
                    let meta_ok = builder.ins().band(idx_nonneg, idx_lt_len);
                    builder
                        .ins()
                        .brif(meta_ok, fast_load_blk, &[], nan_blk, &[]);

                    let non_ascii_blk = builder.create_block();
                    let large_utf16_blk = builder.create_block();
                    let utf16_load_blk = builder.create_block();
                    let utf16_data_param = builder.append_block_param(utf16_load_blk, self.ptr_ty);

                    builder.switch_to_block(fast_load_blk);
                    let data_ptr = self.emit_ascii_str_data_ptr(builder, str_hdr, non_ascii_blk);
                    let idx_ext = if self.ptr_ty == types::I32 {
                        idx_i32
                    } else {
                        builder.ins().uextend(self.ptr_ty, idx_i32)
                    };
                    let byte_ptr = builder.ins().iadd(data_ptr, idx_ext);
                    let byte = builder.ins().load(types::I8, mem, byte_ptr, 0);
                    let byte_u64 = builder.ins().uextend(types::I64, byte);
                    let tag_int = builder.ins().iconst(types::I64, TAG_INT);
                    let boxed_byte = builder.ins().bor(byte_u64, tag_int);
                    builder.ins().jump(done_blk, &[BlockArg::Value(boxed_byte)]);

                    // Inline UTF-16 fast path for STR_KIND_FLAT_UTF16, STR_KIND_PART(UTF16),
                    // and LargeString::Utf16.
                    let part_utf16_blk = builder.create_block();
                    let part_u16_large_blk = builder.create_block();
                    builder.switch_to_block(non_ascii_blk);
                    let flags = builder.ins().load(types::I8, mem, str_hdr, 7);
                    let subkind = builder.ins().band_imm_s(flags, i64::from(STR_KIND_MASK));
                    let is_flat_u16 = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        subkind,
                        i64::from(STR_KIND_FLAT_UTF16),
                    );
                    let flat_u16_ptr = builder
                        .ins()
                        .iadd_imm_s(str_hdr, i64::from(STR_FLAT_DATA_BYTE_OFFSET));
                    let not_flat_u16_blk = builder.create_block();
                    builder.ins().brif(
                        is_flat_u16,
                        utf16_load_blk,
                        &[BlockArg::Value(flat_u16_ptr)],
                        not_flat_u16_blk,
                        &[],
                    );

                    builder.switch_to_block(not_flat_u16_blk);
                    let is_part =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, subkind, i64::from(STR_KIND_PART));
                    builder
                        .ins()
                        .brif(is_part, part_utf16_blk, &[], large_utf16_blk, &[]);

                    builder.switch_to_block(part_utf16_blk);
                    let p_idx = builder.ins().load(
                        types::I32,
                        mem,
                        str_hdr,
                        STR_FLAT_DATA_BYTE_OFFSET as i32,
                    );
                    let p_start = builder.ins().load(
                        types::I32,
                        mem,
                        str_hdr,
                        STR_FLAT_DATA_BYTE_OFFSET as i32 + 4,
                    );
                    let p_start_ext = if self.ptr_ty == types::I32 {
                        p_start
                    } else {
                        builder.ins().uextend(self.ptr_ty, p_start)
                    };
                    let p_start_bytes = builder.ins().ishl_imm_s(p_start_ext, 1);
                    let p_hdr = self.emit_arena_hdr(builder, p_idx);
                    let p_flags = builder.ins().load(types::I8, mem, p_hdr, 7);
                    let p_subkind = builder.ins().band_imm_s(p_flags, i64::from(STR_KIND_MASK));
                    let p_is_flat = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        p_subkind,
                        i64::from(STR_KIND_FLAT_UTF16),
                    );
                    let p_flat_base = builder
                        .ins()
                        .iadd_imm_s(p_hdr, i64::from(STR_FLAT_DATA_BYTE_OFFSET));
                    let p_flat_ptr = builder.ins().iadd(p_flat_base, p_start_bytes);
                    builder.ins().brif(
                        p_is_flat,
                        utf16_load_blk,
                        &[BlockArg::Value(p_flat_ptr)],
                        part_u16_large_blk,
                        &[],
                    );

                    builder.switch_to_block(part_u16_large_blk);
                    let p_is_large = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        p_subkind,
                        i64::from(STR_KIND_LARGE_FLAT),
                    );
                    let p_enc = builder.ins().load(types::I32, mem, p_hdr, 28);
                    let p_enc_u16 =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, p_enc, i64::from(STR_ENC_UTF16));
                    let p_raw = builder.ins().load(
                        self.ptr_ty,
                        mem,
                        p_hdr,
                        STR_FLAT_DATA_BYTE_OFFSET as i32,
                    );
                    let p_raw_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, p_raw, 0);
                    let p_ok1 = builder.ins().band(p_is_large, p_enc_u16);
                    let p_ok = builder.ins().band(p_ok1, p_raw_nz);
                    let p_large_ptr = builder.ins().iadd(p_raw, p_start_bytes);
                    builder.ins().brif(
                        p_ok,
                        utf16_load_blk,
                        &[BlockArg::Value(p_large_ptr)],
                        call_blk,
                        &[],
                    );

                    builder.switch_to_block(large_utf16_blk);
                    let is_large = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        subkind,
                        i64::from(STR_KIND_LARGE_FLAT),
                    );
                    let enc = builder.ins().load(types::I32, mem, str_hdr, 28);
                    let is_enc_u16 =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, enc, i64::from(STR_ENC_UTF16));
                    let raw_ptr = builder.ins().load(
                        self.ptr_ty,
                        mem,
                        str_hdr,
                        STR_FLAT_DATA_BYTE_OFFSET as i32,
                    );
                    let raw_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, raw_ptr, 0);
                    let large_ok = builder.ins().band(is_large, is_enc_u16);
                    let large_ok = builder.ins().band(large_ok, raw_nz);
                    builder.ins().brif(
                        large_ok,
                        utf16_load_blk,
                        &[BlockArg::Value(raw_ptr)],
                        call_blk,
                        &[],
                    );

                    builder.switch_to_block(utf16_load_blk);
                    let u16_idx_ext = if self.ptr_ty == types::I32 {
                        idx_i32
                    } else {
                        builder.ins().uextend(self.ptr_ty, idx_i32)
                    };
                    let u16_off = builder.ins().ishl_imm_s(u16_idx_ext, 1);
                    let unit_ptr = builder.ins().iadd(utf16_data_param, u16_off);
                    let unit = builder.ins().load(types::I16, mem, unit_ptr, 0);
                    let unit_u64 = builder.ins().uextend(types::I64, unit);
                    let tag_int_u16 = builder.ins().iconst(types::I64, TAG_INT);
                    let boxed_unit = builder.ins().bor(unit_u64, tag_int_u16);
                    builder.ins().jump(done_blk, &[BlockArg::Value(boxed_unit)]);

                    builder.switch_to_block(nan_blk);
                    let nan_bits = builder.ins().iconst(types::I64, CANONICAL_NAN);
                    builder.ins().jump(done_blk, &[BlockArg::Value(nan_bits)]);

                    builder.switch_to_block(call_blk);
                    let boxed_idx = self.box_i32(builder, idx_i32);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, string_char_code_at) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        fn_ptr,
                        &[self.ctx_ptr, this_v, boxed_idx],
                    );
                    let call_ret = builder.inst_results(call)[0];
                    let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
                    let is_miss = builder.ins().icmp(IntCC::Equal, call_ret, empty_v);
                    builder.ins().brif(
                        is_miss,
                        slow_blk,
                        &[],
                        done_blk,
                        &[BlockArg::Value(call_ret)],
                    );
                } else if matches!(
                    (*builtin_id, arg_vals.len()),
                    (BuiltinId::ObjectAssign, 2 | 3)
                        | (BuiltinId::StringToLowerCase, 0)
                        | (BuiltinId::RegExpTest, 1)
                ) {
                    let may_error = (*builtin_id, arg_vals.len()) == (BuiltinId::RegExpTest, 1);
                    let call_ret = match (*builtin_id, arg_vals.len()) {
                        (BuiltinId::StringToLowerCase, 0) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, string_to_lower_direct) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.typeof_val_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::RegExpTest, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, regexp_test) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (_, 2) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, object_assign_one) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, arg_vals[0], arg_vals[1]],
                            );
                            builder.inst_results(call)[0]
                        }
                        _ => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, object_assign_two) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.ctx_val_3_sig,
                                fn_ptr,
                                &[self.ctx_ptr, arg_vals[0], arg_vals[1], arg_vals[2]],
                            );
                            builder.inst_results(call)[0]
                        }
                    };
                    let empty_v = builder.ins().iconst(types::I64, TAG_EMPTY);
                    let is_miss = builder.ins().icmp(IntCC::Equal, call_ret, empty_v);
                    if may_error {
                        let err_or_miss_blk = builder.create_block();
                        builder.set_cold_block(err_or_miss_blk);
                        builder.ins().brif(
                            is_miss,
                            err_or_miss_blk,
                            &[],
                            done_blk,
                            &[BlockArg::Value(call_ret)],
                        );
                        builder.switch_to_block(err_or_miss_blk);
                        self.emit_check_helper_error_to(builder, *frame, slow_blk, &[]);
                    } else {
                        builder.ins().brif(
                            is_miss,
                            slow_blk,
                            &[],
                            done_blk,
                            &[BlockArg::Value(call_ret)],
                        );
                    }
                } else {
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    let call_ret = match (*builtin_id, arg_vals.len()) {
                        (BuiltinId::MapGet, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, map_get) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::MapSet, 2) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, map_set) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.ctx_val_3_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0], arg_vals[1]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::MapHas, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, map_has) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::SetHas, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, set_has) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::SetAdd, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, set_add) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::ArrayJoin, argc @ (0 | 1)) => {
                            let sep_v = if argc == 1 { arg_vals[0] } else { undef_v };
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, array_join) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, sep_v],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::ArraySlice, argc @ (0..=2)) => {
                            let start_v = if argc >= 1 { arg_vals[0] } else { undef_v };
                            let end_v = if argc >= 2 { arg_vals[1] } else { undef_v };
                            let argc_v = builder.ins().iconst(types::I32, argc as i64);
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, array_slice) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_slice_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, argc_v, start_v, end_v],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::StringIndexOf, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, string_index_of) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::StringSlice, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, string_slice_1) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::StringSplit, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, string_split_1) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::ObjectHasOwnProperty, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, has_own_prop) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, this_v, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::ParseInt, argc @ (1 | 2)) => {
                            let radix_v = if argc == 2 { arg_vals[1] } else { undef_v };
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, parse_int_2) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.array_push_one_sig,
                                fn_ptr,
                                &[self.ctx_ptr, arg_vals[0], radix_v],
                            );
                            builder.inst_results(call)[0]
                        }
                        (BuiltinId::ArrayIsArray, 1) => {
                            let fn_ptr = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, array_is_array) as i32,
                            );
                            let call = builder.ins().call_indirect(
                                self.typeof_val_sig,
                                fn_ptr,
                                &[self.ctx_ptr, arg_vals[0]],
                            );
                            builder.inst_results(call)[0]
                        }
                        _ => return false,
                    };
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(call_ret)],
                    );
                }

                builder.switch_to_block(slow_blk);
                self.emit_helper_call(
                    builder,
                    callee_v,
                    this_v,
                    &arg_vals,
                    *call_ic_idx,
                    *frame,
                    done_blk,
                );

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GenericArith {
                op: ArithOp::Add,
                lhs,
                rhs: Some(rhs),
                frame,
            } if matches!(
                (
                    self.get_val(*lhs).map(|p| p.1),
                    self.get_val(*rhs).map(|p| p.1)
                ),
                (
                    Some(Repr::F64),
                    Some(Repr::F64 | Repr::I32 | Repr::U32 | Repr::Boxed)
                ) | (Some(Repr::I32 | Repr::U32 | Repr::Boxed), Some(Repr::F64))
            ) =>
            {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                if matches!(lr, Repr::F64 | Repr::I32 | Repr::U32)
                    && matches!(rr, Repr::F64 | Repr::I32 | Repr::U32)
                {
                    let lf = self.unbox_to_f64(builder, lv, lr);
                    let rf = self.unbox_to_f64(builder, rv, rr);
                    let sum = builder.ins().fadd(lf, rf);
                    self.set_val(id, sum, Repr::F64);
                } else {
                    let (fv, bv) = if lr == Repr::F64 { (lv, rv) } else { (rv, lv) };
                    let is_i = self.is_int(builder, bv);
                    let is_f = self.is_f64(builder, bv);
                    let is_num = builder.ins().bor(is_i, is_f);
                    let num_blk = builder.create_block();
                    let deopt_blk = builder.create_block();
                    builder.ins().brif(is_num, num_blk, &[], deopt_blk, &[]);
                    self.fill_cold_deopt_block_kind(builder, deopt_blk, *frame, DeoptKind::Other);
                    builder.switch_to_block(num_blk);
                    let bi = builder.ins().ireduce(types::I32, bv);
                    let bf_i = builder.ins().fcvt_from_sint(types::F64, bi);
                    let bf_f = builder.ins().bitcast(types::F64, MemFlagsData::new(), bv);
                    let bf = builder.ins().select(is_i, bf_i, bf_f);
                    let sum = builder.ins().fadd(fv, bf);
                    self.set_val(id, sum, Repr::F64);
                }
            }
            Op::GenericArith {
                op: arith_op @ (ArithOp::Add | ArithOp::Sub | ArithOp::Mul),
                lhs,
                rhs: Some(rhs),
                frame,
            } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let lb = self.box_to_i64(builder, lv, lr);
                let rb = self.box_to_i64(builder, rv, rr);
                let fast_blk = builder.create_block();
                let slow_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                builder.set_cold_block(slow_blk);

                let l_is_i = self.is_int(builder, lb);
                let r_is_i = self.is_int(builder, rb);
                let both_i = builder.ins().band(l_is_i, r_is_i);
                builder.ins().brif(both_i, fast_blk, &[], slow_blk, &[]);

                builder.switch_to_block(fast_blk);
                let li = builder.ins().ireduce(types::I32, lb);
                let ri = builder.ins().ireduce(types::I32, rb);
                let (res_i32, bad) = match arith_op {
                    ArithOp::Add => builder.ins().sadd_overflow(li, ri),
                    ArithOp::Sub => builder.ins().ssub_overflow(li, ri),
                    ArithOp::Mul => {
                        let (r, ovf) = builder.ins().smul_overflow(li, ri);
                        let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, r, 0);
                        let or_bits = builder.ins().bor(li, ri);
                        let either_neg =
                            builder.ins().icmp_imm_s(IntCC::SignedLessThan, or_bits, 0);
                        let neg_zero = builder.ins().band(is_zero, either_neg);
                        (r, builder.ins().bor(ovf, neg_zero))
                    }
                    _ => return false,
                };
                let ok_blk = builder.create_block();
                builder.ins().brif(bad, slow_blk, &[], ok_blk, &[]);
                builder.switch_to_block(ok_blk);
                let boxed = self.box_i32(builder, res_i32);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed)]);

                builder.switch_to_block(slow_blk);
                if matches!(arith_op, ArithOp::Add) {
                    let l_is_f64 = self.is_f64(builder, lb);
                    let r_is_f64 = self.is_f64(builder, rb);
                    let l_is_num = builder.ins().bor(l_is_i, l_is_f64);
                    let r_is_num = builder.ins().bor(r_is_i, r_is_f64);
                    let both_num = builder.ins().band(l_is_num, r_is_num);
                    let f64_add_blk = builder.create_block();
                    let non_num_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(both_num, f64_add_blk, &[], non_num_blk, &[]);

                    builder.switch_to_block(f64_add_blk);
                    let li_32 = builder.ins().ireduce(types::I32, lb);
                    let li_f = builder.ins().fcvt_from_sint(types::F64, li_32);
                    let lf_f = builder.ins().bitcast(types::F64, MemFlagsData::new(), lb);
                    let lf = builder.ins().select(l_is_i, li_f, lf_f);
                    let ri_32 = builder.ins().ireduce(types::I32, rb);
                    let ri_f = builder.ins().fcvt_from_sint(types::F64, ri_32);
                    let rf_f = builder.ins().bitcast(types::F64, MemFlagsData::new(), rb);
                    let rf = builder.ins().select(r_is_i, ri_f, rf_f);
                    let fsum = builder.ins().fadd(lf, rf);
                    let fboxed = self.box_f64(builder, fsum);
                    builder.ins().jump(done_blk, &[BlockArg::Value(fboxed)]);

                    builder.switch_to_block(non_num_blk);
                    let str_add_slow_blk = builder.create_block();
                    builder.set_cold_block(str_add_slow_blk);
                    let check_str_i32_blk = builder.create_block();
                    let l_prefix = builder.ins().ushr_imm_u(lb, 32);
                    let a_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, l_prefix, STRING_HANDLE_PREFIX);
                    let r_prefix = builder.ins().ushr_imm_u(rb, 32);
                    let b_str =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, r_prefix, STRING_HANDLE_PREFIX);
                    let both_str = builder.ins().band(a_str, b_str);
                    let str_str_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(both_str, str_str_blk, &[], check_str_i32_blk, &[]);

                    builder.switch_to_block(str_str_blk);
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let l_off = builder.ins().ireduce(types::I32, lb);
                    let r_off = builder.ins().ireduce(types::I32, rb);
                    let l_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, l_off, 0);
                    let r_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, r_off, 0);
                    let hdrs_ok = builder.ins().band(arena_ok, l_nz);
                    let hdrs_ok = builder.ins().band(hdrs_ok, r_nz);
                    let str_str_hdr_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(hdrs_ok, str_str_hdr_blk, &[], str_add_slow_blk, &[]);

                    builder.switch_to_block(str_str_hdr_blk);
                    let a_hdr = self.emit_arena_hdr(builder, l_off);
                    let b_hdr = self.emit_arena_hdr(builder, r_off);
                    let len_a = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        a_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let len_b = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        b_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let a_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 0);
                    let b_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_b, 0);
                    let any_empty = builder.ins().bor(a_empty, b_empty);
                    let ret_empty_id_blk = builder.create_block();
                    let str_str_bump_blk = builder.create_block();
                    let str_str_leaf_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(any_empty, ret_empty_id_blk, &[], str_str_bump_blk, &[]);

                    builder.switch_to_block(ret_empty_id_blk);
                    let empty_res = builder.ins().select(a_empty, rb, lb);
                    builder.ins().jump(done_blk, &[BlockArg::Value(empty_res)]);

                    builder.switch_to_block(str_str_bump_blk);
                    let bump_res = self.emit_inline_ascii_concat_2(
                        builder,
                        l_off,
                        r_off,
                        a_hdr,
                        b_hdr,
                        len_a,
                        len_b,
                        str_str_leaf_blk,
                    );
                    builder.ins().jump(done_blk, &[BlockArg::Value(bump_res)]);

                    builder.switch_to_block(str_str_leaf_blk);
                    let leaf_ss_fn = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, add_str_str_leaf) as i32,
                    );
                    let leaf_ss_call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        leaf_ss_fn,
                        &[self.ctx_ptr, lb, rb],
                    );
                    let leaf_ss_res = builder.inst_results(leaf_ss_call)[0];
                    let leaf_ss_hit = builder.ins().icmp_imm_s(IntCC::NotEqual, leaf_ss_res, 0);
                    let leaf_ss_ok_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(leaf_ss_hit, leaf_ss_ok_blk, &[], str_add_slow_blk, &[]);

                    builder.switch_to_block(leaf_ss_ok_blk);
                    builder
                        .ins()
                        .jump(done_blk, &[BlockArg::Value(leaf_ss_res)]);

                    builder.switch_to_block(check_str_i32_blk);
                    let a_str_b_int = builder.ins().band(a_str, r_is_i);
                    let str_i32_leaf_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(a_str_b_int, str_i32_leaf_blk, &[], str_add_slow_blk, &[]);

                    builder.switch_to_block(str_i32_leaf_blk);
                    let leaf_si_fn = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, add_str_i32_leaf) as i32,
                    );
                    let leaf_si_call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        leaf_si_fn,
                        &[self.ctx_ptr, lb, rb],
                    );
                    let leaf_si_res = builder.inst_results(leaf_si_call)[0];
                    let leaf_si_hit = builder.ins().icmp_imm_s(IntCC::NotEqual, leaf_si_res, 0);
                    let leaf_si_ok_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(leaf_si_hit, leaf_si_ok_blk, &[], str_add_slow_blk, &[]);

                    builder.switch_to_block(leaf_si_ok_blk);
                    builder
                        .ins()
                        .jump(done_blk, &[BlockArg::Value(leaf_si_res)]);

                    if self
                        .pure_for_in_by_bb
                        .get(&self.cur_bb)
                        .is_some_and(|e| e.3.is_none())
                    {
                        self.fill_cold_deopt_block_kind(
                            builder,
                            str_add_slow_blk,
                            *frame,
                            DeoptKind::Other,
                        );
                    } else {
                        builder.switch_to_block(str_add_slow_blk);
                        self.flush_promoted_globals(builder);
                        if self.has_fuel_limit {
                            self.flush_fuel(builder);
                        }
                        self.store_resume_pc_for_frame(builder, *frame);
                        let helpers_ptr = self.helpers_ptr_cold(builder);
                        let fn_ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted().with_readonly(),
                            helpers_ptr,
                            offset_of!(JitHelpers, add_slow) as i32,
                        );
                        let call = builder.ins().call_indirect(
                            self.array_push_one_sig,
                            fn_ptr,
                            &[self.ctx_ptr, lb, rb],
                        );
                        let ret = builder.inst_results(call)[0];
                        self.clear_pure_for_in_flag(builder);
                        self.reload_promoted_globals(builder, *frame);
                        self.emit_check_helper_error_to(
                            builder,
                            *frame,
                            done_blk,
                            &[BlockArg::Value(ret)],
                        );
                    }
                } else {
                    let is_inlined = self
                        .graph
                        .frames
                        .get(*frame as usize)
                        .is_some_and(|f| f.caller.is_some());
                    if is_inlined {
                        let always = builder.ins().iconst(types::I8, 1);
                        self.emit_deopt_if(builder, always, *frame);
                        let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                        builder.ins().jump(done_blk, &[BlockArg::Value(undef)]);
                    } else {
                        let dst = self.graph.pc_dst.get(inst_pc as usize).copied().flatten();
                        let ret = self.emit_bytecode_op_inner(builder, inst_pc, dst, *frame);
                        builder.ins().jump(done_blk, &[BlockArg::Value(ret)]);
                    }
                }
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GenericBit {
                op,
                lhs,
                rhs,
                frame,
            } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.emit_to_i32_inline(builder, lv, lr, *frame);
                let res = match op {
                    BitOp::Not => builder.ins().bnot(li),
                    BitOp::And | BitOp::Or | BitOp::Xor | BitOp::Shl | BitOp::Shr | BitOp::UShr => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.emit_to_i32_inline(builder, rv, rr, *frame);
                        match op {
                            BitOp::And => builder.ins().band(li, ri),
                            BitOp::Or => builder.ins().bor(li, ri),
                            BitOp::Xor => builder.ins().bxor(li, ri),
                            BitOp::Shl => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ishl(li, sh)
                            }
                            BitOp::Shr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().sshr(li, sh)
                            }
                            BitOp::UShr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ushr(li, sh)
                            }
                            BitOp::Not => return false,
                        }
                    }
                };
                if *op == BitOp::UShr {
                    match result_repr {
                        Repr::U32 | Repr::I32 => self.set_val(id, res, Repr::U32),
                        Repr::Boxed => {
                            let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, res, 0);
                            let as_i = self.box_i32(builder, res);
                            let f = builder.ins().fcvt_from_uint(types::F64, res);
                            let as_f = self.box_f64(builder, f);
                            let out = builder.ins().select(is_neg, as_f, as_i);
                            self.set_val(id, out, Repr::Boxed);
                        }
                        Repr::F64 => {
                            let f = builder.ins().fcvt_from_uint(types::F64, res);
                            self.set_val(id, f, Repr::F64);
                        }
                        Repr::Bool => {
                            let b = builder.ins().icmp_imm_s(IntCC::NotEqual, res, 0);
                            self.set_val(id, b, Repr::Bool);
                        }
                    }
                } else if result_repr == Repr::Boxed {
                    let boxed = self.box_i32(builder, res);
                    self.set_val(id, boxed, Repr::Boxed);
                } else {
                    self.set_val(id, res, Repr::I32);
                }
            }
            Op::GenericArith {
                op: ArithOp::Neg,
                lhs,
                rhs: None,
                frame,
            } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let lb = self.box_to_i64(builder, lv, lr);
                let int_blk = builder.create_block();
                let int_ok_blk = builder.create_block();
                let int_f64_blk = builder.create_block();
                let f64_blk = builder.create_block();
                let check_f64_blk = builder.create_block();
                let deopt_blk = builder.create_block();
                builder.set_cold_block(deopt_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let l_is_i = self.is_int(builder, lb);
                builder.ins().brif(l_is_i, int_blk, &[], check_f64_blk, &[]);

                builder.switch_to_block(int_blk);
                let li = builder.ins().ireduce(types::I32, lb);
                let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, li, 0);
                let is_min = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                let need_f64 = builder.ins().bor(is_zero, is_min);
                builder
                    .ins()
                    .brif(need_f64, int_f64_blk, &[], int_ok_blk, &[]);

                builder.switch_to_block(int_ok_blk);
                let neg_i = builder.ins().ineg(li);
                let neg_i_boxed = self.box_i32(builder, neg_i);
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(neg_i_boxed)]);

                builder.switch_to_block(int_f64_blk);
                let li_f = builder.ins().fcvt_from_sint(types::F64, li);
                let neg_li_f = builder.ins().fneg(li_f);
                let neg_li_f_boxed = self.box_f64(builder, neg_li_f);
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(neg_li_f_boxed)]);

                builder.switch_to_block(check_f64_blk);
                let l_is_f = self.is_f64(builder, lb);
                builder.ins().brif(l_is_f, f64_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(f64_blk);
                let lf = builder.ins().bitcast(types::F64, MemFlagsData::new(), lb);
                let neg_f = builder.ins().fneg(lf);
                let neg_f_boxed = self.box_f64(builder, neg_f);
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(neg_f_boxed)]);

                builder.switch_to_block(deopt_blk);
                let always = builder.ins().iconst(types::I8, 1);
                self.emit_deopt_if(builder, always, *frame);
                let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                builder.ins().jump(done_blk, &[BlockArg::Value(undef)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GenericToNumeric { src, frame } => {
                let Some((sv, sr)) = self.get_val(*src) else {
                    return false;
                };
                let sb = self.box_to_i64(builder, sv, sr);
                let is_i = self.is_int(builder, sb);
                let is_f = self.is_f64(builder, sb);
                let is_num = builder.ins().bor(is_i, is_f);
                self.emit_deopt_unless(builder, is_num, *frame);
                self.set_val(id, sb, Repr::Boxed);
            }
            Op::GenericArith { frame, .. } => {
                let is_inlined = self
                    .graph
                    .frames
                    .get(*frame as usize)
                    .is_some_and(|f| f.caller.is_some());
                if is_inlined {
                    let always = builder.ins().iconst(types::I8, 1);
                    self.emit_deopt_if(builder, always, *frame);
                    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    self.set_val(id, undef, Repr::Boxed);
                } else {
                    let dst = self.graph.pc_dst.get(inst_pc as usize).copied().flatten();
                    self.emit_bytecode_op(builder, id, inst_pc, dst, *frame, result_repr);
                }
            }
            Op::This => {
                self.set_val(id, self.this_bits, Repr::Boxed);
            }
            Op::Nop => {
                if self.get_val(id).is_none() {
                    let cv = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    self.set_val(id, cv, Repr::Boxed);
                }
            }
            Op::Copy(src) => {
                let Some((val, repr)) = self.get_val(*src) else {
                    return false;
                };
                let converted = self.convert_repr(builder, val, repr, result_repr);
                self.set_val(id, converted, result_repr);
            }

            // --- Checks (exit to cold deopt block; never rejoin fast path) ---
            Op::CheckInt { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::I32 => {
                        self.set_val(id, v, Repr::I32);
                    }
                    Repr::U32 => {
                        let is_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, v, 0);
                        self.emit_deopt_if_kind(builder, is_neg, *frame, DeoptKind::Type);
                        self.set_val(id, v, Repr::I32);
                    }
                    Repr::Boxed => {
                        let is_i = self.is_int(builder, v);
                        self.emit_deopt_unless_kind(builder, is_i, *frame, DeoptKind::Type);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    Repr::F64 => {
                        let min_v = builder.ins().f64const(-2_147_483_648.0);
                        let max_v = builder.ins().f64const(2_147_483_647.0);
                        let ge_min = builder.ins().fcmp(FloatCC::GreaterThanOrEqual, v, min_v);
                        let le_max = builder.ins().fcmp(FloatCC::LessThanOrEqual, v, max_v);
                        let in_range = builder.ins().band(ge_min, le_max);
                        let raw_bits = builder.ins().bitcast(types::I64, MemFlagsData::new(), v);
                        let neg_zero = builder
                            .ins()
                            .iconst(types::I64, (-0.0_f64).to_bits() as i64);
                        let not_neg_zero = builder.ins().icmp(IntCC::NotEqual, raw_bits, neg_zero);
                        let ok = builder.ins().band(in_range, not_neg_zero);
                        self.emit_deopt_unless_kind(builder, ok, *frame, DeoptKind::Type);
                        let iv = builder.ins().fcvt_to_sint(types::I32, v);
                        let back = builder.ins().fcvt_from_sint(types::F64, iv);
                        let not_exact = builder.ins().fcmp(FloatCC::NotEqual, back, v);
                        self.emit_deopt_if_kind(builder, not_exact, *frame, DeoptKind::Type);
                        self.set_val(id, v, Repr::F64);
                    }
                    Repr::Bool => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block_kind(
                            builder,
                            deopt_blk,
                            *frame,
                            DeoptKind::Type,
                        );
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }
            Op::CheckNumber { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::I32 | Repr::U32 | Repr::F64 => {
                        self.set_val(id, v, repr);
                    }
                    Repr::Boxed => {
                        let is_n = self.is_number(builder, v);
                        self.emit_deopt_unless_kind(builder, is_n, *frame, DeoptKind::Type);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    Repr::Bool => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block_kind(
                            builder,
                            deopt_blk,
                            *frame,
                            DeoptKind::Type,
                        );
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }
            Op::CheckBool { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                match repr {
                    Repr::Bool => {
                        self.set_val(id, v, Repr::Bool);
                    }
                    Repr::Boxed => {
                        let is_b = self.is_bool(builder, v);
                        self.emit_deopt_unless_kind(builder, is_b, *frame, DeoptKind::Type);
                        self.set_val(id, v, Repr::Boxed);
                    }
                    _ => {
                        let deopt_blk = builder.create_block();
                        let dead = builder.create_block();
                        builder.ins().jump(deopt_blk, &[]);
                        self.fill_cold_deopt_block_kind(
                            builder,
                            deopt_blk,
                            *frame,
                            DeoptKind::Type,
                        );
                        builder.switch_to_block(dead);
                        self.set_val(id, v, result_repr);
                    }
                }
            }

            // --- Boxing / unboxing / conversions ---
            Op::UnboxI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let iv = self.convert_repr(builder, v, repr, Repr::I32);
                self.set_val(id, iv, Repr::I32);
            }
            Op::UnboxF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                self.set_val(id, fv, Repr::F64);
            }
            Op::UnboxBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let bv = self.convert_repr(builder, v, repr, Repr::Bool);
                self.set_val(id, bv, Repr::Bool);
            }
            Op::BoxI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let boxed = if repr == Repr::U32 {
                    self.box_u32(builder, v)
                } else {
                    let iv = self.convert_repr(builder, v, repr, Repr::I32);
                    self.box_i32(builder, iv)
                };
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::BoxF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                let boxed = self.box_f64(builder, fv);
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::BoxBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let bv = self.convert_repr(builder, v, repr, Repr::Bool);
                let boxed = self.box_bool(builder, bv);
                self.set_val(id, boxed, Repr::Boxed);
            }
            Op::I32ToF64(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = match repr {
                    Repr::U32 => builder.ins().fcvt_from_uint(types::F64, v),
                    Repr::I32 => builder.ins().fcvt_from_sint(types::F64, v),
                    _ => self.unbox_to_f64(builder, v, repr),
                };
                self.set_val(id, fv, Repr::F64);
            }
            Op::F64ToI32(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let fv = self.unbox_to_f64(builder, v, repr);
                let iv = self.f64_to_i32_trunc(builder, fv);
                self.set_val(id, iv, Repr::I32);
            }
            Op::TruncF64ToI32 { val, frame } => {
                let Some((v, repr)) = self.get_val(*val) else {
                    return false;
                };
                let iv = self.emit_to_i32_inline(builder, v, repr, *frame);
                self.set_val(id, iv, Repr::I32);
            }

            // --- Checked I32 arithmetic ---
            Op::ArithI32 {
                op,
                lhs,
                rhs,
                no_overflow,
                frame,
            } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    ArithOp::Neg => {
                        if !*no_overflow {
                            let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, li, 0);
                            let is_min =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                            let bad = builder.ins().bor(is_zero, is_min);
                            self.emit_deopt_if_kind(builder, bad, *frame, DeoptKind::Overflow);
                        }
                        builder.ins().ineg(li)
                    }
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            ArithOp::Add => {
                                if *no_overflow {
                                    builder.ins().iadd(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().sadd_overflow(li, ri);
                                    self.emit_deopt_if_kind(
                                        builder,
                                        ovf,
                                        *frame,
                                        DeoptKind::Overflow,
                                    );
                                    r
                                }
                            }
                            ArithOp::Sub => {
                                if *no_overflow {
                                    builder.ins().isub(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().ssub_overflow(li, ri);
                                    self.emit_deopt_if_kind(
                                        builder,
                                        ovf,
                                        *frame,
                                        DeoptKind::Overflow,
                                    );
                                    r
                                }
                            }
                            ArithOp::Mul => {
                                if *no_overflow {
                                    builder.ins().imul(li, ri)
                                } else {
                                    let (r, ovf) = builder.ins().smul_overflow(li, ri);
                                    self.emit_deopt_if_kind(
                                        builder,
                                        ovf,
                                        *frame,
                                        DeoptKind::Overflow,
                                    );
                                    let is_zero = builder.ins().icmp_imm_s(IntCC::Equal, r, 0);
                                    let or_bits = builder.ins().bor(li, ri);
                                    let either_neg =
                                        builder.ins().icmp_imm_s(IntCC::SignedLessThan, or_bits, 0);
                                    let neg_zero = builder.ins().band(is_zero, either_neg);
                                    self.emit_deopt_if_kind(
                                        builder,
                                        neg_zero,
                                        *frame,
                                        DeoptKind::Overflow,
                                    );
                                    r
                                }
                            }
                            ArithOp::Div => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                self.emit_deopt_if(builder, rhs_zero, *frame);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_div = builder.ins().band(l_min, r_m1);
                                self.emit_deopt_if(builder, min_div, *frame);
                                let l_zero = builder.ins().icmp_imm_s(IntCC::Equal, li, 0);
                                let r_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, ri, 0);
                                let neg_zero = builder.ins().band(l_zero, r_neg);
                                self.emit_deopt_if(builder, neg_zero, *frame);
                                let rem = builder.ins().srem(li, ri);
                                let non_exact = builder.ins().icmp_imm_s(IntCC::NotEqual, rem, 0);
                                self.emit_deopt_if(builder, non_exact, *frame);
                                builder.ins().sdiv(li, ri)
                            }
                            ArithOp::Mod => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                self.emit_deopt_if(builder, rhs_zero, *frame);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_mod = builder.ins().band(l_min, r_m1);
                                self.emit_deopt_if(builder, min_mod, *frame);
                                let rem = builder.ins().srem(li, ri);
                                let rem_zero = builder.ins().icmp_imm_s(IntCC::Equal, rem, 0);
                                let l_neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, li, 0);
                                let neg_zero = builder.ins().band(rem_zero, l_neg);
                                self.emit_deopt_if(builder, neg_zero, *frame);
                                rem
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::I32);
            }

            // --- Wrapping I32 arithmetic (zero overflow check!) ---
            Op::ArithI32Wrap { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    ArithOp::Neg => builder.ins().ineg(li),
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            ArithOp::Add => builder.ins().iadd(li, ri),
                            ArithOp::Sub => builder.ins().isub(li, ri),
                            ArithOp::Mul => builder.ins().imul(li, ri),
                            ArithOp::Div => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                let safe_blk = builder.create_block();
                                let zero_blk = builder.create_block();
                                let done_blk = builder.create_block();
                                let out_p = builder.append_block_param(done_blk, types::I32);
                                builder.ins().brif(rhs_zero, zero_blk, &[], safe_blk, &[]);
                                builder.switch_to_block(zero_blk);
                                let z = builder.ins().iconst(types::I32, 0);
                                builder.ins().jump(done_blk, &[BlockArg::Value(z)]);
                                builder.switch_to_block(safe_blk);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_div = builder.ins().band(l_min, r_m1);
                                let normal_blk = builder.create_block();
                                let min_blk = builder.create_block();
                                builder.ins().brif(min_div, min_blk, &[], normal_blk, &[]);
                                builder.switch_to_block(min_blk);
                                let min_v = builder.ins().iconst(types::I32, i64::from(i32::MIN));
                                builder.ins().jump(done_blk, &[BlockArg::Value(min_v)]);
                                builder.switch_to_block(normal_blk);
                                let q = builder.ins().sdiv(li, ri);
                                builder.ins().jump(done_blk, &[BlockArg::Value(q)]);
                                builder.switch_to_block(done_blk);
                                out_p
                            }
                            ArithOp::Mod => {
                                let rhs_zero = builder.ins().icmp_imm_s(IntCC::Equal, ri, 0);
                                let l_min =
                                    builder
                                        .ins()
                                        .icmp_imm_s(IntCC::Equal, li, i64::from(i32::MIN));
                                let r_m1 = builder.ins().icmp_imm_s(IntCC::Equal, ri, -1);
                                let min_mod = builder.ins().band(l_min, r_m1);
                                let special = builder.ins().bor(rhs_zero, min_mod);
                                let safe_blk = builder.create_block();
                                let zero_blk = builder.create_block();
                                let done_blk = builder.create_block();
                                let out_p = builder.append_block_param(done_blk, types::I32);
                                builder.ins().brif(special, zero_blk, &[], safe_blk, &[]);
                                builder.switch_to_block(zero_blk);
                                let z = builder.ins().iconst(types::I32, 0);
                                builder.ins().jump(done_blk, &[BlockArg::Value(z)]);
                                builder.switch_to_block(safe_blk);
                                let r = builder.ins().srem(li, ri);
                                builder.ins().jump(done_blk, &[BlockArg::Value(r)]);
                                builder.switch_to_block(done_blk);
                                out_p
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::I32);
            }

            // --- F64 arithmetic ---
            Op::ArithF64 { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let lf = self.unbox_to_f64(builder, lv, lr);
                let res = match op {
                    ArithOp::Neg => builder.ins().fneg(lf),
                    ArithOp::Add | ArithOp::Sub | ArithOp::Mul | ArithOp::Div | ArithOp::Mod => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let rf = self.unbox_to_f64(builder, rv, rr);
                        match op {
                            ArithOp::Add => builder.ins().fadd(lf, rf),
                            ArithOp::Sub => builder.ins().fsub(lf, rf),
                            ArithOp::Mul => builder.ins().fmul(lf, rf),
                            ArithOp::Div => builder.ins().fdiv(lf, rf),
                            ArithOp::Mod => {
                                let fn_ptr = builder.ins().load(
                                    self.ptr_ty,
                                    MemFlagsData::trusted().with_readonly(),
                                    self.helpers_ptr,
                                    offset_of!(JitHelpers, float_mod) as i32,
                                );
                                let call = builder.ins().call_indirect(
                                    self.float_mod_sig,
                                    fn_ptr,
                                    &[lf, rf],
                                );
                                builder.inst_results(call)[0]
                            }
                            ArithOp::Neg => return false,
                        }
                    }
                };
                self.set_val(id, res, Repr::F64);
            }

            // --- Bitwise I32 ops (shift counts masked `& 31` per JS spec) ---
            Op::BitI32 { op, lhs, rhs } => {
                let Some((lv, lr)) = self.get_val(*lhs) else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let res = match op {
                    BitOp::Not => builder.ins().bnot(li),
                    BitOp::And | BitOp::Or | BitOp::Xor | BitOp::Shl | BitOp::Shr | BitOp::UShr => {
                        let Some(rhs_id) = rhs else {
                            return false;
                        };
                        let Some((rv, rr)) = self.get_val(*rhs_id) else {
                            return false;
                        };
                        let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                        match op {
                            BitOp::And => builder.ins().band(li, ri),
                            BitOp::Or => builder.ins().bor(li, ri),
                            BitOp::Xor => builder.ins().bxor(li, ri),
                            BitOp::Shl => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ishl(li, sh)
                            }
                            BitOp::Shr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().sshr(li, sh)
                            }
                            BitOp::UShr => {
                                let sh = builder.ins().band_imm_u(ri, 31);
                                builder.ins().ushr(li, sh)
                            }
                            BitOp::Not => return false,
                        }
                    }
                };
                let out_repr = if *op == BitOp::UShr {
                    Repr::U32
                } else {
                    Repr::I32
                };
                self.set_val(id, res, out_repr);
            }

            // --- Comparisons ---
            Op::CmpI32 { kind, lhs, rhs } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                let cc = match kind {
                    CmpKind::Lt => IntCC::SignedLessThan,
                    CmpKind::Le => IntCC::SignedLessThanOrEqual,
                    CmpKind::Gt => IntCC::SignedGreaterThan,
                    CmpKind::Ge => IntCC::SignedGreaterThanOrEqual,
                    CmpKind::Eq | CmpKind::StrictEq => IntCC::Equal,
                    CmpKind::Ne | CmpKind::StrictNe => IntCC::NotEqual,
                };
                let b = builder.ins().icmp(cc, li, ri);
                self.set_val(id, b, Repr::Bool);
            }
            Op::CmpF64 { kind, lhs, rhs } => {
                let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                else {
                    return false;
                };
                let lf = self.unbox_to_f64(builder, lv, lr);
                let rf = self.unbox_to_f64(builder, rv, rr);
                let cc = match kind {
                    CmpKind::Lt => FloatCC::LessThan,
                    CmpKind::Le => FloatCC::LessThanOrEqual,
                    CmpKind::Gt => FloatCC::GreaterThan,
                    CmpKind::Ge => FloatCC::GreaterThanOrEqual,
                    CmpKind::Eq | CmpKind::StrictEq => FloatCC::Equal,
                    CmpKind::Ne | CmpKind::StrictNe => FloatCC::NotEqual,
                };
                let b = builder.ins().fcmp(cc, lf, rf);
                self.set_val(id, b, Repr::Bool);
            }
            Op::LoadConstStr { const_idx } => {
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, load_const_str) as i32,
                );
                let idx_v = builder.ins().iconst(types::I32, i64::from(*const_idx));
                let call = builder.ins().call_indirect(
                    self.get_global_sig,
                    fn_ptr,
                    &[self.ctx_ptr, idx_v],
                );
                let raw = builder.inst_results(call)[0];
                self.set_val(id, raw, Repr::Boxed);
            }
            Op::CheckCallee {
                callee,
                proto_id,
                frame,
            } => {
                let Some((cv, cr)) = self.get_val(*callee) else {
                    return false;
                };
                let cb = self.box_to_i64(builder, cv, cr);
                let prefix = builder.ins().ushr_imm_u(cb, 32);
                let fn_pref = builder.ins().iconst(types::I64, FUNCTION_HANDLE_PREFIX);
                let is_fn = builder.ins().icmp(IntCC::Equal, prefix, fn_pref);
                let cell_off = builder.ins().ireduce(types::I32, cb);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let hdr_ok = builder.ins().band(is_fn, off_nz);
                self.emit_deopt_unless(builder, hdr_ok, *frame);

                let fn_hdr = self.emit_arena_hdr(builder, cell_off);
                let actual_pid = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
                let pid_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, actual_pid, i64::from(*proto_id));
                let fn_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
                let direct_bit = builder
                    .ins()
                    .band_imm_s(fn_flags, i64::from(FN_FLAG_DIRECT.bits()));
                let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
                let fn_state = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    fn_hdr,
                    FN_STATE_OFFSET,
                );
                let fn_realm = builder
                    .ins()
                    .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
                let ctx_realm = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let same_realm = builder.ins().icmp(IntCC::Equal, fn_realm, ctx_realm);
                let ok = builder.ins().band(pid_ok, is_direct);
                let ok = builder.ins().band(ok, same_realm);
                self.emit_deopt_unless(builder, ok, *frame);
                self.set_val(id, cb, Repr::Boxed);
            }
            Op::CheckIterationIntact { frame } => {
                let ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.ctx_ptr,
                    offset_of!(JitContext, iteration_intact_ptr) as i32,
                );
                let ptr_bad = builder.ins().icmp_imm_s(IntCC::Equal, ptr, 0);
                self.emit_deopt_if(builder, ptr_bad, *frame);
                let flag = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), ptr, 0);
                let want_mask =
                    i64::from(crate::vm::Vm::ITER_INTACT_ARRAY | crate::vm::Vm::ITER_INTACT_STRING);
                let intact_bits = builder.ins().band_imm_s(flag, want_mask);
                let not_intact = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, intact_bits, want_mask);
                self.emit_deopt_if(builder, not_intact, *frame);
                let true_v = builder.ins().iconst(types::I8, 1);
                self.set_val(id, true_v, Repr::Bool);
            }
            Op::CheckFnApplyIntact { callee, frame } => {
                let Some((cv, cr)) = self.get_val(*callee) else {
                    return false;
                };
                let cb = self.box_to_i64(builder, cv, cr);
                let fn_apply_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, fn_apply_bits) as i32,
                );
                let apply_intact = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_apply_bits, 0);
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(cb, 32);
                let fn_pref = builder.ins().iconst(types::I64, FUNCTION_HANDLE_PREFIX);
                let is_fn = builder.ins().icmp(IntCC::Equal, prefix, fn_pref);
                let cell_off = builder.ins().ireduce(types::I32, cb);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let hdr_ok = builder.ins().band(apply_intact, arena_ok);
                let hdr_ok = builder.ins().band(hdr_ok, is_fn);
                let hdr_ok = builder.ins().band(hdr_ok, off_nz);
                self.emit_deopt_unless(builder, hdr_ok, *frame);

                let fn_hdr = self.emit_arena_hdr(builder, cell_off);
                let fn_proto_h = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 8);
                let fn_props_h = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    fn_hdr,
                    FN_PROTOTYPE_OFFSET + 4,
                );
                let no_proto_override = builder.ins().icmp_imm_s(IntCC::Equal, fn_proto_h, 0);
                let no_own_props = builder.ins().icmp_imm_s(IntCC::Equal, fn_props_h, 0);
                let clean_apply = builder.ins().band(no_proto_override, no_own_props);
                self.emit_deopt_unless(builder, clean_apply, *frame);
                self.set_val(id, cb, Repr::Boxed);
            }
            Op::CheckArrayMethod {
                callee,
                builtin_id,
                frame,
            } => {
                let Some((cv, cr)) = self.get_val(*callee) else {
                    return false;
                };
                let cb = self.box_to_i64(builder, cv, cr);
                let off =
                    (offset_of!(JitContext, builtin_fn_bits) + usize::from(*builtin_id) * 8) as i32;
                let expected =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), self.ctx_ptr, off);
                let mismatch = builder.ins().icmp(IntCC::NotEqual, cb, expected);
                self.emit_deopt_if(builder, mismatch, *frame);
                self.set_val(id, cb, Repr::Boxed);
            }
            Op::CheckArrayProtoMethod {
                arr,
                name_idx,
                ic_idx,
                builtin_id,
                mono_proto,
                frame,
            } => {
                let Some((av, ar)) = self.get_val(*arr) else {
                    return false;
                };
                let ab = self.box_to_i64(builder, av, ar);
                let arr_hdr_blk = builder.create_block();
                let proto_ok_blk = builder.create_block();
                let chk_blk = builder.create_block();
                let res_param = builder.append_block_param(chk_blk, types::I64);
                let done_blk = builder.create_block();
                let fail_blk = builder.create_block();
                builder.set_cold_block(fail_blk);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ab, 32);
                let is_arr = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                let cell_off = builder.ins().ireduce(types::I32, ab);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let arr_ok = builder.ins().band(arena_ok, is_arr);
                let arr_ok = builder.ins().band(arr_ok, off_nz);
                builder.ins().brif(arr_ok, arr_hdr_blk, &[], fail_blk, &[]);

                builder.switch_to_block(arr_hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags_mem = MemFlagsData::trusted();
                let shape = builder.ins().load(types::I32, flags_mem, hdr, 0);
                let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                let inline_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);
                let is_inline = builder.ins().icmp(IntCC::Equal, shape, inline_tag);
                let shape_ok = builder.ins().bor(is_vec, is_inline);

                let recv_proto = builder.ins().load(types::I32, flags_mem, hdr, 8);
                let alloc_base = offset_of!(JitContext, alloc);
                let arr_proto_64 = builder.ins().load(
                    types::I64,
                    flags_mem,
                    self.ctx_ptr,
                    (alloc_base + offset_of!(JitAllocState, array_proto)) as i32,
                );
                let arr_proto_32 = builder.ins().ireduce(types::I32, arr_proto_64);
                let ap_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_proto_32, 0);
                let proto_is_default = builder.ins().icmp_imm_s(IntCC::Equal, recv_proto, 0);
                let proto_is_arr = builder.ins().icmp(IntCC::Equal, recv_proto, arr_proto_32);
                let proto_eq = builder.ins().bor(proto_is_default, proto_is_arr);
                let ap_len_ptr = builder.ins().load(
                    self.ptr_ty,
                    flags_mem,
                    self.ctx_ptr,
                    offset_of!(JitContext, array_props_len_ptr) as i32,
                );
                let ap_len = builder.ins().load(types::I64, flags_mem, ap_len_ptr, 0);
                let no_arr_props = builder.ins().icmp_imm_s(IntCC::Equal, ap_len, 0);
                let op_clean = builder.ins().load(
                    types::I32,
                    flags_mem,
                    self.ctx_ptr,
                    offset_of!(JitContext, object_proto_clean) as i32,
                );
                let op_clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, op_clean, 0);
                let hdr_ok = builder.ins().band(shape_ok, ap_nz);
                let hdr_ok = builder.ins().band(hdr_ok, proto_eq);
                let hdr_ok = builder.ins().band(hdr_ok, no_arr_props);
                let hdr_ok = builder.ins().band(hdr_ok, op_clean_ok);
                builder.ins().brif(hdr_ok, proto_ok_blk, &[], fail_blk, &[]);

                builder.switch_to_block(proto_ok_blk);
                if let Some((holder_idx, proto_shape, holder_slot)) = *mono_proto {
                    let h_off = builder.ins().iconst(types::I32, i64::from(holder_idx));
                    let h_match = builder.ins().icmp(IntCC::Equal, arr_proto_32, h_off);
                    let h_hdr = self.emit_arena_hdr(builder, h_off);
                    let h_flags = builder.ins().load(types::I8, flags_mem, h_hdr, 7);
                    let h_dict = builder
                        .ins()
                        .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                    let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                    let h_shape = builder.ins().load(types::I32, flags_mem, h_hdr, 0);
                    let want_h_shape = builder.ins().iconst(types::I32, i64::from(proto_shape));
                    let h_shape_ok = builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                    let h_len = builder.ins().load(
                        types::I32,
                        flags_mem,
                        h_hdr,
                        (16 + INLINE_PROP_SLOTS * 8) as i32,
                    );
                    let h_slot_ok = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThan,
                        h_len,
                        i64::from(holder_slot),
                    );
                    let h_ok = builder.ins().band(h_match, h_not_dict);
                    let h_ok = builder.ins().band(h_ok, h_shape_ok);
                    let h_ok = builder.ins().band(h_ok, h_slot_ok);
                    let load_blk = builder.create_block();
                    builder.ins().brif(h_ok, load_blk, &[], fail_blk, &[]);

                    builder.switch_to_block(load_blk);
                    let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                        builder,
                        h_off,
                        h_hdr,
                        holder_slot,
                        fail_blk,
                    );
                    let loaded = builder
                        .ins()
                        .load(types::I64, flags_mem, slot_hdr, slot_off);
                    builder.ins().jump(chk_blk, &[BlockArg::Value(loaded)]);
                } else {
                    self.flush_promoted_globals(builder);
                    self.flush_fuel(builder);
                    self.store_resume_pc_for_frame(builder, *frame);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, get_prop) as i32,
                    );
                    let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                    let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                    let old_pid = self.emit_fast_call_save_proto_id(builder);
                    let call = builder.ins().call_indirect(
                        self.get_prop_sig,
                        fn_ptr,
                        &[self.ctx_ptr, ab, n_v, ic_v],
                    );
                    let res = builder.inst_results(call)[0];
                    self.emit_fast_call_restore_proto_id(builder, old_pid);
                    self.reload_promoted_globals(builder, *frame);
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        chk_blk,
                        &[BlockArg::Value(res)],
                    );
                }

                builder.switch_to_block(chk_blk);
                let off =
                    (offset_of!(JitContext, builtin_fn_bits) + usize::from(*builtin_id) * 8) as i32;
                let expected = builder.ins().load(types::I64, flags_mem, self.ctx_ptr, off);
                let method_eq = builder.ins().icmp(IntCC::Equal, res_param, expected);
                builder.ins().brif(method_eq, done_blk, &[], fail_blk, &[]);

                builder.switch_to_block(fail_blk);
                self.fill_cold_deopt_block_kind(builder, fail_blk, *frame, DeoptKind::Other);

                builder.switch_to_block(done_blk);
                self.set_val(id, ab, Repr::Boxed);
            }
            Op::CheckArraySpeciesOk { arr, frame } => {
                let Some((av, ar)) = self.get_val(*arr) else {
                    return false;
                };
                let ab = self.box_to_i64(builder, av, ar);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, array_species_ok) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.array_species_ok_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ab],
                );
                let ok_i32 = builder.inst_results(call)[0];
                let bad = builder.ins().icmp_imm_s(IntCC::Equal, ok_i32, 0);
                self.emit_deopt_if(builder, bad, *frame);
                self.set_val(id, ab, Repr::Boxed);
            }
            Op::CheckCollectionProtoMethod {
                recv,
                expected_kind,
                holder_idx,
                proto_shape,
                holder_slot,
                builtin_id,
                frame,
            } => {
                let Some((rv, rr)) = self.get_val(*recv) else {
                    return false;
                };
                let rb = self.box_to_i64(builder, rv, rr);
                let want_prefix = if *expected_kind == crate::value::HeapKind::Map as u8 {
                    MAP_HANDLE_PREFIX
                } else if *expected_kind == crate::value::HeapKind::WeakMap as u8 {
                    WEAKMAP_HANDLE_PREFIX
                } else {
                    SET_HANDLE_PREFIX
                };
                let hdr_blk = builder.create_block();
                let load_blk = builder.create_block();
                let done_blk = builder.create_block();
                let fail_blk = builder.create_block();
                builder.set_cold_block(fail_blk);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(rb, 32);
                let is_kind = builder.ins().icmp_imm_s(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, rb);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let ok0 = builder.ins().band(arena_ok, is_kind);
                let ok0 = builder.ins().band(ok0, off_nz);
                builder.ins().brif(ok0, hdr_blk, &[], fail_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let flags_mem = MemFlagsData::trusted();
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let r_shape = builder.ins().load(types::I32, flags_mem, hdr, 0);
                let no_own = if *expected_kind == crate::value::HeapKind::WeakMap as u8 {
                    // Own properties on `WeakMap` live in `vm.array_props`, not `hdr + 0`.
                    let props_len_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.ctx_ptr,
                        offset_of!(JitContext, array_props_len_ptr) as i32,
                    );
                    let props_len = builder.ins().load(types::I64, flags_mem, props_len_ptr, 0);
                    builder.ins().icmp_imm_s(IntCC::Equal, props_len, 0)
                } else {
                    builder.ins().icmp_imm_s(IntCC::Equal, r_shape, 0)
                };
                let r_proto = builder.ins().load(types::I32, flags_mem, hdr, 8);
                let h_off = builder.ins().iconst(types::I32, i64::from(*holder_idx));
                let proto_eq = if *expected_kind == crate::value::HeapKind::WeakMap as u8 {
                    // `wm_ctor` leaves `r_proto == 0` for default `WeakMap.prototype`.
                    let is_default = builder.ins().icmp_imm_s(IntCC::Equal, r_proto, 0);
                    let is_holder = builder.ins().icmp(IntCC::Equal, r_proto, h_off);
                    builder.ins().bor(is_default, is_holder)
                } else {
                    builder.ins().icmp(IntCC::Equal, r_proto, h_off)
                };

                let h_hdr = self.emit_arena_hdr(builder, h_off);
                let h_flags = builder.ins().load(types::I8, flags_mem, h_hdr, 7);
                let h_dict = builder
                    .ins()
                    .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                let h_shape = builder.ins().load(types::I32, flags_mem, h_hdr, 0);
                let want_h_shape = builder.ins().iconst(types::I32, i64::from(*proto_shape));
                let h_shape_ok = builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                let h_len = builder.ins().load(
                    types::I32,
                    flags_mem,
                    h_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let h_slot_ok = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    h_len,
                    i64::from(*holder_slot),
                );
                let h_ok = builder.ins().band(no_own, proto_eq);
                let h_ok = builder.ins().band(h_ok, h_not_dict);
                let h_ok = builder.ins().band(h_ok, h_shape_ok);
                let h_ok = builder.ins().band(h_ok, h_slot_ok);
                builder.ins().brif(h_ok, load_blk, &[], fail_blk, &[]);

                builder.switch_to_block(load_blk);
                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                    builder,
                    h_off,
                    h_hdr,
                    *holder_slot,
                    fail_blk,
                );
                let loaded = builder
                    .ins()
                    .load(types::I64, flags_mem, slot_hdr, slot_off);
                if *builtin_id == super::WEAKMAP_GET_BUILTIN_ID {
                    let expected = builder.ins().load(
                        types::I64,
                        flags_mem,
                        self.ctx_ptr,
                        offset_of!(JitContext, weakmap_get_bits) as i32,
                    );
                    let expected_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected, 0);
                    let method_eq = builder.ins().icmp(IntCC::Equal, loaded, expected);
                    let ok_final = builder.ins().band(expected_nz, method_eq);
                    builder.ins().brif(ok_final, done_blk, &[], fail_blk, &[]);
                } else {
                    let off = (offset_of!(JitContext, builtin_fn_bits)
                        + usize::from(*builtin_id) * 8) as i32;
                    let expected = builder.ins().load(types::I64, flags_mem, self.ctx_ptr, off);
                    let expected_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, expected, 0);
                    let method_eq = builder.ins().icmp(IntCC::Equal, loaded, expected);
                    let ok_final = builder.ins().band(expected_nz, method_eq);
                    builder.ins().brif(ok_final, done_blk, &[], fail_blk, &[]);
                }

                builder.switch_to_block(fail_blk);
                self.fill_cold_deopt_block_kind(builder, fail_blk, *frame, DeoptKind::Other);

                builder.switch_to_block(done_blk);
                if *builtin_id == super::WEAKMAP_GET_BUILTIN_ID {
                    self.set_val(id, loaded, Repr::Boxed);
                } else {
                    self.set_val(id, rb, Repr::Boxed);
                }
            }
            Op::CollectionCall {
                recv,
                arg0,
                arg1,
                builtin_id,
                frame,
            } => {
                let (Some((rv, rr)), Some((a0v, a0r))) = (self.get_val(*recv), self.get_val(*arg0))
                else {
                    return false;
                };
                let rb = self.box_to_i64(builder, rv, rr);
                let a0b = self.box_to_i64(builder, a0v, a0r);
                let flags_mem = MemFlagsData::trusted().with_readonly();
                let b_id = *builtin_id;
                let ret = if b_id == BuiltinId::MapGet.index() as u8 {
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.helpers_ptr,
                        offset_of!(JitHelpers, map_get) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        fn_ptr,
                        &[self.ctx_ptr, rb, a0b],
                    );
                    builder.inst_results(call)[0]
                } else if b_id == BuiltinId::MapHas.index() as u8 {
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.helpers_ptr,
                        offset_of!(JitHelpers, map_has) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        fn_ptr,
                        &[self.ctx_ptr, rb, a0b],
                    );
                    builder.inst_results(call)[0]
                } else if b_id == BuiltinId::SetHas.index() as u8 {
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.helpers_ptr,
                        offset_of!(JitHelpers, set_has) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        fn_ptr,
                        &[self.ctx_ptr, rb, a0b],
                    );
                    builder.inst_results(call)[0]
                } else if b_id == super::WEAKMAP_GET_BUILTIN_ID {
                    let _ = arg1;
                    let _ = frame;
                    // Inline open-addressed flat table probe; `CheckCollectionCall` has already
                    // verified that `recv` is a `HeapKind::WeakMap` and `WeakMap.prototype.get`
                    // is the intact built-in.
                    let probe_init_blk = builder.create_block();
                    let loop_hdr_blk = builder.create_block();
                    let idx_param = builder.append_block_param(loop_hdr_blk, types::I32);
                    let check_empty_blk = builder.create_block();
                    let next_blk = builder.create_block();
                    let done_blk = builder.create_block();
                    let out_param = builder.append_block_param(done_blk, types::I64);

                    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    let hi = builder.ins().ushr_imm_u(a0b, 48);
                    let is_handle = builder.ins().icmp_imm_s(IntCC::Equal, hi, 0xfffd);
                    builder.ins().brif(
                        is_handle,
                        probe_init_blk,
                        &[],
                        done_blk,
                        &[BlockArg::Value(undef)],
                    );

                    builder.switch_to_block(probe_init_blk);
                    let wm_cell = builder.ins().ireduce(types::I32, rb);
                    let wm_hdr = self.emit_arena_hdr(builder, wm_cell);
                    let entries_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        wm_hdr,
                        (crate::heap::arena_store::WEAKMAP_ENTRIES_PTR_OFFSET * 8) as i32,
                    );
                    let ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, entries_ptr, 0);
                    let mask = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        wm_hdr,
                        (crate::heap::arena_store::WEAKMAP_MASK_OFFSET * 8) as i32,
                    );
                    let key_cell = builder.ins().ireduce(types::I32, a0b);
                    let key_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, key_cell, 0);
                    let can_probe = builder.ins().band(ptr_nz, key_nz);
                    let mult = builder.ins().iconst(types::I32, i64::from(0x9e37_79b1_u32));
                    let h = builder.ins().imul(key_cell, mult);
                    let init_idx = builder.ins().band(h, mask);
                    builder.ins().brif(
                        can_probe,
                        loop_hdr_blk,
                        &[BlockArg::Value(init_idx)],
                        done_blk,
                        &[BlockArg::Value(undef)],
                    );

                    builder.switch_to_block(loop_hdr_blk);
                    let idx_ext = self.idx_to_ptr(builder, idx_param);
                    let slot_off = builder.ins().ishl_imm_s(idx_ext, 4);
                    let slot_ptr = builder.ins().iadd(entries_ptr, slot_off);
                    let k = builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), slot_ptr, 0);
                    let hit_val =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot_ptr, 8);
                    let is_hit = builder.ins().icmp(IntCC::Equal, k, key_cell);
                    builder.ins().brif(
                        is_hit,
                        done_blk,
                        &[BlockArg::Value(hit_val)],
                        check_empty_blk,
                        &[],
                    );

                    builder.switch_to_block(check_empty_blk);
                    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, k, 0);
                    builder.ins().brif(
                        is_empty,
                        done_blk,
                        &[BlockArg::Value(undef)],
                        next_blk,
                        &[],
                    );

                    builder.switch_to_block(next_blk);
                    let next_raw = builder.ins().iadd_imm_s(idx_param, 1);
                    let next_idx = builder.ins().band(next_raw, mask);
                    builder
                        .ins()
                        .jump(loop_hdr_blk, &[BlockArg::Value(next_idx)]);

                    builder.switch_to_block(done_blk);
                    out_param
                } else if b_id == BuiltinId::MapSet.index() as u8 {
                    let Some(a1_id) = arg1 else {
                        return false;
                    };
                    let Some((a1v, a1r)) = self.get_val(*a1_id) else {
                        return false;
                    };
                    let a1b = self.box_to_i64(builder, a1v, a1r);
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.helpers_ptr,
                        offset_of!(JitHelpers, map_set) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.ctx_val_3_sig,
                        fn_ptr,
                        &[self.ctx_ptr, rb, a0b, a1b],
                    );
                    let res = builder.inst_results(call)[0];
                    let ok_blk = builder.create_block();
                    self.emit_check_helper_error_to(builder, *frame, ok_blk, &[]);
                    builder.switch_to_block(ok_blk);
                    if self.has_fuel_limit {
                        self.reload_fuel(builder);
                    }
                    res
                } else if b_id == BuiltinId::SetAdd.index() as u8 {
                    if self.has_fuel_limit {
                        self.flush_fuel(builder);
                    }
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        flags_mem,
                        self.helpers_ptr,
                        offset_of!(JitHelpers, set_add) as i32,
                    );
                    let call = builder.ins().call_indirect(
                        self.array_push_one_sig,
                        fn_ptr,
                        &[self.ctx_ptr, rb, a0b],
                    );
                    let res = builder.inst_results(call)[0];
                    let ok_blk = builder.create_block();
                    self.emit_check_helper_error_to(builder, *frame, ok_blk, &[]);
                    builder.switch_to_block(ok_blk);
                    if self.has_fuel_limit {
                        self.reload_fuel(builder);
                    }
                    res
                } else {
                    return false;
                };
                self.set_val(id, ret, Repr::Boxed);
            }
            Op::ArrayNewDense { cap, frame } => {
                let Some((cv, cr)) = self.get_val(*cap) else {
                    return false;
                };
                let cap_i32 = self.convert_repr(builder, cv, cr, Repr::I32);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, array_new_dense) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.get_global_sig,
                    fn_ptr,
                    &[self.ctx_ptr, cap_i32],
                );
                let arr_bits = builder.inst_results(call)[0];
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, arr_bits, TAG_EMPTY);
                self.emit_deopt_if(builder, is_empty, *frame);
                self.set_val(id, arr_bits, Repr::Boxed);
            }
            Op::ArrayPushOne { arr, val, frame } => {
                let (Some((av, ar)), Some((vv, vr))) = (self.get_val(*arr), self.get_val(*val))
                else {
                    return false;
                };
                let ab = self.box_to_i64(builder, av, ar);
                let vb = self.box_to_i64(builder, vv, vr);

                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let kind_blk = builder.create_block();
                let cap_blk = builder.create_block();
                let store_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                // Inline fast path matching `emit_inline_array_push_fast` in `cranelift.rs`.
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ab, 32);
                let is_arr = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, ARRAY_HANDLE_PREFIX);
                let cell_off = builder.ins().ireduce(types::I32, ab);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let proto_clean = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, object_proto_clean) as i32,
                );
                let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
                let arr_ok = builder.ins().band(arena_ok, is_arr);
                let arr_ok = builder.ins().band(arr_ok, off_nz);
                let arr_ok = builder.ins().band(arr_ok, clean_ok);
                builder.ins().brif(arr_ok, kind_blk, &[], slow_blk, &[]);

                builder.switch_to_block(kind_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags_mem = MemFlagsData::trusted();
                let shape = builder.ins().load(types::I32, flags_mem, hdr, 0);
                let inline_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                let shape_ok = builder.ins().icmp(IntCC::Equal, shape, inline_tag);

                let flag_mask = ARRAY_FLAG_INLINE
                    .with(CellFlags::EXTENSIBLE)
                    .with(CellFlags::FROZEN)
                    .with(CellFlags::DICT_MODE)
                    .bits();
                let flag_want = ARRAY_FLAG_INLINE.with(CellFlags::EXTENSIBLE).bits();
                let cell_flags = builder.ins().load(types::I8, flags_mem, hdr, 7);
                let mask_v = builder.ins().iconst(types::I8, i64::from(flag_mask));
                let want_v = builder.ins().iconst(types::I8, i64::from(flag_want));
                let masked = builder.ins().band(cell_flags, mask_v);
                let flags_ok = builder.ins().icmp(IntCC::Equal, masked, want_v);

                let sc = builder.ins().load(types::I8, flags_mem, hdr, 6);
                let class_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, sc, 3);
                let hdr_ok = builder.ins().band(shape_ok, flags_ok);
                let hdr_ok = builder.ins().band(hdr_ok, class_ok);
                builder.ins().brif(hdr_ok, cap_blk, &[], slow_blk, &[]);

                builder.switch_to_block(cap_blk);
                let sc_i32 = builder.ins().uextend(types::I32, sc);
                let sc_x2 = builder.ins().ishl_imm_s(sc_i32, 1);
                let cap = builder.ins().iadd_imm_s(sc_x2, 2);
                let len = builder.ins().load(types::I32, flags_mem, hdr, 12);
                let has_cap = builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);
                builder.ins().brif(has_cap, store_blk, &[], slow_blk, &[]);

                builder.switch_to_block(store_blk);
                let idx_ptr = if self.ptr_ty == types::I32 {
                    len
                } else {
                    builder.ins().uextend(self.ptr_ty, len)
                };
                let byte_off = builder.ins().ishl_imm_s(idx_ptr, 3);
                let slot_addr = builder.ins().iadd(hdr, byte_off);
                builder.ins().store(flags_mem, vb, slot_addr, 16);
                let new_len = builder.ins().iadd_imm_s(len, 1);
                builder.ins().store(flags_mem, new_len, hdr, 12);
                self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                let new_len_boxed = self.box_i32(builder, new_len);
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(new_len_boxed)]);

                builder.switch_to_block(slow_blk);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, array_push_one) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.array_push_one_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ab, vb],
                );
                let res = builder.inst_results(call)[0];
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, res, TAG_EMPTY);
                self.emit_deopt_if(builder, is_empty, *frame);
                builder.ins().jump(done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::StoreCtx {
                depth,
                slot,
                val,
                frame,
            } => {
                let Some((vv, vr)) = self.get_val(*val) else {
                    return false;
                };
                let vb = self.box_to_i64(builder, vv, vr);
                let ctx_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, context_bits) as i32,
                );
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let bits_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ctx_bits, 0);
                let start_ok = builder.ins().band(arena_ok, bits_ok);
                self.emit_deopt_unless(builder, start_ok, *frame);

                let mut cur_off = builder.ins().ireduce(types::I32, ctx_bits);
                let cur_bad = builder.ins().icmp_imm_s(IntCC::Equal, cur_off, 0);
                self.emit_deopt_if(builder, cur_bad, *frame);

                for _ in 0..*depth {
                    let hdr = self.emit_arena_hdr(builder, cur_off);
                    let parent_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let p_bad = builder.ins().icmp_imm_s(IntCC::Equal, parent_off, 0);
                    self.emit_deopt_if(builder, p_bad, *frame);
                    cur_off = parent_off;
                }

                let ctx_hdr = self.emit_arena_hdr(builder, cur_off);
                let ctx_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                let slot_bad = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThanOrEqual,
                    ctx_len,
                    i64::from(*slot),
                );
                self.emit_deopt_if(builder, slot_bad, *frame);

                builder.ins().store(
                    MemFlagsData::trusted(),
                    vb,
                    ctx_hdr,
                    (16 + u32::from(*slot) * 8) as i32,
                );
                self.emit_arena_write_barrier(builder, cur_off, ctx_hdr, vb);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::StoreCtxChecked {
                depth,
                slot,
                val,
                pc,
                frame,
            } => {
                let Some((vv, vr)) = self.get_val(*val) else {
                    return false;
                };
                let vb = self.box_to_i64(builder, vv, vr);
                let ctx_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, context_bits) as i32,
                );
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let bits_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ctx_bits, 0);
                let start_ok = builder.ins().band(arena_ok, bits_ok);
                self.emit_deopt_unless(builder, start_ok, *frame);

                let mut cur_off = builder.ins().ireduce(types::I32, ctx_bits);
                let cur_bad = builder.ins().icmp_imm_s(IntCC::Equal, cur_off, 0);
                self.emit_deopt_if(builder, cur_bad, *frame);

                for _ in 0..*depth {
                    let hdr = self.emit_arena_hdr(builder, cur_off);
                    let parent_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let p_bad = builder.ins().icmp_imm_s(IntCC::Equal, parent_off, 0);
                    self.emit_deopt_if(builder, p_bad, *frame);
                    cur_off = parent_off;
                }

                let ctx_hdr = self.emit_arena_hdr(builder, cur_off);
                let ctx_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                let slot_bad = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThanOrEqual,
                    ctx_len,
                    i64::from(*slot),
                );
                self.emit_deopt_if(builder, slot_bad, *frame);

                let slot_off = (16 + u32::from(*slot) * 8) as i32;
                let existing =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), ctx_hdr, slot_off);
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, existing, TAG_EMPTY);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let store_blk = builder.create_block();
                let done_blk = builder.create_block();
                builder.ins().brif(is_empty, slow_blk, &[], store_blk, &[]);

                builder.switch_to_block(store_blk);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), vb, ctx_hdr, slot_off);
                self.emit_arena_write_barrier(builder, cur_off, ctx_hdr, vb);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(slow_blk);
                let _ = self.emit_bytecode_op_inner(builder, *pc, None, *frame);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::CmpBoxed {
                kind,
                lhs,
                rhs,
                frame,
            } => match kind {
                CmpKind::StrictEq | CmpKind::StrictNe => {
                    let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                    else {
                        return false;
                    };
                    let lb = self.box_to_i64(builder, lv, lr);
                    let rb = self.box_to_i64(builder, rv, rr);
                    let is_eq = self.emit_strict_eq_boxed(builder, lb, rb);
                    let res = if matches!(kind, CmpKind::StrictNe) {
                        builder.ins().bxor_imm_u(is_eq, 1)
                    } else {
                        is_eq
                    };
                    self.set_val(id, res, Repr::Bool);
                }
                CmpKind::Eq | CmpKind::Ne => {
                    let (Some((lv, lr)), Some((rv, rr))) = (self.get_val(*lhs), self.get_val(*rhs))
                    else {
                        return false;
                    };
                    let lb = self.box_to_i64(builder, lv, lr);
                    let rb = self.box_to_i64(builder, rv, rr);
                    let done_blk = builder.create_block();
                    let out_p = builder.append_block_param(done_blk, types::I8);
                    let check_same_kind_blk = builder.create_block();
                    let same_kind_blk = builder.create_block();
                    let deopt_blk = builder.create_block();
                    builder.set_cold_block(deopt_blk);

                    let l_is_null = builder.ins().icmp_imm_s(IntCC::Equal, lb, TAG_NULL);
                    let l_is_undef = builder.ins().icmp_imm_s(IntCC::Equal, lb, TAG_UNDEFINED);
                    let l_is_nullish = builder.ins().bor(l_is_null, l_is_undef);
                    let r_is_null = builder.ins().icmp_imm_s(IntCC::Equal, rb, TAG_NULL);
                    let r_is_undef = builder.ins().icmp_imm_s(IntCC::Equal, rb, TAG_UNDEFINED);
                    let r_is_nullish = builder.ins().bor(r_is_null, r_is_undef);
                    let either_nullish = builder.ins().bor(l_is_nullish, r_is_nullish);
                    let both_nullish = builder.ins().band(l_is_nullish, r_is_nullish);
                    builder.ins().brif(
                        either_nullish,
                        done_blk,
                        &[BlockArg::Value(both_nullish)],
                        check_same_kind_blk,
                        &[],
                    );

                    builder.switch_to_block(check_same_kind_blk);
                    let l_is_num = {
                        let li = self.is_int(builder, lb);
                        let lf = self.is_f64(builder, lb);
                        builder.ins().bor(li, lf)
                    };
                    let r_is_num = {
                        let ri = self.is_int(builder, rb);
                        let rf = self.is_f64(builder, rb);
                        builder.ins().bor(ri, rf)
                    };
                    let both_num = builder.ins().band(l_is_num, r_is_num);
                    let l_is_bool = self.is_bool(builder, lb);
                    let r_is_bool = self.is_bool(builder, rb);
                    let both_bool = builder.ins().band(l_is_bool, r_is_bool);
                    let lp = builder.ins().ushr_imm_u(lb, 32);
                    let rp = builder.ins().ushr_imm_u(rb, 32);
                    let str_pref = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                    let l_is_str = builder.ins().icmp(IntCC::Equal, lp, str_pref);
                    let r_is_str = builder.ins().icmp(IntCC::Equal, rp, str_pref);
                    let both_str = builder.ins().band(l_is_str, r_is_str);
                    let same_kind = builder.ins().bor(both_num, both_bool);
                    let same_kind = builder.ins().bor(same_kind, both_str);
                    builder
                        .ins()
                        .brif(same_kind, same_kind_blk, &[], deopt_blk, &[]);

                    builder.switch_to_block(same_kind_blk);
                    let eq = self.emit_strict_eq_boxed(builder, lb, rb);
                    builder.ins().jump(done_blk, &[BlockArg::Value(eq)]);

                    builder.switch_to_block(deopt_blk);
                    let always = builder.ins().iconst(types::I8, 1);
                    self.emit_deopt_if(builder, always, *frame);
                    let false_i8 = builder.ins().iconst(types::I8, 0);
                    builder.ins().jump(done_blk, &[BlockArg::Value(false_i8)]);

                    builder.switch_to_block(done_blk);
                    let res = if matches!(kind, CmpKind::Ne) {
                        builder.ins().bxor_imm_u(out_p, 1)
                    } else {
                        out_p
                    };
                    self.set_val(id, res, Repr::Bool);
                }
                _ => {
                    let dst = self.graph.pc_dst.get(inst_pc as usize).copied().flatten();
                    self.emit_bytecode_op(builder, id, inst_pc, dst, *frame, result_repr);
                }
            },
            Op::Truthy(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let b = match repr {
                    Repr::Bool => v,
                    Repr::I32 | Repr::U32 => builder.ins().icmp_imm_s(IntCC::NotEqual, v, 0),
                    Repr::F64 => {
                        let zero = builder.ins().f64const(0.0);
                        let ne_zero = builder.ins().fcmp(FloatCC::NotEqual, v, zero);
                        let not_nan = builder.ins().fcmp(FloatCC::Equal, v, v);
                        builder.ins().band(ne_zero, not_nan)
                    }
                    Repr::Boxed => self.emit_is_truthy(builder, v),
                };
                self.set_val(id, b, Repr::Bool);
            }
            Op::NotBool(src) => {
                let Some((v, repr)) = self.get_val(*src) else {
                    return false;
                };
                let b = self.convert_repr(builder, v, repr, Repr::Bool);
                let neg = builder.ins().bxor_imm_u(b, 1);
                self.set_val(id, neg, Repr::Bool);
            }

            // --- Globals & closure context ---
            Op::GetGlobalDirect {
                lex_slot,
                var_slot_idx,
                var_struct_epoch,
                var_dict_idx,
                frame,
            } => {
                let deopt_blk = builder.create_block();
                let load_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                builder.set_cold_block(deopt_blk);

                let realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted().with_readonly(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);

                if *lex_slot != u32::MAX {
                    let lex_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, global_lex_ptr) as i32,
                    );
                    let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
                    let lex_len = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, global_lex_len) as i32,
                    );
                    let slot_c = builder.ins().iconst(types::I32, i64::from(*lex_slot));
                    let lex_ib = builder.ins().icmp(IntCC::UnsignedLessThan, slot_c, lex_len);
                    let ok = builder.ins().band(is_realm0, lex_ptr_ok);
                    let ok = builder.ins().band(ok, lex_ib);
                    let cell_chk_blk = builder.create_block();
                    builder.ins().brif(ok, cell_chk_blk, &[], deopt_blk, &[]);

                    builder.switch_to_block(cell_chk_blk);
                    let off = (u64::from(*lex_slot) << 4) as i64;
                    let cell_ptr = builder.ins().iadd_imm_s(lex_ptr, off);
                    let init_b = builder.ins().load(
                        types::I8,
                        MemFlagsData::trusted(),
                        cell_ptr,
                        offset_of!(GlobalLexCell, initialized) as i32,
                    );
                    let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, init_b, 0);
                    builder.ins().brif(is_init, load_blk, &[], deopt_blk, &[]);

                    builder.switch_to_block(load_blk);
                    let val = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        cell_ptr,
                        offset_of!(GlobalLexCell, value_bits) as i32,
                    );
                    builder.ins().jump(done_blk, &[BlockArg::Value(val)]);
                } else {
                    let struct_epoch_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, global_struct_epoch_ptr) as i32,
                    );
                    let cur_se = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        struct_epoch_ptr,
                        0,
                    );
                    let se_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_se, 0);
                    let exp_se = builder.ins().iconst(types::I64, *var_struct_epoch as i64);
                    let se_eq = builder.ins().icmp(IntCC::Equal, cur_se, exp_se);
                    let ok = builder.ins().band(is_realm0, se_nz);
                    let ok = builder.ins().band(ok, se_eq);

                    if *var_slot_idx != u32::MAX {
                        let arena_ok =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                        let slot_ok = builder.ins().band(ok, arena_ok);
                        let gt_blk = builder.create_block();
                        builder.ins().brif(slot_ok, gt_blk, &[], deopt_blk, &[]);

                        builder.switch_to_block(gt_blk);
                        let gt_bits = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, global_this_bits) as i32,
                        );
                        let cell_off = builder.ins().ireduce(types::I32, gt_bits);
                        let hdr = self.emit_arena_hdr(builder, cell_off);
                        if (*var_slot_idx as usize) < INLINE_PROP_SLOTS {
                            let val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                hdr,
                                16 + (*var_slot_idx as i32) * 8,
                            );
                            builder.ins().jump(done_blk, &[BlockArg::Value(val)]);
                        } else {
                            let ov =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                            let ov_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                            let ov_blk = builder.create_block();
                            builder.ins().brif(ov_nz, ov_blk, &[], deopt_blk, &[]);

                            builder.switch_to_block(ov_blk);
                            let ov_hdr = self.emit_arena_hdr(builder, ov);
                            let ov_len =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                            let ov_idx = *var_slot_idx - INLINE_PROP_SLOTS as u32;
                            let ov_idx_c = builder.ins().iconst(types::I32, i64::from(ov_idx));
                            let ov_ib =
                                builder
                                    .ins()
                                    .icmp(IntCC::UnsignedLessThan, ov_idx_c, ov_len);
                            builder.ins().brif(ov_ib, load_blk, &[], deopt_blk, &[]);

                            builder.switch_to_block(load_blk);
                            let val = builder.ins().load(
                                types::I64,
                                MemFlagsData::trusted(),
                                ov_hdr,
                                24 + (ov_idx as i32) * 8,
                            );
                            builder.ins().jump(done_blk, &[BlockArg::Value(val)]);
                        }
                        if (*var_slot_idx as usize) < INLINE_PROP_SLOTS {
                            builder.switch_to_block(load_blk);
                            let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                            builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);
                        }
                    } else if *var_dict_idx != u32::MAX {
                        let dict_check_blk = builder.create_block();
                        builder.ins().brif(ok, dict_check_blk, &[], deopt_blk, &[]);

                        builder.switch_to_block(dict_check_blk);
                        let dict_ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, global_dict_entries_ptr) as i32,
                        );
                        let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
                        let dict_len = builder.ins().load(
                            types::I32,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, global_dict_entries_len) as i32,
                        );
                        let idx_c = builder.ins().iconst(types::I32, i64::from(*var_dict_idx));
                        let dict_ib = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, dict_len);
                        let dict_ok = builder.ins().band(dict_ptr_ok, dict_ib);
                        builder.ins().brif(dict_ok, load_blk, &[], deopt_blk, &[]);

                        builder.switch_to_block(load_blk);
                        let off = u64::from(*var_dict_idx)
                            .saturating_mul(crate::heap::DictProperties::ENTRY_STRIDE as u64)
                            .saturating_add(crate::heap::DictProperties::ENTRY_VALUE_OFFSET as u64)
                            as i64;
                        let entry_ptr = builder.ins().iadd_imm_s(dict_ptr, off);
                        let val =
                            builder
                                .ins()
                                .load(types::I64, MemFlagsData::trusted(), entry_ptr, 0);
                        builder.ins().jump(done_blk, &[BlockArg::Value(val)]);
                    } else {
                        builder.ins().jump(deopt_blk, &[]);
                        builder.switch_to_block(load_blk);
                        let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                        builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);
                    }
                }

                builder.switch_to_block(deopt_blk);
                let always = builder.ins().iconst(types::I8, 1);
                self.emit_deopt_if(builder, always, *frame);
                let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetGlobal {
                name_idx,
                allow_missing_for_typeof: false,
                ..
            } if self
                .active_promoted_globals
                .iter()
                .any(|pg| pg.name_idx == *name_idx && pg.body_set.contains(&self.cur_bb)) =>
            {
                let Some(pg) = self
                    .active_promoted_globals
                    .iter()
                    .find(|pg| pg.name_idx == *name_idx && pg.body_set.contains(&self.cur_bb))
                else {
                    return false;
                };
                let fval = builder.use_var(pg.val_var);
                self.set_val(id, fval, Repr::F64);
            }
            Op::GetGlobal {
                name_idx,
                allow_missing_for_typeof: false,
                ..
            } if self
                .active_promoted_global_this_gets
                .iter()
                .any(|(g, bs)| *g == *name_idx && bs.contains(&self.cur_bb)) =>
            {
                let gt_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_this_bits) as i32,
                );
                self.set_val(id, gt_bits, Repr::Boxed);
            }
            Op::GetGlobal {
                name_idx,
                allow_missing_for_typeof,
                frame,
            } => {
                if let Some(spec) = self.self_global_spec
                    && spec.name_idx == *name_idx
                {
                    self.self_global_vals.insert(id);
                    let dummy = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    self.set_val(id, dummy, Repr::Boxed);
                    return true;
                }
                let deopt_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let lex_probe_blk = builder.create_block();
                let lex_cell_blk = builder.create_block();
                let lex_hit_blk = builder.create_block();
                let check_var_blk = builder.create_block();
                let var_arena_blk = builder.create_block();
                let var_dict_blk = builder.create_block();
                builder.set_cold_block(var_dict_blk);
                let var_dict_addr_blk = builder.create_block();
                builder.set_cold_block(var_dict_addr_blk);
                let var_hit_blk = builder.create_block();
                let var_ptr_param = builder.append_block_param(var_hit_blk, self.ptr_ty);
                let check_epoch_blk = builder.create_block();
                builder.set_cold_block(check_epoch_blk);
                let check_e1_blk = builder.create_block();
                builder.set_cold_block(check_e1_blk);
                let hit0_blk = builder.create_block();
                builder.set_cold_block(hit0_blk);
                let hit1_blk = builder.create_block();
                builder.set_cold_block(hit1_blk);

                let op_proto_id = self
                    .graph
                    .frames
                    .get(*frame as usize)
                    .map_or(self.graph.proto_id, |fs| fs.proto_id);
                let inlined_global = op_proto_id != self.graph.proto_id;
                let is_var_param: Option<Value> = None;
                let verified_param: Option<Value> = None;
                let (one_i8, zero_i8): (Option<Value>, Option<Value>) = (None, None);
                let slot_ptr = if !inlined_global
                    && self.fast_call_abi
                    && self.live_global_ics_base != 0
                    && usize::from(*name_idx) < self.live_global_ics_len
                {
                    let slot_addr = self.live_global_ics_base
                        + usize::from(*name_idx) * std::mem::size_of::<GlobalIcSlot>();
                    builder.ins().iconst(self.ptr_ty, slot_addr as i64)
                } else {
                    let check_lex_blk = builder.create_block();
                    let lex_slot_blk = builder.create_block();
                    let (ics_ptr, ics_len) = if self.fast_call_abi || inlined_global {
                        let dt_len = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, direct_targets_len) as i32,
                        );
                        let pid_c = builder.ins().iconst(self.ptr_ty, i64::from(op_proto_id));
                        let dt_ok = builder.ins().icmp(IntCC::UnsignedLessThan, pid_c, dt_len);
                        let load_dt_blk = builder.create_block();
                        builder.ins().brif(dt_ok, load_dt_blk, &[], deopt_blk, &[]);
                        builder.switch_to_block(load_dt_blk);
                        let dt_ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, direct_targets_ptr) as i32,
                        );
                        let dt_stride = builder
                            .ins()
                            .iconst(self.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
                        let dt_off = builder.ins().imul(pid_c, dt_stride);
                        let dt_entry = builder.ins().iadd(dt_ptr, dt_off);
                        if !inlined_global {
                            self.bb_dt_entry_cache = Some((self.graph.proto_id, dt_entry));
                        }
                        let len = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            dt_entry,
                            offset_of!(DirectCallTarget, global_ics_len) as i32,
                        );
                        let ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            dt_entry,
                            offset_of!(DirectCallTarget, global_ics_ptr) as i32,
                        );
                        (ptr, len)
                    } else {
                        let len = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, global_ics_len) as i32,
                        );
                        let ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, global_ics_ptr) as i32,
                        );
                        (ptr, len)
                    };
                    let idx_c = builder.ins().iconst(self.ptr_ty, i64::from(*name_idx));
                    let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
                    builder.ins().brif(in_b, check_lex_blk, &[], deopt_blk, &[]);

                    builder.switch_to_block(check_lex_blk);
                    let ics_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
                    builder
                        .ins()
                        .brif(ics_ok, lex_slot_blk, &[], deopt_blk, &[]);

                    builder.switch_to_block(lex_slot_blk);
                    let byte_off = builder.ins().iconst(
                        self.ptr_ty,
                        (usize::from(*name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
                    );
                    builder.ins().iadd(ics_ptr, byte_off)
                };
                let lex_slot = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, lex_slot) as i32,
                );
                let is_lex =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
                builder
                    .ins()
                    .brif(is_lex, lex_probe_blk, &[], check_var_blk, &[]);

                builder.switch_to_block(lex_probe_blk);
                let realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted().with_readonly(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
                let lex_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_ptr) as i32,
                );
                let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
                let lex_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_len) as i32,
                );
                let lex_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
                let lex_ok = builder.ins().band(is_realm0, lex_ptr_ok);
                let lex_ok = builder.ins().band(lex_ok, lex_ib);
                builder
                    .ins()
                    .brif(lex_ok, lex_cell_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(lex_cell_blk);
                let lex_slot_ext = self.idx_to_ptr(builder, lex_slot);
                let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
                let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
                let init_b = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, initialized) as i32,
                );
                let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, init_b, 0);
                builder
                    .ins()
                    .brif(is_init, lex_hit_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(lex_hit_blk);
                let lex_val = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, value_bits) as i32,
                );
                match (zero_i8, verified_param) {
                    (Some(z), Some(_)) => {
                        builder.ins().jump(
                            done_blk,
                            &[
                                BlockArg::Value(lex_val),
                                BlockArg::Value(z),
                                BlockArg::Value(z),
                            ],
                        );
                    }
                    (Some(z), None) => {
                        builder
                            .ins()
                            .jump(done_blk, &[BlockArg::Value(lex_val), BlockArg::Value(z)]);
                    }
                    _ => {
                        builder.ins().jump(done_blk, &[BlockArg::Value(lex_val)]);
                    }
                }

                builder.switch_to_block(check_var_blk);
                let var_realm = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let var_realm_ok = builder.ins().icmp_imm_s(IntCC::Equal, var_realm, 0);
                let struct_epoch_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_struct_epoch_ptr) as i32,
                );
                let cur_struct_epoch =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
                let var_struct_epoch = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
                );
                let se_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
                let se_eq = builder
                    .ins()
                    .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
                let var_ok = builder.ins().band(var_realm_ok, se_nz);
                let var_ok = builder.ins().band(var_ok, se_eq);
                builder
                    .ins()
                    .brif(var_ok, var_arena_blk, &[], check_epoch_blk, &[]);

                builder.switch_to_block(var_arena_blk);
                let var_cell_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
                );
                let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
                builder.ins().brif(
                    var_ptr_ok,
                    var_hit_blk,
                    &[BlockArg::Value(var_cell_ptr)],
                    var_dict_blk,
                    &[],
                );

                builder.switch_to_block(var_dict_blk);
                let var_dict_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_dict_idx) as i32,
                );
                let dict_idx_ok = builder.ins().icmp_imm_s(
                    IntCC::NotEqual,
                    var_dict_idx,
                    i64::from(u32::MAX as i32),
                );
                let dict_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_ptr) as i32,
                );
                let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
                let dict_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_len) as i32,
                );
                let dict_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
                if *allow_missing_for_typeof {
                    let missing_check_blk = builder.create_block();
                    let missing_hit_blk = builder.create_block();
                    let dict_check_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(dict_idx_ok, dict_check_blk, &[], missing_check_blk, &[]);

                    builder.switch_to_block(missing_check_blk);
                    let mt = builder.ins().load(
                        types::I8,
                        MemFlagsData::trusted(),
                        slot_ptr,
                        offset_of!(GlobalIcSlot, missing_typeof) as i32,
                    );
                    let is_mt = builder.ins().icmp_imm_s(IntCC::NotEqual, mt, 0);
                    builder
                        .ins()
                        .brif(is_mt, missing_hit_blk, &[], check_epoch_blk, &[]);

                    builder.switch_to_block(missing_hit_blk);
                    let undef_v = builder
                        .ins()
                        .iconst(types::I64, JsValue::undefined().to_bits() as i64);
                    match (zero_i8, verified_param) {
                        (Some(z), Some(_)) => {
                            builder.ins().jump(
                                done_blk,
                                &[
                                    BlockArg::Value(undef_v),
                                    BlockArg::Value(z),
                                    BlockArg::Value(z),
                                ],
                            );
                        }
                        (Some(z), None) => {
                            builder
                                .ins()
                                .jump(done_blk, &[BlockArg::Value(undef_v), BlockArg::Value(z)]);
                        }
                        _ => {
                            builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);
                        }
                    }

                    builder.switch_to_block(dict_check_blk);
                    let dict_ok = builder.ins().band(dict_ptr_ok, dict_ib);
                    builder
                        .ins()
                        .brif(dict_ok, var_dict_addr_blk, &[], check_epoch_blk, &[]);
                } else {
                    let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
                    let dict_ok = builder.ins().band(dict_ok, dict_ib);
                    builder
                        .ins()
                        .brif(dict_ok, var_dict_addr_blk, &[], check_epoch_blk, &[]);
                }

                builder.switch_to_block(var_dict_addr_blk);
                let dict_idx_ext = self.idx_to_ptr(builder, var_dict_idx);
                let stride = builder.ins().iconst(
                    self.ptr_ty,
                    crate::heap::DictProperties::ENTRY_STRIDE as i64,
                );
                let entry_off = builder.ins().imul(dict_idx_ext, stride);
                let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
                let dict_val_ptr = builder.ins().iadd_imm_s(
                    entry_ptr,
                    crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
                );
                builder
                    .ins()
                    .jump(var_hit_blk, &[BlockArg::Value(dict_val_ptr)]);

                builder.switch_to_block(var_hit_blk);
                let var_val =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), var_ptr_param, 0);
                match (one_i8, zero_i8, verified_param) {
                    (Some(o), Some(z), Some(_)) => {
                        builder.ins().jump(
                            done_blk,
                            &[
                                BlockArg::Value(var_val),
                                BlockArg::Value(o),
                                BlockArg::Value(z),
                            ],
                        );
                    }
                    (Some(o), _, None) => {
                        builder
                            .ins()
                            .jump(done_blk, &[BlockArg::Value(var_val), BlockArg::Value(o)]);
                    }
                    _ => {
                        builder.ins().jump(done_blk, &[BlockArg::Value(var_val)]);
                    }
                }

                builder.switch_to_block(check_epoch_blk);
                let epoch_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_epoch_ptr) as i32,
                );
                let cur_epoch =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), epoch_ptr, 0);
                let e0_epoch = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    (offset_of!(GlobalIcSlot, e0) + offset_of!(crate::vm::GlobalIcEntry, epoch))
                        as i32,
                );
                let e_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_epoch, 0);
                let same_e0 = builder.ins().icmp(IntCC::Equal, e0_epoch, cur_epoch);
                let hit0 = builder.ins().band(e_nz, same_e0);
                builder.ins().brif(hit0, hit0_blk, &[], check_e1_blk, &[]);

                builder.switch_to_block(check_e1_blk);
                let e1_epoch = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    (offset_of!(GlobalIcSlot, e1) + offset_of!(crate::vm::GlobalIcEntry, epoch))
                        as i32,
                );
                let same_e1 = builder.ins().icmp(IntCC::Equal, e1_epoch, cur_epoch);
                let hit1 = builder.ins().band(e_nz, same_e1);
                builder.ins().brif(hit1, hit1_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(hit0_blk);
                let v0 = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    (offset_of!(GlobalIcSlot, e0) + offset_of!(crate::vm::GlobalIcEntry, value))
                        as i32,
                );
                match (one_i8, zero_i8, verified_param) {
                    (Some(o), Some(z), Some(_)) => {
                        builder.ins().jump(
                            done_blk,
                            &[BlockArg::Value(v0), BlockArg::Value(o), BlockArg::Value(z)],
                        );
                    }
                    (Some(o), _, None) => {
                        builder
                            .ins()
                            .jump(done_blk, &[BlockArg::Value(v0), BlockArg::Value(o)]);
                    }
                    _ => {
                        builder.ins().jump(done_blk, &[BlockArg::Value(v0)]);
                    }
                }

                builder.switch_to_block(hit1_blk);
                let v1 = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    (offset_of!(GlobalIcSlot, e1) + offset_of!(crate::vm::GlobalIcEntry, value))
                        as i32,
                );
                match (one_i8, zero_i8, verified_param) {
                    (Some(o), Some(z), Some(_)) => {
                        builder.ins().jump(
                            done_blk,
                            &[BlockArg::Value(v1), BlockArg::Value(o), BlockArg::Value(z)],
                        );
                    }
                    (Some(o), _, None) => {
                        builder
                            .ins()
                            .jump(done_blk, &[BlockArg::Value(v1), BlockArg::Value(o)]);
                    }
                    _ => {
                        builder.ins().jump(done_blk, &[BlockArg::Value(v1)]);
                    }
                }

                builder.set_cold_block(deopt_blk);
                if self.fast_call_abi
                    || inlined_global
                    || self.pure_for_in_by_bb.contains_key(&self.cur_bb)
                    || self.graph.hoisted_get_global.contains(&id)
                {
                    self.fill_cold_deopt_block_kind(builder, deopt_blk, *frame, DeoptKind::Other);
                } else {
                    builder.switch_to_block(deopt_blk);
                    if let Some(fs) = self.graph.frames.get(*frame as usize) {
                        let regs_ptr = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, regs_ptr) as i32,
                        );
                        let live: Vec<(u16, ValId)> = fs.live_regs.clone();
                        for (reg, vid) in live {
                            if let Some((val, repr)) = self.get_val(vid) {
                                let boxed = self.box_to_i64(builder, val, repr);
                                builder.ins().store(
                                    MemFlagsData::trusted(),
                                    boxed,
                                    regs_ptr,
                                    (reg as i32) * 8,
                                );
                            }
                        }
                    }
                    self.flush_promoted_globals(builder);
                    self.flush_fuel(builder);
                    self.store_resume_pc_for_frame(builder, *frame);
                    let helpers_ptr = self.helpers_ptr_cold(builder);
                    let gg_fn = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        helpers_ptr,
                        offset_of!(JitHelpers, get_global) as i32,
                    );
                    let ni_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                    let allow_v = builder
                        .ins()
                        .iconst(types::I32, i64::from(*allow_missing_for_typeof));
                    let old_pid = self.emit_fast_call_save_proto_id(builder);
                    let gg_call = builder.ins().call_indirect(
                        self.get_global_3_sig,
                        gg_fn,
                        &[self.ctx_ptr, ni_v, allow_v],
                    );
                    let gg_val = builder.inst_results(gg_call)[0];
                    self.emit_fast_call_restore_proto_id(builder, old_pid);
                    if self.has_fuel_limit {
                        let new_fuel = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            self.ctx_ptr,
                            offset_of!(JitContext, fuel) as i32,
                        );
                        builder.def_var(self.fuel_var, new_fuel);
                    }
                    self.clear_pure_for_in_flag(builder);
                    self.reload_promoted_globals(builder, *frame);
                    let has_err = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, has_error) as i32,
                    );
                    let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
                    let err_blk = builder.create_block();
                    builder.set_cold_block(err_blk);
                    builder.ins().brif(
                        is_err,
                        err_blk,
                        &[],
                        done_blk,
                        &if let Some(z) = zero_i8 {
                            vec![BlockArg::Value(gg_val), BlockArg::Value(z)]
                        } else {
                            vec![BlockArg::Value(gg_val)]
                        },
                    );
                    builder.switch_to_block(err_blk);
                    self.emit_frame_flush(builder, *frame);
                    let (site_idx, resume_pc) = self.record_deopt_site(*frame, DeoptKind::Other);
                    let pc_v = builder.ins().iconst(types::I32, i64::from(resume_pc));
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        pc_v,
                        self.ctx_ptr,
                        offset_of!(JitContext, resume_pc) as i32,
                    );
                    let site_v = builder.ins().iconst(types::I32, i64::from(site_idx));
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        site_v,
                        self.ctx_ptr,
                        offset_of!(JitContext, deopt_site_id) as i32,
                    );
                    let one_exact = builder.ins().iconst(types::I32, 1);
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        one_exact,
                        self.ctx_ptr,
                        offset_of!(JitContext, resume_pc_is_next) as i32,
                    );
                    self.restore_jit_fp(builder);
                    let err_st = builder.ins().iconst(
                        types::I32,
                        i64::from(crate::jit::cranelift::JIT_STATUS_ERROR),
                    );
                    builder.ins().return_(&[err_st]);
                }

                builder.switch_to_block(done_blk);
                let _ = (is_var_param, verified_param, one_i8, zero_i8);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::SetGlobal {
                name_idx,
                val,
                frame,
            } if self
                .active_promoted_globals
                .iter()
                .any(|pg| pg.name_idx == *name_idx && pg.body_set.contains(&self.cur_bb)) =>
            {
                let Some(val_var) = self
                    .active_promoted_globals
                    .iter()
                    .find(|pg| pg.name_idx == *name_idx && pg.body_set.contains(&self.cur_bb))
                    .map(|pg| pg.val_var)
                else {
                    return false;
                };
                let Some((vv, vr)) = self.get_val(*val) else {
                    return false;
                };
                if matches!(vr, Repr::F64 | Repr::I32 | Repr::U32 | Repr::Bool) {
                    let fval = self.unbox_to_f64(builder, vv, vr);
                    builder.def_var(val_var, fval);
                } else {
                    let is_i = self.is_int(builder, vv);
                    let is_f = self.is_f64(builder, vv);
                    let is_num = builder.ins().bor(is_i, is_f);
                    let num_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    builder.ins().brif(is_num, num_blk, &[], slow_blk, &[]);
                    self.fill_cold_deopt_block_kind(builder, slow_blk, *frame, DeoptKind::Other);
                    builder.switch_to_block(num_blk);
                    let vi = builder.ins().ireduce(types::I32, vv);
                    let vf_i = builder.ins().fcvt_from_sint(types::F64, vi);
                    let vf_f = builder.ins().bitcast(types::F64, MemFlagsData::new(), vv);
                    let fval = builder.ins().select(is_i, vf_i, vf_f);
                    builder.def_var(val_var, fval);
                }
            }
            Op::SetGlobal {
                name_idx,
                val,
                frame,
            } => {
                let Some((vv, vr)) = self.get_val(*val) else {
                    return false;
                };
                let val_bits = self.box_to_i64(builder, vv, vr);
                let slow_blk = builder.create_block();
                let check_lex_blk = builder.create_block();
                let lex_slot_blk = builder.create_block();
                let lex_probe_blk = builder.create_block();
                let lex_cell_blk = builder.create_block();
                let lex_store_blk = builder.create_block();
                let check_var_blk = builder.create_block();
                let var_arena_blk = builder.create_block();
                let var_dict_blk = builder.create_block();
                let var_dict_addr_blk = builder.create_block();
                let var_store_blk = builder.create_block();
                let var_ptr_param = builder.append_block_param(var_store_blk, self.ptr_ty);
                let done_blk = builder.create_block();

                let ics_len = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_ics_len) as i32,
                );
                let idx_c = builder.ins().iconst(self.ptr_ty, i64::from(*name_idx));
                let in_b = builder.ins().icmp(IntCC::UnsignedLessThan, idx_c, ics_len);
                builder.ins().brif(in_b, check_lex_blk, &[], slow_blk, &[]);

                builder.switch_to_block(check_lex_blk);
                let ics_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_ics_ptr) as i32,
                );
                let ics_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ics_ptr, 0);
                builder.ins().brif(ics_ok, lex_slot_blk, &[], slow_blk, &[]);

                builder.switch_to_block(lex_slot_blk);
                let byte_off = builder.ins().iconst(
                    self.ptr_ty,
                    (usize::from(*name_idx) * std::mem::size_of::<GlobalIcSlot>()) as i64,
                );
                let slot_ptr = builder.ins().iadd(ics_ptr, byte_off);
                let lex_slot = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, lex_slot) as i32,
                );
                let is_lex =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, lex_slot, i64::from(u32::MAX as i32));
                builder
                    .ins()
                    .brif(is_lex, lex_probe_blk, &[], check_var_blk, &[]);

                builder.switch_to_block(lex_probe_blk);
                let realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted().with_readonly(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let is_realm0 = builder.ins().icmp_imm_s(IntCC::Equal, realm_idx, 0);
                let lex_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_ptr) as i32,
                );
                let lex_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, lex_ptr, 0);
                let lex_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_lex_len) as i32,
                );
                let lex_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, lex_slot, lex_len);
                let lex_ok = builder.ins().band(is_realm0, lex_ptr_ok);
                let lex_ok = builder.ins().band(lex_ok, lex_ib);
                builder.ins().brif(lex_ok, lex_cell_blk, &[], slow_blk, &[]);

                builder.switch_to_block(lex_cell_blk);
                let lex_slot_ext = self.idx_to_ptr(builder, lex_slot);
                let lex_off = builder.ins().ishl_imm_s(lex_slot_ext, 4);
                let cell_ptr = builder.ins().iadd(lex_ptr, lex_off);
                let init_b = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, initialized) as i32,
                );
                let is_const = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    cell_ptr,
                    offset_of!(GlobalLexCell, is_const) as i32,
                );
                let is_init = builder.ins().icmp_imm_s(IntCC::NotEqual, init_b, 0);
                let not_const = builder.ins().icmp_imm_s(IntCC::Equal, is_const, 0);
                let can_store = builder.ins().band(is_init, not_const);
                builder
                    .ins()
                    .brif(can_store, lex_store_blk, &[], slow_blk, &[]);

                builder.switch_to_block(lex_store_blk);
                builder.ins().store(
                    MemFlagsData::trusted(),
                    val_bits,
                    cell_ptr,
                    offset_of!(GlobalLexCell, value_bits) as i32,
                );
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(check_var_blk);
                let var_realm = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let var_realm_ok = builder.ins().icmp_imm_s(IntCC::Equal, var_realm, 0);
                let var_writable = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_writable) as i32,
                );
                let var_writable_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_writable, 0);
                let struct_epoch_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_struct_epoch_ptr) as i32,
                );
                let cur_struct_epoch =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), struct_epoch_ptr, 0);
                let var_struct_epoch = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_struct_epoch) as i32,
                );
                let se_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, cur_struct_epoch, 0);
                let se_eq = builder
                    .ins()
                    .icmp(IntCC::Equal, var_struct_epoch, cur_struct_epoch);
                let var_ok = builder.ins().band(var_realm_ok, var_writable_ok);
                let var_ok = builder.ins().band(var_ok, se_nz);
                let var_ok = builder.ins().band(var_ok, se_eq);
                builder
                    .ins()
                    .brif(var_ok, var_arena_blk, &[], slow_blk, &[]);

                builder.switch_to_block(var_arena_blk);
                let var_cell_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_cell_ptr) as i32,
                );
                let var_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, var_cell_ptr, 0);
                builder.ins().brif(
                    var_ptr_ok,
                    var_store_blk,
                    &[BlockArg::Value(var_cell_ptr)],
                    var_dict_blk,
                    &[],
                );

                builder.switch_to_block(var_dict_blk);
                let var_dict_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    slot_ptr,
                    offset_of!(GlobalIcSlot, var_dict_idx) as i32,
                );
                let dict_idx_ok = builder.ins().icmp_imm_s(
                    IntCC::NotEqual,
                    var_dict_idx,
                    i64::from(u32::MAX as i32),
                );
                let dict_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_ptr) as i32,
                );
                let dict_ptr_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
                let dict_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_dict_entries_len) as i32,
                );
                let dict_ib = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, var_dict_idx, dict_len);
                let dict_ok = builder.ins().band(dict_idx_ok, dict_ptr_ok);
                let dict_ok = builder.ins().band(dict_ok, dict_ib);
                builder
                    .ins()
                    .brif(dict_ok, var_dict_addr_blk, &[], slow_blk, &[]);

                builder.switch_to_block(var_dict_addr_blk);
                let dict_idx_ext = self.idx_to_ptr(builder, var_dict_idx);
                let stride = builder.ins().iconst(
                    self.ptr_ty,
                    crate::heap::DictProperties::ENTRY_STRIDE as i64,
                );
                let entry_off = builder.ins().imul(dict_idx_ext, stride);
                let entry_ptr = builder.ins().iadd(dict_ptr, entry_off);
                let dict_val_ptr = builder.ins().iadd_imm_s(
                    entry_ptr,
                    crate::heap::DictProperties::ENTRY_VALUE_OFFSET as i64,
                );
                builder
                    .ins()
                    .jump(var_store_blk, &[BlockArg::Value(dict_val_ptr)]);

                builder.switch_to_block(var_store_blk);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), val_bits, var_ptr_param, 0);
                builder.ins().jump(done_blk, &[]);

                // Deopt on slow path so `SetGlobal` never runs user JS (e.g. a `globalThis`
                // setter) and resumes into code with hoisted `GetGlobal` / `GetPropPoly`.
                self.fill_cold_deopt_block_kind(builder, slow_blk, *frame, DeoptKind::Other);

                builder.switch_to_block(done_blk);
            }
            Op::LoadCtx {
                depth,
                slot,
                checked,
                frame,
            } => {
                let ctx_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, context_bits) as i32,
                );
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let bits_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ctx_bits, 0);
                let start_ok = builder.ins().band(arena_ok, bits_ok);
                self.emit_deopt_unless(builder, start_ok, *frame);

                let mut cur_off = builder.ins().ireduce(types::I32, ctx_bits);
                let cur_bad = builder.ins().icmp_imm_s(IntCC::Equal, cur_off, 0);
                self.emit_deopt_if(builder, cur_bad, *frame);

                for _ in 0..*depth {
                    let hdr = self.emit_arena_hdr(builder, cur_off);
                    let parent_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let p_bad = builder.ins().icmp_imm_s(IntCC::Equal, parent_off, 0);
                    self.emit_deopt_if(builder, p_bad, *frame);
                    cur_off = parent_off;
                }

                let ctx_hdr = self.emit_arena_hdr(builder, cur_off);
                let ctx_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                let slot_bad = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThanOrEqual,
                    ctx_len,
                    i64::from(*slot),
                );
                self.emit_deopt_if(builder, slot_bad, *frame);

                let raw_val = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    ctx_hdr,
                    (16 + u32::from(*slot) * 8) as i32,
                );
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, raw_val, TAG_EMPTY);
                let final_val = if *checked {
                    self.emit_deopt_if(builder, is_empty, *frame);
                    raw_val
                } else {
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    builder.ins().select(is_empty, undef_v, raw_val)
                };
                self.set_val(id, final_val, Repr::Boxed);
            }
            Op::LoadFnCtx { func } => {
                let Some((fv, fr)) = self.get_val(*func) else {
                    return false;
                };
                let fb = self.box_to_i64(builder, fv, fr);
                let load_blk = builder.create_block();
                let miss_blk = builder.create_block();
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I32);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(fb, 32);
                let is_fn = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
                let fn_off = builder.ins().ireduce(types::I32, fb);
                let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_off, 0);
                let ok = builder.ins().band(arena_ok, is_fn);
                let ok = builder.ins().band(ok, off_nz);
                builder.ins().brif(ok, load_blk, &[], miss_blk, &[]);

                builder.switch_to_block(load_blk);
                let fn_hdr = self.emit_arena_hdr(builder, fn_off);
                let callee_ctx =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), fn_hdr, 12);
                builder.ins().jump(done_blk, &[BlockArg::Value(callee_ctx)]);

                builder.switch_to_block(miss_blk);
                let zero = builder.ins().iconst(types::I32, 0);
                builder.ins().jump(done_blk, &[BlockArg::Value(zero)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::I32);
            }
            Op::LoadCtxFrom {
                ctx_id,
                depth,
                slot,
                checked,
                frame,
            } => {
                let Some((cv, cr)) = self.get_val(*ctx_id) else {
                    return false;
                };
                let mut cur_off = match cr {
                    Repr::I32 => cv,
                    _ => {
                        let boxed = self.box_to_i64(builder, cv, cr);
                        builder.ins().ireduce(types::I32, boxed)
                    }
                };
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let cur_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_off, 0);
                let start_ok = builder.ins().band(arena_ok, cur_ok);
                self.emit_deopt_unless(builder, start_ok, *frame);

                for _ in 0..*depth {
                    let hdr = self.emit_arena_hdr(builder, cur_off);
                    let parent_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let p_bad = builder.ins().icmp_imm_s(IntCC::Equal, parent_off, 0);
                    self.emit_deopt_if(builder, p_bad, *frame);
                    cur_off = parent_off;
                }

                let ctx_hdr = self.emit_arena_hdr(builder, cur_off);
                let ctx_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                let slot_bad = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThanOrEqual,
                    ctx_len,
                    i64::from(*slot),
                );
                self.emit_deopt_if(builder, slot_bad, *frame);

                let raw_val = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    ctx_hdr,
                    (16 + u32::from(*slot) * 8) as i32,
                );
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, raw_val, TAG_EMPTY);
                let final_val = if *checked {
                    self.emit_deopt_if(builder, is_empty, *frame);
                    raw_val
                } else {
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    builder.ins().select(is_empty, undef_v, raw_val)
                };
                self.set_val(id, final_val, Repr::Boxed);
            }
            Op::StoreCtxFrom {
                ctx_id,
                depth,
                slot,
                val,
                checked,
                frame,
            } => {
                let (Some((cv, cr)), Some((vv, vr))) = (self.get_val(*ctx_id), self.get_val(*val))
                else {
                    return false;
                };
                let vb = self.box_to_i64(builder, vv, vr);
                let mut cur_off = match cr {
                    Repr::I32 => cv,
                    _ => {
                        let boxed = self.box_to_i64(builder, cv, cr);
                        builder.ins().ireduce(types::I32, boxed)
                    }
                };
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let cur_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cur_off, 0);
                let start_ok = builder.ins().band(arena_ok, cur_ok);
                self.emit_deopt_unless(builder, start_ok, *frame);

                for _ in 0..*depth {
                    let hdr = self.emit_arena_hdr(builder, cur_off);
                    let parent_off =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let p_bad = builder.ins().icmp_imm_s(IntCC::Equal, parent_off, 0);
                    self.emit_deopt_if(builder, p_bad, *frame);
                    cur_off = parent_off;
                }

                let ctx_hdr = self.emit_arena_hdr(builder, cur_off);
                let ctx_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ctx_hdr, 12);
                let slot_bad = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThanOrEqual,
                    ctx_len,
                    i64::from(*slot),
                );
                self.emit_deopt_if(builder, slot_bad, *frame);

                let slot_off = (16 + u32::from(*slot) * 8) as i32;
                if *checked {
                    let existing =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), ctx_hdr, slot_off);
                    let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, existing, TAG_EMPTY);
                    self.emit_deopt_if(builder, is_empty, *frame);
                }

                builder
                    .ins()
                    .store(MemFlagsData::trusted(), vb, ctx_hdr, slot_off);
                self.emit_arena_write_barrier(builder, cur_off, ctx_hdr, vb);
                self.set_val(id, vb, Repr::Boxed);
            }

            // --- Objects & hidden-class guards ---
            Op::CheckShape { obj, shape, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let forbidden =
                    CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let (cell_off, hdr) =
                    self.emit_check_object_hdr(builder, ob, forbidden, *shape, *frame);
                self.known_obj_hdr.insert(*obj, (cell_off, hdr));
                self.bump_ic_hit(builder);
                self.set_val(id, ob, Repr::Boxed);
            }
            Op::CheckShapeWritable { obj, shape, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let forbidden = CellFlags::DICT_MODE.bits()
                    | CellFlags::IS_PROTOTYPE.bits()
                    | CellFlags::FROZEN.bits()
                    | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let (cell_off, hdr) =
                    self.emit_check_object_hdr(builder, ob, forbidden, *shape, *frame);
                self.known_obj_hdr.insert(*obj, (cell_off, hdr));
                self.bump_ic_hit(builder);
                self.set_val(id, ob, Repr::Boxed);
            }
            Op::GetProp {
                obj,
                name_idx,
                ic_idx,
                is_call_prop,
                frame,
                ..
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                if *is_call_prop {
                    self.emit_has_own_prop_call_prop_fast(builder, ob, done_blk);
                }
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let helpers_ptr = self.helpers_ptr_cold(builder);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    helpers_ptr,
                    offset_of!(JitHelpers, get_prop) as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let saved_fp = self.push_lazy_jit_fp(builder);
                let call = builder.ins().call_indirect(
                    self.get_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, ic_v],
                );
                let res = builder.inst_results(call)[0];
                self.pop_lazy_jit_fp(builder, saved_fp);
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.bb_dt_entry_cache = None;
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetIndexSlow { obj, key, frame } => {
                let (Some((ov, or)), Some((kv, kr))) = (self.get_val(*obj), self.get_val(*key))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let kb = self.box_to_i64(builder, kv, kr);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, get_index) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.array_push_one_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, kb],
                );
                let res = builder.inst_results(call)[0];
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetIndexKeyed {
                obj,
                key,
                for_in_slot,
                frame,
            } => {
                if let Some((idx_val, s_val, p_val)) = *for_in_slot
                    && let Some(&(po, ps, pp, None, phdr)) =
                        self.pure_for_in_by_bb.get(&self.cur_bb)
                    && po == *obj
                    && ps == s_val
                    && pp == p_val
                    && let Some((iv, ir)) = self.get_val(idx_val)
                {
                    let p_idx_i32 = if ir == Repr::I32 {
                        iv
                    } else {
                        let ib = self.box_to_i64(builder, iv, ir);
                        builder.ins().ireduce(types::I32, ib)
                    };
                    let p_idx_ptr = self.idx_to_ptr(builder, p_idx_i32);
                    let p_byte_off = builder.ins().ishl_imm_s(p_idx_ptr, 3);
                    let p_addr = builder.ins().iadd(phdr, p_byte_off);
                    let loaded =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), p_addr, 16);
                    self.set_val(id, loaded, Repr::Boxed);
                    return true;
                }
                let (Some((ov, or)), Some((kv, kr))) = (self.get_val(*obj), self.get_val(*key))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let kb = self.box_to_i64(builder, kv, kr);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                if let Some((idx_val, snap_shape_val, snap_packed_val)) = *for_in_slot
                    && let (Some((iv, ir)), Some((ssv, ssr)), Some((spv, spr))) = (
                        self.get_val(idx_val),
                        self.get_val(snap_shape_val),
                        self.get_val(snap_packed_val),
                    )
                {
                    let pure_next_blk = if let Some(&(po, ps, pp, Some(pflag_var), phdr)) =
                        self.pure_for_in_by_bb.get(&self.cur_bb)
                        && po == *obj
                        && ps == snap_shape_val
                        && pp == snap_packed_val
                    {
                        let pflag = builder.use_var(pflag_var);
                        let pfast_blk = builder.create_block();
                        let pslow_blk = builder.create_block();
                        builder.set_cold_block(pslow_blk);
                        builder.ins().brif(pflag, pfast_blk, &[], pslow_blk, &[]);
                        builder.switch_to_block(pfast_blk);
                        let p_idx_i32 = if ir == Repr::I32 {
                            iv
                        } else {
                            let ib = self.box_to_i64(builder, iv, ir);
                            builder.ins().ireduce(types::I32, ib)
                        };
                        let p_idx_ptr = self.idx_to_ptr(builder, p_idx_i32);
                        let p_byte_off = builder.ins().ishl_imm_s(p_idx_ptr, 3);
                        let p_addr = builder.ins().iadd(phdr, p_byte_off);
                        let p_val =
                            builder
                                .ins()
                                .load(types::I64, MemFlagsData::trusted(), p_addr, 16);
                        builder.ins().jump(done_blk, &[BlockArg::Value(p_val)]);
                        Some(pslow_blk)
                    } else {
                        None
                    };
                    if let Some(pslow_blk) = pure_next_blk {
                        builder.switch_to_block(pslow_blk);
                    }
                    let cached_hdr = self.known_obj_hdr.get(obj).map(|&(_, h)| h);
                    let mega_entry_blk = builder.create_block();
                    builder.set_cold_block(mega_entry_blk);
                    let fi_hdr_blk = builder.create_block();
                    let fi_load_blk = builder.create_block();

                    let snap_shape_b = self.box_to_i64(builder, ssv, ssr);
                    let snap_packed_b = self.box_to_i64(builder, spv, spr);
                    let pfx_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                    let ss_pfx = builder.ins().band(snap_shape_b, pfx_mask);
                    let ss_is_int = builder.ins().icmp_imm_s(IntCC::Equal, ss_pfx, TAG_INT);
                    let sp_valid =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::NotEqual, snap_packed_b, TAG_UNDEFINED);
                    let fi_snap_ok = if cached_hdr.is_some() {
                        builder.ins().band(ss_is_int, sp_valid)
                    } else {
                        let ok = builder.ins().band(arena_ok, ss_is_int);
                        builder.ins().band(ok, sp_valid)
                    };

                    let (idx_i32, idx_is_int) = if ir == Repr::I32 {
                        (iv, builder.ins().iconst(types::I8, 1))
                    } else {
                        let ib = self.box_to_i64(builder, iv, ir);
                        let ip = builder.ins().band(ib, pfx_mask);
                        let ok = builder.ins().icmp_imm_s(IntCC::Equal, ip, TAG_INT);
                        (builder.ins().ireduce(types::I32, ib), ok)
                    };
                    let idx_in_inline = builder.ins().icmp_imm_u(
                        IntCC::UnsignedLessThan,
                        idx_i32,
                        INLINE_PROP_SLOTS as i64,
                    );
                    let fi_ok0 = builder.ins().band(fi_snap_ok, idx_is_int);
                    let fi_ok0 = builder.ins().band(fi_ok0, idx_in_inline);

                    let fi_hdr = if let Some(h) = cached_hdr {
                        builder
                            .ins()
                            .brif(fi_ok0, fi_hdr_blk, &[], mega_entry_blk, &[]);
                        builder.switch_to_block(fi_hdr_blk);
                        h
                    } else {
                        let fi_obj_blk = builder.create_block();
                        builder
                            .ins()
                            .brif(fi_ok0, fi_obj_blk, &[], mega_entry_blk, &[]);

                        builder.switch_to_block(fi_obj_blk);
                        let fi_obj_pfx = builder.ins().ushr_imm_u(ob, 32);
                        let fi_want_pfx = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                        let fi_pfx_ok = builder.ins().icmp(IntCC::Equal, fi_obj_pfx, fi_want_pfx);
                        let fi_cell = builder.ins().ireduce(types::I32, ob);
                        let fi_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, fi_cell, 0);
                        let fi_obj_ok = builder.ins().band(fi_pfx_ok, fi_cell_ok);
                        builder
                            .ins()
                            .brif(fi_obj_ok, fi_hdr_blk, &[], mega_entry_blk, &[]);

                        builder.switch_to_block(fi_hdr_blk);
                        self.emit_arena_hdr(builder, fi_cell)
                    };
                    let fi_flags =
                        builder
                            .ins()
                            .load(types::I8, MemFlagsData::trusted(), fi_hdr, 7);
                    let fi_bad_mask = CellFlags::DICT_MODE.bits()
                        | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits()
                        | CellFlags::HAS_HOST_DATA.bits();
                    let fi_bad = builder.ins().band_imm_s(fi_flags, i64::from(fi_bad_mask));
                    let fi_flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, fi_bad, 0);
                    let fi_shape =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), fi_hdr, 0);
                    let snap_shape_i32 = builder.ins().ireduce(types::I32, snap_shape_b);
                    let fi_shape_eq = builder.ins().icmp(IntCC::Equal, fi_shape, snap_shape_i32);
                    let fi_non_packed = builder.ins().band_imm_u(
                        fi_shape,
                        i64::from(crate::shape::ShapeId::FLAG_NON_PACKED_ENUM),
                    );
                    let fi_packed_ok = builder.ins().icmp_imm_s(IntCC::Equal, fi_non_packed, 0);
                    let fi_slot_len = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        fi_hdr,
                        (OBJ_SLOT_LEN_OFFSET * 8) as i32,
                    );
                    let fi_slot_ib =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThan, idx_i32, fi_slot_len);
                    let fi_all_ok = builder.ins().band(fi_flags_ok, fi_shape_eq);
                    let fi_all_ok = builder.ins().band(fi_all_ok, fi_packed_ok);
                    let fi_all_ok = builder.ins().band(fi_all_ok, fi_slot_ib);
                    builder
                        .ins()
                        .brif(fi_all_ok, fi_load_blk, &[], mega_entry_blk, &[]);

                    builder.switch_to_block(fi_load_blk);
                    let fi_idx_ptr = self.idx_to_ptr(builder, idx_i32);
                    let fi_byte_off = builder.ins().ishl_imm_s(fi_idx_ptr, 3);
                    let fi_addr = builder.ins().iadd(fi_hdr, fi_byte_off);
                    let fi_val =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), fi_addr, 16);
                    builder.ins().jump(done_blk, &[BlockArg::Value(fi_val)]);

                    builder.switch_to_block(mega_entry_blk);
                }
                let obj_prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_obj_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let obj_prefix_ok = builder
                    .ins()
                    .icmp(IntCC::Equal, obj_prefix, want_obj_prefix);
                let obj_cell = builder.ins().ireduce(types::I32, ob);
                let obj_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, obj_cell, 0);
                let key_prefix = builder.ins().ushr_imm_u(kb, 32);
                let want_key_prefix = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                let key_prefix_ok = builder
                    .ins()
                    .icmp(IntCC::Equal, key_prefix, want_key_prefix);
                let key_cell = builder.ins().ireduce(types::I32, kb);
                let key_cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, key_cell, 0);
                let addr_ok = builder.ins().band(arena_ok, obj_prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, obj_cell_ok);
                let addr_ok = builder.ins().band(addr_ok, key_prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, key_cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let obj_hdr = self.emit_arena_hdr(builder, obj_cell);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), obj_hdr, 7);
                let host_mask =
                    OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits() | CellFlags::HAS_HOST_DATA.bits();
                let host_bit = builder.ins().band_imm_s(flags, i64::from(host_mask));
                let not_host = builder.ins().icmp_imm_s(IntCC::Equal, host_bit, 0);
                let check_dict_blk = builder.create_block();
                builder
                    .ins()
                    .brif(not_host, check_dict_blk, &[], miss_blk, &[]);

                builder.switch_to_block(check_dict_blk);
                let dict_bit = builder
                    .ins()
                    .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                let is_dict = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_bit, 0);
                let dict_blk = builder.create_block();
                let probe_pre_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_dict, dict_blk, &[], probe_pre_blk, &[]);

                builder.switch_to_block(dict_blk);
                let dict_leaf_blk = builder.create_block();
                builder.set_cold_block(dict_leaf_blk);
                let dkey_hdr = self.emit_arena_hdr(builder, key_cell);
                let d_atom_p1 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), dkey_hdr, 8);
                let has_atom = builder.ins().icmp_imm_s(IntCC::NotEqual, d_atom_p1, 0);
                let dict_ptr_blk = builder.create_block();
                builder
                    .ins()
                    .brif(has_atom, dict_ptr_blk, &[], dict_leaf_blk, &[]);

                builder.switch_to_block(dict_ptr_blk);
                let dict_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    obj_hdr,
                    (OBJ_INLINE_OFFSET * 8) as i32,
                );
                let has_dict_ptr = builder.ins().icmp_imm_s(IntCC::NotEqual, dict_ptr, 0);
                let dict_ok_blk = builder.create_block();
                builder
                    .ins()
                    .brif(has_dict_ptr, dict_ok_blk, &[], dict_leaf_blk, &[]);

                builder.switch_to_block(dict_ok_blk);
                let fast_ok = builder.ins().load(
                    types::I8,
                    MemFlagsData::trusted(),
                    dict_ptr,
                    DictProperties::FAST_OK_OFFSET as i32,
                );
                let is_fast_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, fast_ok, 0);
                let dict_fast_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_fast_ok, dict_fast_blk, &[], miss_blk, &[]);

                builder.switch_to_block(dict_fast_blk);
                let fast_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    dict_ptr,
                    DictProperties::FAST_PTR_OFFSET as i32,
                );
                let has_fast_ptr = builder.ins().icmp_imm_s(IntCC::NotEqual, fast_ptr, 0);
                let dict_probe_pre = builder.create_block();
                builder
                    .ins()
                    .brif(has_fast_ptr, dict_probe_pre, &[], miss_blk, &[]);

                builder.switch_to_block(dict_probe_pre);
                let fast_mask = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    dict_ptr,
                    DictProperties::FAST_MASK_OFFSET as i32,
                );
                let hash_mul = builder.ins().iconst(types::I32, 0x9E37_79B1_i64);
                let raw_hash = builder.ins().imul(d_atom_p1, hash_mul);
                let slot0 = builder.ins().band(raw_hash, fast_mask);
                let max_probes = builder.ins().iconst(types::I32, 8);
                let probe_loop = builder.create_block();
                let slot_param = builder.append_block_param(probe_loop, types::I32);
                let left_param = builder.append_block_param(probe_loop, types::I32);
                builder.ins().jump(
                    probe_loop,
                    &[BlockArg::Value(slot0), BlockArg::Value(max_probes)],
                );

                builder.switch_to_block(probe_loop);
                let slot_idx_ptr = self.idx_to_ptr(builder, slot_param);
                let slot_byte_off = builder.ins().ishl_imm_s(slot_idx_ptr, 3);
                let slot_addr = builder.ins().iadd(fast_ptr, slot_byte_off);
                let slot_word =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), slot_addr, 0);
                let cur_atom = builder.ins().ireduce(types::I32, slot_word);
                let matched = builder.ins().icmp(IntCC::Equal, cur_atom, d_atom_p1);
                let hit_blk = builder.create_block();
                let not_hit_blk = builder.create_block();
                builder.ins().brif(matched, hit_blk, &[], not_hit_blk, &[]);

                builder.switch_to_block(hit_blk);
                let entry_idx_u64 = builder.ins().ushr_imm_u(slot_word, 32);
                let entry_idx_ptr = if self.ptr_ty == types::I64 {
                    entry_idx_u64
                } else {
                    builder.ins().ireduce(self.ptr_ty, entry_idx_u64)
                };
                let entries_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    dict_ptr,
                    DictProperties::ENTRIES_PTR_OFFSET as i32,
                );
                let entry_stride = builder
                    .ins()
                    .iconst(self.ptr_ty, DictProperties::ENTRY_STRIDE as i64);
                let entry_off = builder.ins().imul(entry_idx_ptr, entry_stride);
                let entry_addr = builder.ins().iadd(entries_ptr, entry_off);
                let hit_val = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    entry_addr,
                    DictProperties::ENTRY_VALUE_OFFSET as i32,
                );
                builder.ins().jump(done_blk, &[BlockArg::Value(hit_val)]);

                builder.switch_to_block(not_hit_blk);
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, cur_atom, 0);
                let step_blk = builder.create_block();
                builder.ins().brif(is_empty, miss_blk, &[], step_blk, &[]);

                builder.switch_to_block(step_blk);
                let next_left = builder.ins().iadd_imm_s(left_param, -1);
                let keep_going = builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThan, next_left, 0);
                let next_slot_raw = builder.ins().iadd_imm_s(slot_param, 1);
                let next_slot = builder.ins().band(next_slot_raw, fast_mask);
                builder.ins().brif(
                    keep_going,
                    probe_loop,
                    &[BlockArg::Value(next_slot), BlockArg::Value(next_left)],
                    dict_leaf_blk,
                    &[],
                );

                builder.switch_to_block(dict_leaf_blk);
                let leaf_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, get_index_dict_leaf) as i32,
                );
                let leaf_call = builder.ins().call_indirect(
                    self.array_push_one_sig,
                    leaf_ptr,
                    &[self.ctx_ptr, ob, kb],
                );
                let leaf_res = builder.inst_results(leaf_call)[0];
                let leaf_miss = builder.ins().icmp_imm_s(IntCC::Equal, leaf_res, TAG_EMPTY);
                builder.ins().brif(
                    leaf_miss,
                    miss_blk,
                    &[],
                    done_blk,
                    &[BlockArg::Value(leaf_res)],
                );

                builder.switch_to_block(probe_pre_blk);
                let obj_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), obj_hdr, 0);
                let key_hdr = self.emit_arena_hdr(builder, key_cell);
                let atom_plus_one =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), key_hdr, 8);
                self.emit_mega_prop_probe(
                    builder,
                    obj_hdr,
                    obj_shape,
                    atom_plus_one,
                    done_blk,
                    miss_blk,
                );

                builder.switch_to_block(miss_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, get_index) as i32,
                );
                let call = builder.ins().call_indirect(
                    self.array_push_one_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, kb],
                );
                let res = builder.inst_results(call)[0];
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::HasProp { key, obj, frame } => {
                let (Some((kv, kr)), Some((ov, or))) = (self.get_val(*key), self.get_val(*obj))
                else {
                    return false;
                };
                let kb = self.box_to_i64(builder, kv, kr);
                let ob = self.box_to_i64(builder, ov, or);
                let pc = self.graph.frames.get(*frame as usize).map_or(0, |fs| fs.pc);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, runtime_op) as i32,
                );
                let op_v = builder
                    .ins()
                    .iconst(types::I32, i64::from(crate::vm::RuntimeOp::In as u32));
                let imm_v = builder.ins().iconst(types::I32, 0);
                let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
                let call = builder.ins().call_indirect(
                    self.runtime_op_sig,
                    fn_ptr,
                    &[self.ctx_ptr, op_v, imm_v, kb, ob, pc_v],
                );
                let res = builder.inst_results(call)[0];
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::ObjectKeys { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let pc = self.graph.frames.get(*frame as usize).map_or(0, |fs| fs.pc);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let proto_clean = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, for_in_proto_clean) as i32,
                );
                let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
                let obj_blk = builder.create_block();
                builder.ins().brif(clean_ok, obj_blk, &[], slow_blk, &[]);

                builder.switch_to_block(obj_blk);
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], slow_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let forbidden =
                    CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                let proto_blk = builder.create_block();
                builder.ins().brif(flags_ok, proto_blk, &[], slow_blk, &[]);

                builder.switch_to_block(proto_blk);
                let shape_fast = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let obj_proto_idx = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                let want_proto_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, object_proto_idx) as i32,
                );
                let proto_eq = builder
                    .ins()
                    .icmp(IntCC::Equal, obj_proto_idx, want_proto_idx);
                let bounds_blk = builder.create_block();
                builder.ins().brif(proto_eq, bounds_blk, &[], slow_blk, &[]);

                builder.switch_to_block(bounds_blk);
                let shape_idx = if self.ptr_ty == types::I32 {
                    shape_fast
                } else {
                    builder.ins().uextend(self.ptr_ty, shape_fast)
                };
                let table_len = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, shape_enum_arrays_len) as i32,
                );
                let in_bounds = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThan, shape_idx, table_len);
                let tbl_blk = builder.create_block();
                builder.ins().brif(in_bounds, tbl_blk, &[], slow_blk, &[]);

                builder.switch_to_block(tbl_blk);
                let table_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, shape_enum_arrays_ptr) as i32,
                );
                let byte_off = builder.ins().ishl_imm_u(shape_idx, 3);
                let elem_ptr = builder.ins().iadd(table_ptr, byte_off);
                let arr_bits = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), elem_ptr, 0);
                let has_arr = builder.ins().icmp_imm_s(IntCC::NotEqual, arr_bits, 0);
                builder.ins().brif(
                    has_arr,
                    done_blk,
                    &[BlockArg::Value(arr_bits)],
                    slow_blk,
                    &[],
                );

                if self.graph.hoisted_object_keys.contains(&id) {
                    self.fill_cold_deopt_block_kind(builder, slow_blk, *frame, DeoptKind::Shape);
                } else {
                    builder.switch_to_block(slow_blk);
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    self.flush_promoted_globals(builder);
                    self.flush_fuel(builder);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, runtime_op) as i32,
                    );
                    let op_v = builder.ins().iconst(
                        types::I32,
                        i64::from(crate::vm::RuntimeOp::ObjectKeys as u32),
                    );
                    let imm_v = builder.ins().iconst(types::I32, 0);
                    let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
                    let call = builder.ins().call_indirect(
                        self.runtime_op_sig,
                        fn_ptr,
                        &[self.ctx_ptr, op_v, imm_v, ob, undef_v, pc_v],
                    );
                    let res = builder.inst_results(call)[0];
                    self.reload_promoted_globals(builder, *frame);
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(res)],
                    );
                }

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::ForInSnapShape { obj, .. } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder
                    .ins()
                    .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                let proto_blk = builder.create_block();
                builder.ins().brif(flags_ok, proto_blk, &[], miss_blk, &[]);

                builder.switch_to_block(proto_blk);
                let shape_i32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let proto_idx = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                let hit_blk = builder.create_block();
                let non_null_blk = builder.create_block();
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, proto_idx, 0);
                builder.ins().brif(is_null, hit_blk, &[], non_null_blk, &[]);

                builder.switch_to_block(non_null_blk);
                let ver_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, for_in_ver_ptr) as i32,
                );
                let ver_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ver_ptr, 0);
                let ver_blk = builder.create_block();
                builder.ins().brif(ver_ptr_nz, ver_blk, &[], miss_blk, &[]);

                builder.switch_to_block(ver_blk);
                let max_proto = builder
                    .ins()
                    .iconst(types::I32, i64::from(FOR_IN_MAX_PROTO_IDX));
                let proto_ok =
                    builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, proto_idx, max_proto);
                let ver_u32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
                let max_ver = builder.ins().iconst(types::I32, i64::from(FOR_IN_MAX_VER));
                let ver_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, ver_u32, max_ver);
                let both_ok = builder.ins().band(proto_ok, ver_ok);
                builder.ins().brif(both_ok, hit_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hit_blk);
                let shape_u64 = builder.ins().uextend(types::I64, shape_i32);
                let tag_int = builder.ins().iconst(types::I64, TAG_INT);
                let shape_smi = builder.ins().bor(shape_u64, tag_int);
                builder.ins().jump(done_blk, &[BlockArg::Value(shape_smi)]);

                builder.switch_to_block(miss_blk);
                let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::ForInSnapPacked { obj, .. } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);
                let hit_blk = builder.create_block();
                let packed_param = builder.append_block_param(hit_blk, types::I64);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder
                    .ins()
                    .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                let proto_blk = builder.create_block();
                builder.ins().brif(flags_ok, proto_blk, &[], miss_blk, &[]);

                builder.switch_to_block(proto_blk);
                let proto_idx = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                let null_proto_blk = builder.create_block();
                let non_null_blk = builder.create_block();
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, proto_idx, 0);
                builder
                    .ins()
                    .brif(is_null, null_proto_blk, &[], non_null_blk, &[]);

                builder.switch_to_block(null_proto_blk);
                let null_packed = builder
                    .ins()
                    .iconst(types::I64, (FOR_IN_NO_PROTO << 28) as i64);
                builder.ins().jump(hit_blk, &[BlockArg::Value(null_packed)]);

                builder.switch_to_block(non_null_blk);
                let ver_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, for_in_ver_ptr) as i32,
                );
                let ver_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ver_ptr, 0);
                let ver_blk = builder.create_block();
                builder.ins().brif(ver_ptr_nz, ver_blk, &[], miss_blk, &[]);

                builder.switch_to_block(ver_blk);
                let max_proto = builder
                    .ins()
                    .iconst(types::I32, i64::from(FOR_IN_MAX_PROTO_IDX));
                let proto_ok =
                    builder
                        .ins()
                        .icmp(IntCC::UnsignedLessThanOrEqual, proto_idx, max_proto);
                let ver_u32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
                let max_ver = builder.ins().iconst(types::I32, i64::from(FOR_IN_MAX_VER));
                let ver_ok = builder
                    .ins()
                    .icmp(IntCC::UnsignedLessThanOrEqual, ver_u32, max_ver);
                let both_ok = builder.ins().band(proto_ok, ver_ok);
                let proto_u64 = builder.ins().uextend(types::I64, proto_idx);
                let shifted = builder.ins().ishl_imm_u(proto_u64, 28);
                let ver_u64 = builder.ins().uextend(types::I64, ver_u32);
                let packed = builder.ins().bor(shifted, ver_u64);
                let ok_blk = builder.create_block();
                builder.ins().brif(both_ok, ok_blk, &[], miss_blk, &[]);

                builder.switch_to_block(ok_blk);
                builder.ins().jump(hit_blk, &[BlockArg::Value(packed)]);

                builder.switch_to_block(hit_blk);
                let packed_f64 = builder.ins().fcvt_from_uint(types::F64, packed_param);
                let packed_bits =
                    builder
                        .ins()
                        .bitcast(types::I64, MemFlagsData::new(), packed_f64);
                builder
                    .ins()
                    .jump(done_blk, &[BlockArg::Value(packed_bits)]);

                builder.switch_to_block(miss_blk);
                let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::ForInHasKey {
                obj,
                key,
                snap,
                frame,
            } => {
                let (Some((ov, or)), Some((kv, kr))) = (self.get_val(*obj), self.get_val(*key))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let kb = self.box_to_i64(builder, kv, kr);
                let pc = self.graph.frames.get(*frame as usize).map_or(0, |fs| fs.pc);
                if let Some((snap_shape, snap_packed)) = *snap
                    && let Some(&(po, ps, pp, None, _)) = self.pure_for_in_by_bb.get(&self.cur_bb)
                    && po == *obj
                    && ps == snap_shape
                    && pp == snap_packed
                {
                    let true_v = builder.ins().iconst(types::I64, TAG_TRUE);
                    self.set_val(id, true_v, Repr::Boxed);
                    return true;
                }
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);

                if let Some((snap_shape, snap_packed)) = *snap {
                    if let Some(&(po, ps, pp, Some(pflag_var), _)) =
                        self.pure_for_in_by_bb.get(&self.cur_bb)
                        && po == *obj
                        && ps == snap_shape
                        && pp == snap_packed
                    {
                        let pflag = builder.use_var(pflag_var);
                        let pfast_blk = builder.create_block();
                        let pslow_blk = builder.create_block();
                        builder.set_cold_block(pslow_blk);
                        builder.ins().brif(pflag, pfast_blk, &[], pslow_blk, &[]);
                        builder.switch_to_block(pfast_blk);
                        let true_v = builder.ins().iconst(types::I64, TAG_TRUE);
                        builder.ins().jump(done_blk, &[BlockArg::Value(true_v)]);
                        builder.switch_to_block(pslow_blk);
                    }
                    let (Some((ssv, ssr)), Some((spv, spr))) =
                        (self.get_val(snap_shape), self.get_val(snap_packed))
                    else {
                        return false;
                    };
                    let snap_shape_v = self.box_to_i64(builder, ssv, ssr);
                    let snap_packed_v = self.box_to_i64(builder, spv, spr);

                    let check_obj_blk = builder.create_block();
                    let hdr_blk = builder.create_block();
                    let check_shape_blk = builder.create_block();
                    let check_proto_blk = builder.create_block();
                    let null_proto_blk = builder.create_block();
                    builder.set_cold_block(null_proto_blk);
                    let non_null_proto_blk = builder.create_block();
                    builder.set_cold_block(non_null_proto_blk);
                    let ver_blk = builder.create_block();
                    builder.set_cold_block(ver_blk);
                    let ok_blk = builder.create_block();
                    builder.set_cold_block(ok_blk);
                    let cmp_packed_blk = builder.create_block();
                    builder.set_cold_block(cmp_packed_blk);
                    let cur_packed_u64 = builder.append_block_param(cmp_packed_blk, types::I64);
                    let hit_blk = builder.create_block();

                    let prefix_mask = builder.ins().iconst(types::I64, TAG_PREFIX_MASK);
                    let masked = builder.ins().band(snap_shape_v, prefix_mask);
                    let has_int_tag = builder.ins().icmp_imm_s(IntCC::Equal, masked, TAG_INT);
                    builder
                        .ins()
                        .brif(has_int_tag, check_obj_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_obj_blk);
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                    let addr_ok = builder.ins().band(addr_ok, cell_ok);
                    builder.ins().brif(addr_ok, hdr_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(hdr_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    let flags = builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                    let bad_flags = builder
                        .ins()
                        .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                    let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                    builder
                        .ins()
                        .brif(flags_ok, check_shape_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_shape_blk);
                    let cur_shape_i32 =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                    let snap_shape_i32 = builder.ins().ireduce(types::I32, snap_shape_v);
                    let shape_ok = builder
                        .ins()
                        .icmp(IntCC::Equal, cur_shape_i32, snap_shape_i32);
                    builder
                        .ins()
                        .brif(shape_ok, check_proto_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_proto_blk);
                    let cur_proto_idx =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let proto_clean = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, for_in_proto_clean) as i32,
                    );
                    let want_proto_idx = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, object_proto_idx) as i32,
                    );
                    let clean_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
                    let proto_eq = builder
                        .ins()
                        .icmp(IntCC::Equal, cur_proto_idx, want_proto_idx);
                    let fast_ok = builder.ins().band(clean_nz, proto_eq);
                    let check_null_blk = builder.create_block();
                    builder.set_cold_block(check_null_blk);
                    builder
                        .ins()
                        .brif(fast_ok, hit_blk, &[], check_null_blk, &[]);

                    builder.switch_to_block(check_null_blk);
                    let is_null = builder.ins().icmp_imm_s(IntCC::Equal, cur_proto_idx, 0);
                    builder
                        .ins()
                        .brif(is_null, null_proto_blk, &[], non_null_proto_blk, &[]);

                    builder.switch_to_block(null_proto_blk);
                    let null_packed = builder
                        .ins()
                        .iconst(types::I64, (FOR_IN_NO_PROTO << 28) as i64);
                    builder
                        .ins()
                        .jump(cmp_packed_blk, &[BlockArg::Value(null_packed)]);

                    builder.switch_to_block(non_null_proto_blk);
                    let ver_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, for_in_ver_ptr) as i32,
                    );
                    let ver_ptr_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ver_ptr, 0);
                    builder.ins().brif(ver_ptr_nz, ver_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(ver_blk);
                    let max_proto = builder
                        .ins()
                        .iconst(types::I32, i64::from(FOR_IN_MAX_PROTO_IDX));
                    let proto_ok = builder.ins().icmp(
                        IntCC::UnsignedLessThanOrEqual,
                        cur_proto_idx,
                        max_proto,
                    );
                    let cur_ver_u32 =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), ver_ptr, 0);
                    let max_ver = builder.ins().iconst(types::I32, i64::from(FOR_IN_MAX_VER));
                    let ver_ok =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedLessThanOrEqual, cur_ver_u32, max_ver);
                    let both_ok = builder.ins().band(proto_ok, ver_ok);
                    let proto_u64 = builder.ins().uextend(types::I64, cur_proto_idx);
                    let shifted = builder.ins().ishl_imm_u(proto_u64, 28);
                    let ver_u64 = builder.ins().uextend(types::I64, cur_ver_u32);
                    let packed = builder.ins().bor(shifted, ver_u64);
                    builder.ins().brif(both_ok, ok_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(ok_blk);
                    builder
                        .ins()
                        .jump(cmp_packed_blk, &[BlockArg::Value(packed)]);

                    builder.switch_to_block(cmp_packed_blk);
                    let cur_packed_f64 = builder.ins().fcvt_from_uint(types::F64, cur_packed_u64);
                    let cur_packed_bits =
                        builder
                            .ins()
                            .bitcast(types::I64, MemFlagsData::new(), cur_packed_f64);
                    let packed_eq =
                        builder
                            .ins()
                            .icmp(IntCC::Equal, cur_packed_bits, snap_packed_v);
                    builder.ins().brif(packed_eq, hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(hit_blk);
                    let true_v = builder.ins().iconst(types::I64, TAG_TRUE);
                    builder.ins().jump(done_blk, &[BlockArg::Value(true_v)]);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                }

                builder.switch_to_block(slow_blk);
                self.flush_fuel(builder);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, runtime_op) as i32,
                );
                let op_v = builder.ins().iconst(
                    types::I32,
                    i64::from(crate::vm::RuntimeOp::ForInHasKey as u32),
                );
                let imm_v = builder.ins().iconst(types::I32, 0);
                let pc_v = builder.ins().iconst(types::I32, i64::from(pc));
                let call = builder.ins().call_indirect(
                    self.runtime_op_sig,
                    fn_ptr,
                    &[self.ctx_ptr, op_v, imm_v, ob, kb, pc_v],
                );
                let res = builder.inst_results(call)[0];
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetPropPoly {
                obj,
                name_idx,
                name_atom,
                ic_idx,
                entries,
                is_call_prop,
                is_fn_own,
                frame,
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                if *is_call_prop {
                    self.emit_has_own_prop_call_prop_fast(builder, ob, done_blk);
                }
                let deopt_on_miss = self.graph.hoisted_get_prop_poly.contains(&id);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);
                let mega_blk = if *name_atom != 0 && !deopt_on_miss {
                    let b = builder.create_block();
                    builder.set_cold_block(b);
                    Some(b)
                } else {
                    None
                };
                let poly_miss_blk = mega_blk.unwrap_or(miss_blk);

                let all_own = !entries.is_empty()
                    && entries
                        .iter()
                        .all(|e| matches!(*e, PropGetEntry::Own { .. }));
                let (cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else if all_own && *is_fn_own {
                    // Straight-line fast path for `HeapKind::Function` own property bags:
                    // avoid testing `OBJECT_HANDLE_PREFIX` first and jumping across merge blocks.
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let is_fn =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
                    let cell_off_raw = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off_raw, 0);
                    let hdr_ok = builder.ins().band(arena_ok, is_fn);
                    let hdr_ok = builder.ins().band(hdr_ok, cell_ok);
                    self.branch_if_false(builder, hdr_ok, miss_blk);
                    let fn_hdr = self.emit_arena_hdr(builder, cell_off_raw);
                    let props_cell = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        fn_hdr,
                        crate::heap::FN_PROPS_OFFSET,
                    );
                    let props_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, props_cell, 0);
                    self.branch_if_false(builder, props_ok, miss_blk);
                    let hdr = self.emit_arena_hdr(builder, props_cell);
                    (props_cell, hdr)
                } else if all_own {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let cell_off_raw = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off_raw, 0);
                    self.branch_if_false(builder, arena_ok, miss_blk);
                    self.branch_if_false(builder, cell_ok, miss_blk);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let is_obj =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, OBJECT_HANDLE_PREFIX);
                    let check_fn_blk = builder.create_block();
                    let obj_hdr_blk = builder.create_block();
                    let eff_cell_off = builder.append_block_param(obj_hdr_blk, types::I32);
                    builder.ins().brif(
                        is_obj,
                        obj_hdr_blk,
                        &[BlockArg::Value(cell_off_raw)],
                        check_fn_blk,
                        &[],
                    );

                    builder.switch_to_block(check_fn_blk);
                    let is_fn =
                        builder
                            .ins()
                            .icmp_imm_s(IntCC::Equal, prefix, FUNCTION_HANDLE_PREFIX);
                    self.branch_if_false(builder, is_fn, miss_blk);
                    let fn_hdr = self.emit_arena_hdr(builder, cell_off_raw);
                    let props_cell = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        fn_hdr,
                        crate::heap::FN_PROPS_OFFSET,
                    );
                    let props_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, props_cell, 0);
                    self.branch_if_false(builder, props_ok, miss_blk);
                    builder
                        .ins()
                        .jump(obj_hdr_blk, &[BlockArg::Value(props_cell)]);

                    builder.switch_to_block(obj_hdr_blk);
                    let hdr = self.emit_arena_hdr(builder, eff_cell_off);
                    (eff_cell_off, hdr)
                } else {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    self.branch_if_false(builder, arena_ok, miss_blk);
                    self.branch_if_false(builder, prefix_ok, miss_blk);
                    self.branch_if_false(builder, cell_ok, miss_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    (cell_off, hdr)
                };
                let forbidden =
                    CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                self.branch_if_false(builder, flags_ok, miss_blk);
                let actual_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);

                // Fast path: all entries are own inline properties at the same slot.
                // Combine shape compares with bitwise OR into a single branch to eliminate
                // cycling branch mispredictions on round-robin polymorphic loops.
                let shared_inline_slot = match entries.first() {
                    Some(&PropGetEntry::Own { slot, .. })
                        if (slot as usize) < INLINE_PROP_SLOTS
                            && entries.iter().all(
                                |e| matches!(*e, PropGetEntry::Own { slot: s, .. } if s == slot),
                            ) =>
                    {
                        Some(slot)
                    }
                    _ => None,
                };
                if let Some(slot) = shared_inline_slot {
                    let mut any_match: Option<Value> = None;
                    for entry in entries.iter() {
                        if let PropGetEntry::Own { shape, .. } = *entry {
                            let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                            let eq = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                            any_match = Some(match any_match {
                                Some(acc) => builder.ins().bor(acc, eq),
                                None => eq,
                            });
                        }
                    }
                    if let Some(matched) = any_match {
                        let hit_blk = builder.create_block();
                        builder
                            .ins()
                            .brif(matched, hit_blk, &[], poly_miss_blk, &[]);
                        builder.switch_to_block(hit_blk);
                        let loaded = builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            hdr,
                            (16 + slot * 8) as i32,
                        );
                        self.bump_ic_hit(builder);
                        builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);
                    } else {
                        builder.ins().jump(poly_miss_blk, &[]);
                    }
                } else {
                    for entry in entries.iter() {
                        let hit_blk = builder.create_block();
                        let next_blk = builder.create_block();
                        match *entry {
                            PropGetEntry::Own { shape, slot } => {
                                let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                                let eq = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                                builder.ins().brif(eq, hit_blk, &[], next_blk, &[]);

                                builder.switch_to_block(hit_blk);
                                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                                    builder, cell_off, hdr, slot, miss_blk,
                                );
                                let loaded = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    slot_hdr,
                                    slot_off,
                                );
                                self.bump_ic_hit(builder);
                                builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);
                            }
                            PropGetEntry::Proto1Hop {
                                shape,
                                holder_idx: _,
                                proto_shape,
                                slot,
                            } => {
                                let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                                let eq_shape =
                                    builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                                let recv_proto =
                                    builder
                                        .ins()
                                        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                                let has_proto =
                                    builder.ins().icmp_imm_s(IntCC::NotEqual, recv_proto, 0);
                                let both = builder.ins().band(eq_shape, has_proto);
                                builder.ins().brif(both, hit_blk, &[], next_blk, &[]);

                                builder.switch_to_block(hit_blk);
                                let h_off = recv_proto;
                                let h_hdr = self.emit_arena_hdr(builder, h_off);
                                let h_flags = builder.ins().load(
                                    types::I8,
                                    MemFlagsData::trusted(),
                                    h_hdr,
                                    7,
                                );
                                let h_dict = builder
                                    .ins()
                                    .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                                let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                                let h_shape = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    h_hdr,
                                    0,
                                );
                                let want_h_shape =
                                    builder.ins().iconst(types::I32, i64::from(proto_shape));
                                let h_shape_ok =
                                    builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                                let h_len = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    h_hdr,
                                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                                );
                                let h_slot_ok = builder.ins().icmp_imm_s(
                                    IntCC::UnsignedGreaterThan,
                                    h_len,
                                    i64::from(slot),
                                );
                                let h_ok = builder.ins().band(h_not_dict, h_shape_ok);
                                let h_ok = builder.ins().band(h_ok, h_slot_ok);
                                let h_load_blk = builder.create_block();
                                builder.ins().brif(h_ok, h_load_blk, &[], next_blk, &[]);

                                builder.switch_to_block(h_load_blk);
                                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                                    builder, h_off, h_hdr, slot, miss_blk,
                                );
                                let loaded = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    slot_hdr,
                                    slot_off,
                                );
                                self.bump_ic_hit(builder);
                                builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);
                            }
                            PropGetEntry::Missing {
                                shape,
                                expected_proto_idx,
                            } => {
                                let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                                let eq_shape =
                                    builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                                let recv_proto =
                                    builder
                                        .ins()
                                        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                                let want_proto = builder
                                    .ins()
                                    .iconst(types::I32, i64::from(expected_proto_idx));
                                let eq_proto =
                                    builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                                let both = builder.ins().band(eq_shape, eq_proto);
                                builder.ins().brif(both, hit_blk, &[], next_blk, &[]);

                                builder.switch_to_block(hit_blk);
                                let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                                self.bump_ic_hit(builder);
                                builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);
                            }
                            PropGetEntry::ProtoChain {
                                shape,
                                expected_proto_idx,
                                holder_idx,
                                slot,
                                proto_shape,
                                validity_cell_ptr,
                                expected_version,
                            } => {
                                let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                                let eq_shape =
                                    builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                                let recv_proto =
                                    builder
                                        .ins()
                                        .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                                let want_proto = builder
                                    .ins()
                                    .iconst(types::I32, i64::from(expected_proto_idx));
                                let eq_proto =
                                    builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                                let both = builder.ins().band(eq_shape, eq_proto);
                                builder.ins().brif(both, hit_blk, &[], next_blk, &[]);

                                builder.switch_to_block(hit_blk);
                                let cell_ok = if validity_cell_ptr != 0
                                    && !self
                                        .verified_cells
                                        .contains(&(validity_cell_ptr, expected_version))
                                {
                                    let cell_ptr =
                                        builder.ins().iconst(self.ptr_ty, validity_cell_ptr as i64);
                                    let cur_ver = builder.ins().load(
                                        types::I32,
                                        MemFlagsData::trusted(),
                                        cell_ptr,
                                        0,
                                    );
                                    builder.ins().icmp_imm_s(
                                        IntCC::Equal,
                                        cur_ver,
                                        i64::from(expected_version),
                                    )
                                } else {
                                    builder.ins().iconst(types::I8, 1)
                                };
                                let h_off = builder.ins().iconst(types::I32, i64::from(holder_idx));
                                let h_hdr = self.emit_arena_hdr(builder, h_off);
                                let h_flags = builder.ins().load(
                                    types::I8,
                                    MemFlagsData::trusted(),
                                    h_hdr,
                                    7,
                                );
                                let h_dict = builder
                                    .ins()
                                    .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                                let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                                let h_len = builder.ins().load(
                                    types::I32,
                                    MemFlagsData::trusted(),
                                    h_hdr,
                                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                                );
                                let h_slot_ok = builder.ins().icmp_imm_s(
                                    IntCC::UnsignedGreaterThan,
                                    h_len,
                                    i64::from(slot),
                                );
                                let mut h_ok = builder.ins().band(cell_ok, h_not_dict);
                                h_ok = builder.ins().band(h_ok, h_slot_ok);
                                if let Some(ps) = proto_shape {
                                    let h_shape = builder.ins().load(
                                        types::I32,
                                        MemFlagsData::trusted(),
                                        h_hdr,
                                        0,
                                    );
                                    let want_h_shape =
                                        builder.ins().iconst(types::I32, i64::from(ps));
                                    let h_shape_ok =
                                        builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                                    h_ok = builder.ins().band(h_ok, h_shape_ok);
                                }
                                let h_load_blk = builder.create_block();
                                builder.ins().brif(h_ok, h_load_blk, &[], miss_blk, &[]);

                                builder.switch_to_block(h_load_blk);
                                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                                    builder, h_off, h_hdr, slot, miss_blk,
                                );
                                let loaded = builder.ins().load(
                                    types::I64,
                                    MemFlagsData::trusted(),
                                    slot_hdr,
                                    slot_off,
                                );
                                self.bump_ic_hit(builder);
                                builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);
                            }
                        }
                        builder.switch_to_block(next_blk);
                    }
                    builder.ins().jump(poly_miss_blk, &[]);
                }

                if let Some(mb) = mega_blk {
                    builder.switch_to_block(mb);
                    let atom_plus_one = builder.ins().iconst(types::I32, i64::from(*name_atom));
                    self.emit_mega_prop_probe(
                        builder,
                        hdr,
                        actual_shape,
                        atom_plus_one,
                        done_blk,
                        miss_blk,
                    );
                }

                if deopt_on_miss {
                    self.fill_cold_deopt_block_kind(builder, miss_blk, *frame, DeoptKind::Shape);
                } else {
                    builder.switch_to_block(miss_blk);
                    self.flush_promoted_globals(builder);
                    self.flush_fuel(builder);
                    self.store_resume_pc_for_frame(builder, *frame);
                    let fn_ptr = builder.ins().load(
                        self.ptr_ty,
                        MemFlagsData::trusted().with_readonly(),
                        self.helpers_ptr,
                        offset_of!(JitHelpers, get_prop) as i32,
                    );
                    let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                    let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                    let old_pid = self.emit_fast_call_save_proto_id(builder);
                    let call = builder.ins().call_indirect(
                        self.get_prop_sig,
                        fn_ptr,
                        &[self.ctx_ptr, ob, n_v, ic_v],
                    );
                    let res = builder.inst_results(call)[0];
                    self.emit_fast_call_restore_proto_id(builder, old_pid);
                    self.reload_promoted_globals(builder, *frame);
                    self.emit_check_helper_error_to(
                        builder,
                        *frame,
                        done_blk,
                        &[BlockArg::Value(res)],
                    );
                }

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetSuperProp {
                home,
                pc,
                dst,
                expected_shape,
                expected_proto_idx,
                holder_idx,
                holder_shape,
                holder_slot,
                validity_cell_ptr,
                expected_version,
                frame,
            } => {
                let Some((hv, hr)) = self.get_val(*home) else {
                    return false;
                };
                let hb = self.box_to_i64(builder, hv, hr);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(hb, 32);
                let prefix_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, prefix, OBJECT_HANDLE_PREFIX);
                let home_ok_pre = builder.ins().band(arena_ok, prefix_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(home_ok_pre, hdr_blk, &[], slow_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let home_off = builder.ins().ireduce(types::I32, hb);
                let home_hdr = self.emit_arena_hdr(builder, home_off);
                let home_flags =
                    builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), home_hdr, 7);
                let home_dict = builder
                    .ins()
                    .band_imm_s(home_flags, i64::from(CellFlags::DICT_MODE.bits()));
                let home_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, home_dict, 0);
                let home_shape =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), home_hdr, 0);
                let want_shape = builder.ins().iconst(types::I32, i64::from(*expected_shape));
                let shape_ok = builder.ins().icmp(IntCC::Equal, home_shape, want_shape);
                let home_proto =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), home_hdr, 8);
                let want_proto = builder
                    .ins()
                    .iconst(types::I32, i64::from(*expected_proto_idx));
                let proto_ok = builder.ins().icmp(IntCC::Equal, home_proto, want_proto);
                let mut ok = builder.ins().band(home_not_dict, shape_ok);
                ok = builder.ins().band(ok, proto_ok);

                if *validity_cell_ptr != 0
                    && !self
                        .verified_cells
                        .contains(&(*validity_cell_ptr, *expected_version))
                {
                    let cell_ptr = builder.ins().iconst(self.ptr_ty, *validity_cell_ptr as i64);
                    let cur_ver =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                    let cell_ok = builder.ins().icmp_imm_s(
                        IntCC::Equal,
                        cur_ver,
                        i64::from(*expected_version),
                    );
                    ok = builder.ins().band(ok, cell_ok);
                }

                let holder_blk = builder.create_block();
                builder.ins().brif(ok, holder_blk, &[], slow_blk, &[]);

                builder.switch_to_block(holder_blk);
                let h_off = builder.ins().iconst(types::I32, i64::from(*holder_idx));
                let h_hdr = self.emit_arena_hdr(builder, h_off);
                let h_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), h_hdr, 7);
                let h_dict = builder
                    .ins()
                    .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                let h_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    h_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let h_slot_ok = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    h_len,
                    i64::from(*holder_slot),
                );
                let mut h_ok = builder.ins().band(h_not_dict, h_slot_ok);
                if let Some(ps) = *holder_shape {
                    let h_shape = builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), h_hdr, 0);
                    let want_h_shape = builder.ins().iconst(types::I32, i64::from(ps));
                    let h_shape_ok = builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                    h_ok = builder.ins().band(h_ok, h_shape_ok);
                }
                let h_load_blk = builder.create_block();
                builder.ins().brif(h_ok, h_load_blk, &[], slow_blk, &[]);

                builder.switch_to_block(h_load_blk);
                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                    builder,
                    h_off,
                    h_hdr,
                    *holder_slot,
                    slow_blk,
                );
                let loaded =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), slot_hdr, slot_off);
                self.bump_ic_hit(builder);
                builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);

                let is_inlined = self
                    .graph
                    .frames
                    .get(*frame as usize)
                    .is_some_and(|f| f.caller.is_some());
                if is_inlined {
                    self.fill_cold_deopt_block_kind(builder, slow_blk, *frame, DeoptKind::Shape);
                } else {
                    builder.switch_to_block(slow_blk);
                    let fallback = self.emit_bytecode_op_inner(builder, *pc, Some(*dst), *frame);
                    builder.ins().jump(done_blk, &[BlockArg::Value(fallback)]);
                }

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetPropProxy {
                obj,
                name_idx,
                ic_idx,
                handler_shape,
                trap_slot,
                trap_proto_id,
                target_shape,
                key_str_bits,
                frame,
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                if (*trap_slot as usize) >= INLINE_PROP_SLOTS {
                    return false;
                }
                let ob = self.box_to_i64(builder, ov, or);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);
                let inv_blk = builder.create_block();
                builder.set_cold_block(inv_blk);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);

                // 1. Guard arena_base != 0 and `obj` is a live Proxy handle.
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let obj_pfx = builder.ins().ushr_imm_u(ob, 32);
                let is_proxy = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, obj_pfx, PROXY_HANDLE_PREFIX);
                let p_cell = builder.ins().ireduce(types::I32, ob);
                let p_cell_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, p_cell, 0);
                let p_ok = builder.ins().band(arena_ok, is_proxy);
                let p_ok = builder.ins().band(p_ok, p_cell_nz);
                let p_hdr_blk = builder.create_block();
                builder.ins().brif(p_ok, p_hdr_blk, &[], slow_blk, &[]);

                // 2. Load inline cached target_bits & handler_bits from Proxy cell; guard not revoked.
                builder.switch_to_block(p_hdr_blk);
                let p_hdr = self.emit_arena_hdr(builder, p_cell);
                let target_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    p_hdr,
                    (PROXY_TARGET_OFFSET * 8) as i32,
                );
                let handler_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    p_hdr,
                    (PROXY_HANDLER_OFFSET * 8) as i32,
                );
                let h_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, handler_bits, 0);
                let h_pfx = builder.ins().ushr_imm_u(handler_bits, 32);
                let h_is_obj = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, h_pfx, OBJECT_HANDLE_PREFIX);
                let h_cell = builder.ins().ireduce(types::I32, handler_bits);
                let h_cell_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, h_cell, 0);
                let h_ok = builder.ins().band(h_nz, h_is_obj);
                let h_ok = builder.ins().band(h_ok, h_cell_nz);
                let h_hdr_blk = builder.create_block();
                builder.ins().brif(h_ok, h_hdr_blk, &[], slow_blk, &[]);

                // 3. Guard handler is plain non-dict Object with expected handler_shape.
                builder.switch_to_block(h_hdr_blk);
                let h_hdr = self.emit_arena_hdr(builder, h_cell);
                let h_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), h_hdr, 7);
                let h_bad_mask = CellFlags::DICT_MODE.bits()
                    | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits()
                    | CellFlags::HAS_HOST_DATA.bits();
                let h_bad = builder.ins().band_imm_s(h_flags, i64::from(h_bad_mask));
                let h_flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, h_bad, 0);
                let h_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), h_hdr, 0);
                let h_shape_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, h_shape, i64::from(*handler_shape));
                let h_guard_ok = builder.ins().band(h_flags_ok, h_shape_ok);
                let trap_blk = builder.create_block();
                builder.ins().brif(h_guard_ok, trap_blk, &[], slow_blk, &[]);

                // 4. Load trap from handler inline slot and guard Function, proto_id, direct, realm, !bound.
                builder.switch_to_block(trap_blk);
                let trap_bits = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    h_hdr,
                    ((OBJ_INLINE_OFFSET + u32::from(*trap_slot)) * 8) as i32,
                );
                let t_pfx = builder.ins().ushr_imm_u(trap_bits, 32);
                let trap_is_fn =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, t_pfx, FUNCTION_HANDLE_PREFIX);
                let fn_cell = builder.ins().ireduce(types::I32, trap_bits);
                let fn_cell_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fn_cell, 0);
                let fn_ok0 = builder.ins().band(trap_is_fn, fn_cell_nz);
                let fn_hdr_blk = builder.create_block();
                builder.ins().brif(fn_ok0, fn_hdr_blk, &[], slow_blk, &[]);

                builder.switch_to_block(fn_hdr_blk);
                let fn_hdr = self.emit_arena_hdr(builder, fn_cell);
                let actual_pid = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), fn_hdr, 0);
                let pid_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, actual_pid, i64::from(*trap_proto_id));
                let fn_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), fn_hdr, 7);
                let direct_bit = builder
                    .ins()
                    .band_imm_s(fn_flags, i64::from(FN_FLAG_DIRECT.bits()));
                let is_direct = builder.ins().icmp_imm_s(IntCC::NotEqual, direct_bit, 0);
                let fn_state = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    fn_hdr,
                    FN_STATE_OFFSET,
                );
                let fn_realm_idx = builder
                    .ins()
                    .ushr_imm_s(fn_state, i64::from(FN_STATE_REALM_SHIFT));
                let ctx_realm_idx = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, realm_index) as i32,
                );
                let same_realm = builder
                    .ins()
                    .icmp(IntCC::Equal, fn_realm_idx, ctx_realm_idx);
                let bound_bit = builder
                    .ins()
                    .band_imm_s(fn_state, i64::from(FN_STATE_BOUND_THIS));
                let not_bound = builder.ins().icmp_imm_s(IntCC::Equal, bound_bit, 0);
                let fn_ok = builder.ins().band(pid_ok, is_direct);
                let fn_ok = builder.ins().band(fn_ok, same_realm);
                let fn_ok = builder.ins().band(fn_ok, not_bound);
                let dt_check_blk = builder.create_block();
                builder.ins().brif(fn_ok, dt_check_blk, &[], slow_blk, &[]);

                // 5. Load fast_fn_ptr from direct_targets_ptr[trap_proto_id].
                builder.switch_to_block(dt_check_blk);
                let dt_len = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, direct_targets_len) as i32,
                );
                let pid_ptr = builder.ins().iconst(self.ptr_ty, i64::from(*trap_proto_id));
                let dt_ib = builder.ins().icmp(IntCC::UnsignedLessThan, pid_ptr, dt_len);
                let call_load_blk = builder.create_block();
                builder.ins().brif(dt_ib, call_load_blk, &[], slow_blk, &[]);

                builder.switch_to_block(call_load_blk);
                let dt_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, direct_targets_ptr) as i32,
                );
                let dt_stride = builder
                    .ins()
                    .iconst(self.ptr_ty, std::mem::size_of::<DirectCallTarget>() as i64);
                let dt_off = builder.ins().imul(pid_ptr, dt_stride);
                let target_entry = builder.ins().iadd(dt_ptr, dt_off);
                let fast_fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    target_entry,
                    offset_of!(DirectCallTarget, fast_fn_ptr) as i32,
                );
                let fast_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, fast_fn_ptr, 0);
                let call_blk = builder.create_block();
                builder.ins().brif(fast_nz, call_blk, &[], slow_blk, &[]);

                // 6. Call trap directly: fast_fn_ptr(ctx, handler, target, key_str, proxy, undef).
                builder.switch_to_block(call_blk);
                let key_str_v = builder.ins().iconst(types::I64, *key_str_bits as i64);
                let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                self.flush_promoted_globals(builder);
                if self.has_fuel_limit {
                    self.flush_fuel(builder);
                }
                self.store_resume_pc_for_frame(builder, *frame);
                let fc_inst = builder.ins().call_indirect(
                    self.fast_call_sig,
                    fast_fn_ptr,
                    &[
                        self.ctx_ptr,
                        handler_bits,
                        target_bits,
                        key_str_v,
                        ob,
                        undef,
                    ],
                );
                let fc_ret = builder.inst_results(fc_inst)[0];
                if self.has_fuel_limit {
                    self.reload_fuel(builder);
                }
                self.reload_promoted_globals(builder, *frame);
                let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fc_ret, TAG_EMPTY);
                let fc_empty_blk = builder.create_block();
                builder.set_cold_block(fc_empty_blk);
                let post_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_empty, fc_empty_blk, &[], post_blk, &[]);

                builder.switch_to_block(fc_empty_blk);
                let has_err = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, has_error) as i32,
                );
                let is_err = builder.ins().icmp_imm_s(IntCC::NotEqual, has_err, 0);
                let err_blk = builder.create_block();
                builder.set_cold_block(err_blk);
                builder.ins().brif(is_err, err_blk, &[], slow_blk, &[]);
                builder.switch_to_block(err_blk);
                self.emit_check_helper_error_to(
                    builder,
                    *frame,
                    done_blk,
                    &[BlockArg::Value(fc_ret)],
                );

                // 7. ES262 §10.5.8 post-call target invariant guard.
                builder.switch_to_block(post_blk);
                let tgt_pfx = builder.ins().ushr_imm_u(target_bits, 32);
                let tgt_is_obj =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, tgt_pfx, OBJECT_HANDLE_PREFIX);
                let tgt_cell = builder.ins().ireduce(types::I32, target_bits);
                let tgt_cell_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, tgt_cell, 0);
                let tgt_ok0 = builder.ins().band(tgt_is_obj, tgt_cell_nz);
                let tgt_hdr_blk = builder.create_block();
                builder.ins().brif(tgt_ok0, tgt_hdr_blk, &[], inv_blk, &[]);

                builder.switch_to_block(tgt_hdr_blk);
                let tgt_hdr = self.emit_arena_hdr(builder, tgt_cell);
                let tgt_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), tgt_hdr, 7);
                let tgt_bad_mask = CellFlags::DICT_MODE.bits()
                    | CellFlags::FROZEN.bits()
                    | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits()
                    | CellFlags::HAS_HOST_DATA.bits();
                let tgt_bad = builder.ins().band_imm_s(tgt_flags, i64::from(tgt_bad_mask));
                let tgt_flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, tgt_bad, 0);
                let tgt_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), tgt_hdr, 0);
                let tgt_shape_ok =
                    builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, tgt_shape, i64::from(*target_shape));
                let tgt_ok = builder.ins().band(tgt_flags_ok, tgt_shape_ok);
                builder
                    .ins()
                    .brif(tgt_ok, done_blk, &[BlockArg::Value(fc_ret)], inv_blk, &[]);

                // Cold §10.5.8 invariant check fallback when target shape/flags changed.
                builder.switch_to_block(inv_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let inv_fn = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, proxy_get_invariant_check) as i32,
                );
                let inv_call = builder.ins().call_indirect(
                    self.ctx_val_3_sig,
                    inv_fn,
                    &[self.ctx_ptr, target_bits, key_str_v, fc_ret],
                );
                let inv_res = builder.inst_results(inv_call)[0];
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(
                    builder,
                    *frame,
                    done_blk,
                    &[BlockArg::Value(inv_res)],
                );

                // Cold slow fallback for revoked/changed handler/trap/non-fast-call cases.
                builder.switch_to_block(slow_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, get_prop) as i32,
                );
                let name_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let call = builder.ins().call_indirect(
                    self.get_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, name_v, ic_v],
                );
                let res = builder.inst_results(call)[0];
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetArrayProtoProp {
                obj,
                receiver_kind,
                name_idx,
                ic_idx,
                holder_idx,
                proto_shape,
                holder_slot,
                frame,
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);
                let holder_blk = builder.create_block();
                let flags_mem = MemFlagsData::trusted();

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                match *receiver_kind {
                    HeapKind::String => {
                        let is_str =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, prefix, STRING_HANDLE_PREFIX);
                        let realm_proto = builder.ins().load(
                            types::I32,
                            flags_mem,
                            self.ctx_ptr,
                            offset_of!(JitContext, string_proto_idx) as i32,
                        );
                        let want_proto = builder.ins().iconst(types::I32, i64::from(*holder_idx));
                        let proto_ok = builder.ins().icmp(IntCC::Equal, realm_proto, want_proto);
                        let ok = builder.ins().band(arena_ok, is_str);
                        let ok = builder.ins().band(ok, proto_ok);
                        builder.ins().brif(ok, holder_blk, &[], miss_blk, &[]);
                    }
                    HeapKind::Array
                    | HeapKind::RegExp
                    | HeapKind::Map
                    | HeapKind::Set
                    | HeapKind::WeakMap
                    | HeapKind::WeakSet => {
                        let want_prefix = match *receiver_kind {
                            HeapKind::Array => ARRAY_HANDLE_PREFIX,
                            HeapKind::RegExp => REGEXP_HANDLE_PREFIX,
                            HeapKind::Map => MAP_HANDLE_PREFIX,
                            HeapKind::Set => SET_HANDLE_PREFIX,
                            HeapKind::WeakMap => {
                                0xfffd_0000_u32 as i64
                                    | (crate::value::HeapKind::WeakMap as u8 as i64)
                            }
                            HeapKind::WeakSet => {
                                0xfffd_0000_u32 as i64
                                    | (crate::value::HeapKind::WeakSet as u8 as i64)
                            }
                            _ => return false,
                        };
                        let is_kind = builder.ins().icmp_imm_s(IntCC::Equal, prefix, want_prefix);
                        let cell_off = builder.ins().ireduce(types::I32, ob);
                        let off_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                        let kind_ok = builder.ins().band(arena_ok, is_kind);
                        let kind_ok = builder.ins().band(kind_ok, off_nz);
                        let hdr_blk = builder.create_block();
                        builder.ins().brif(kind_ok, hdr_blk, &[], miss_blk, &[]);

                        builder.switch_to_block(hdr_blk);
                        let hdr = self.emit_arena_hdr(builder, cell_off);
                        let recv_proto = builder.ins().load(types::I32, flags_mem, hdr, 8);
                        let want_proto = builder.ins().iconst(types::I32, i64::from(*holder_idx));
                        let proto_ok = builder.ins().icmp(IntCC::Equal, recv_proto, want_proto);
                        let ap_len_ptr = builder.ins().load(
                            self.ptr_ty,
                            flags_mem,
                            self.ctx_ptr,
                            offset_of!(JitContext, array_props_len_ptr) as i32,
                        );
                        let ap_len = builder.ins().load(types::I64, flags_mem, ap_len_ptr, 0);
                        let no_arr_props = builder.ins().icmp_imm_s(IntCC::Equal, ap_len, 0);
                        let mut hdr_ok = builder.ins().band(proto_ok, no_arr_props);
                        if *receiver_kind == HeapKind::Array {
                            let shape = builder.ins().load(types::I32, flags_mem, hdr, 0);
                            let vec_tag =
                                builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                            let inline_tag = builder
                                .ins()
                                .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                            let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);
                            let is_inline = builder.ins().icmp(IntCC::Equal, shape, inline_tag);
                            let shape_ok = builder.ins().bor(is_vec, is_inline);
                            hdr_ok = builder.ins().band(hdr_ok, shape_ok);
                        }
                        builder.ins().brif(hdr_ok, holder_blk, &[], miss_blk, &[]);
                    }
                    _ => return false,
                }

                builder.switch_to_block(holder_blk);
                let h_off = builder.ins().iconst(types::I32, i64::from(*holder_idx));
                let h_hdr = self.emit_arena_hdr(builder, h_off);
                let h_flags = builder.ins().load(types::I8, flags_mem, h_hdr, 7);
                let h_dict = builder
                    .ins()
                    .band_imm_s(h_flags, i64::from(CellFlags::DICT_MODE.bits()));
                let h_not_dict = builder.ins().icmp_imm_s(IntCC::Equal, h_dict, 0);
                let h_shape = builder.ins().load(types::I32, flags_mem, h_hdr, 0);
                let want_h_shape = builder.ins().iconst(types::I32, i64::from(*proto_shape));
                let h_shape_ok = builder.ins().icmp(IntCC::Equal, h_shape, want_h_shape);
                let h_len = builder.ins().load(
                    types::I32,
                    flags_mem,
                    h_hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                let h_slot_ok = builder.ins().icmp_imm_s(
                    IntCC::UnsignedGreaterThan,
                    h_len,
                    i64::from(*holder_slot),
                );
                let h_ok = builder.ins().band(h_not_dict, h_shape_ok);
                let h_ok = builder.ins().band(h_ok, h_slot_ok);
                let load_blk = builder.create_block();
                builder.ins().brif(h_ok, load_blk, &[], miss_blk, &[]);

                builder.switch_to_block(load_blk);
                let (_, slot_hdr, slot_off) = self.emit_arena_slot_addr_checked(
                    builder,
                    h_off,
                    h_hdr,
                    *holder_slot,
                    miss_blk,
                );
                let loaded = builder
                    .ins()
                    .load(types::I64, flags_mem, slot_hdr, slot_off);
                self.bump_ic_hit(builder);
                builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);

                builder.switch_to_block(miss_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let helpers_ptr = self.helpers_ptr_cold(builder);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    helpers_ptr,
                    offset_of!(JitHelpers, get_prop) as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let saved_fp = self.push_lazy_jit_fp(builder);
                let call = builder.ins().call_indirect(
                    self.get_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, ic_v],
                );
                let res = builder.inst_results(call)[0];
                self.pop_lazy_jit_fp(builder, saved_fp);
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.bb_dt_entry_cache = None;
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::ConcatN { parts, frame } => {
                let mut boxed_parts = Vec::with_capacity(parts.len());
                for &p in parts.iter() {
                    let Some((pv, pr)) = self.get_val(p) else {
                        return false;
                    };
                    boxed_parts.push(self.box_to_i64(builder, pv, pr));
                }
                let slot =
                    builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                        cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                        (boxed_parts.len() as u32) * 8,
                        3,
                    ));
                let ptr = builder.ins().stack_addr(self.ptr_ty, slot, 0);
                for (i, &bv) in boxed_parts.iter().enumerate() {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), bv, ptr, (i as i32) * 8);
                }
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let slow_blk = builder.create_block();
                builder.set_cold_block(slow_blk);

                if boxed_parts.len() == 2 {
                    let a = boxed_parts[0];
                    let b = boxed_parts[1];
                    let mem = MemFlagsData::trusted();
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let pa = builder.ins().ushr_imm_u(a, 32);
                    let pb = builder.ins().ushr_imm_u(b, 32);
                    let a_str = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pa, STRING_HANDLE_PREFIX);
                    let b_str = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pb, STRING_HANDLE_PREFIX);
                    let a_off = builder.ins().ireduce(types::I32, a);
                    let b_off = builder.ins().ireduce(types::I32, b);
                    let a_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, a_off, 0);
                    let b_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, b_off, 0);
                    let ok = builder.ins().band(arena_ok, a_str);
                    let ok = builder.ins().band(ok, b_str);
                    let ok = builder.ins().band(ok, a_nz);
                    let ok = builder.ins().band(ok, b_nz);
                    let hdr_blk = builder.create_block();
                    builder.ins().brif(ok, hdr_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(hdr_blk);
                    let a_hdr = self.emit_arena_hdr(builder, a_off);
                    let b_hdr = self.emit_arena_hdr(builder, b_off);
                    let len_a = builder.ins().load(
                        types::I32,
                        mem,
                        a_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let len_b = builder.ins().load(
                        types::I32,
                        mem,
                        b_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let a_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_a, 0);
                    let b_empty = builder.ins().icmp_imm_s(IntCC::Equal, len_b, 0);
                    let any_empty = builder.ins().bor(a_empty, b_empty);
                    let empty_blk = builder.create_block();
                    let bump_blk = builder.create_block();
                    builder.ins().brif(any_empty, empty_blk, &[], bump_blk, &[]);

                    builder.switch_to_block(empty_blk);
                    let empty_res = builder.ins().select(a_empty, b, a);
                    builder.ins().jump(done_blk, &[BlockArg::Value(empty_res)]);

                    builder.switch_to_block(bump_blk);
                    let res2 = self.emit_inline_ascii_concat_2(
                        builder, a_off, b_off, a_hdr, b_hdr, len_a, len_b, slow_blk,
                    );
                    builder.ins().jump(done_blk, &[BlockArg::Value(res2)]);
                } else if boxed_parts.len() == 3 {
                    let a = boxed_parts[0];
                    let b = boxed_parts[1];
                    let c = boxed_parts[2];
                    let mem = MemFlagsData::trusted();
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let pa = builder.ins().ushr_imm_u(a, 32);
                    let pb = builder.ins().ushr_imm_u(b, 32);
                    let pc = builder.ins().ushr_imm_u(c, 32);
                    let a_str = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pa, STRING_HANDLE_PREFIX);
                    let b_str = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pb, STRING_HANDLE_PREFIX);
                    let c_str = builder
                        .ins()
                        .icmp_imm_s(IntCC::Equal, pc, STRING_HANDLE_PREFIX);
                    let a_off = builder.ins().ireduce(types::I32, a);
                    let b_off = builder.ins().ireduce(types::I32, b);
                    let c_off = builder.ins().ireduce(types::I32, c);
                    let a_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, a_off, 0);
                    let b_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, b_off, 0);
                    let c_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, c_off, 0);
                    let ok = builder.ins().band(arena_ok, a_str);
                    let ok = builder.ins().band(ok, b_str);
                    let ok = builder.ins().band(ok, c_str);
                    let ok = builder.ins().band(ok, a_nz);
                    let ok = builder.ins().band(ok, b_nz);
                    let ok = builder.ins().band(ok, c_nz);
                    let hdr_blk = builder.create_block();
                    builder.ins().brif(ok, hdr_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(hdr_blk);
                    let a_hdr = self.emit_arena_hdr(builder, a_off);
                    let b_hdr = self.emit_arena_hdr(builder, b_off);
                    let c_hdr = self.emit_arena_hdr(builder, c_off);
                    let len_a = builder.ins().load(
                        types::I32,
                        mem,
                        a_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let len_b = builder.ins().load(
                        types::I32,
                        mem,
                        b_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let len_c = builder.ins().load(
                        types::I32,
                        mem,
                        c_hdr,
                        STR_UTF16_LEN_BYTE_OFFSET as i32,
                    );
                    let la_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, len_a, 0);
                    let lb_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, len_b, 0);
                    let lc_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, len_c, 0);
                    let flags_a = builder.ins().load(types::I8, mem, a_hdr, 7);
                    let flags_b = builder.ins().load(types::I8, mem, b_hdr, 7);
                    let flags_c = builder.ins().load(types::I8, mem, c_hdr, 7);
                    let all_flags = builder.ins().band(flags_a, flags_b);
                    let all_flags = builder.ins().band(all_flags, flags_c);
                    let ascii_bit = builder
                        .ins()
                        .band_imm_s(all_flags, i64::from(STR_FLAG_ASCII.bits()));
                    let all_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
                    let len_ab = builder.ins().iadd(len_a, len_b);
                    let no_ovf_ab =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, len_ab, len_a);
                    let len_abc = builder.ins().iadd(len_ab, len_c);
                    let no_ovf_abc =
                        builder
                            .ins()
                            .icmp(IntCC::UnsignedGreaterThanOrEqual, len_abc, len_ab);
                    let pre_ok = builder.ins().band(la_nz, lb_nz);
                    let pre_ok = builder.ins().band(pre_ok, lc_nz);
                    let pre_ok = builder.ins().band(pre_ok, all_ascii);
                    let pre_ok = builder.ins().band(pre_ok, no_ovf_ab);
                    let pre_ok = builder.ins().band(pre_ok, no_ovf_abc);
                    let bump_blk = builder.create_block();
                    builder.ins().brif(pre_ok, bump_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(bump_blk);
                    let cell0 = self.emit_young_bump_str_cells(builder, 2, slow_blk);
                    let cell1 = builder.ins().iadd_imm_s(cell0, 4);
                    let (ab_idx, ab_hdr, _) = self.emit_write_ascii_concat_cell(
                        builder, cell0, a_off, b_off, a_hdr, b_hdr, flags_a, flags_b, len_a, len_ab,
                    );
                    let flags_ab = builder.ins().load(types::I8, mem, ab_hdr, 7);
                    let (_, _, res3) = self.emit_write_ascii_concat_cell(
                        builder, cell1, ab_idx, c_off, ab_hdr, c_hdr, flags_ab, flags_c, len_ab,
                        len_abc,
                    );
                    builder.ins().jump(done_blk, &[BlockArg::Value(res3)]);
                } else {
                    builder.ins().jump(slow_blk, &[]);
                }

                builder.switch_to_block(slow_blk);
                self.flush_fuel(builder);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, concat_n) as i32,
                );
                let count_v = builder.ins().iconst(types::I32, boxed_parts.len() as i64);
                let flags_v = builder.ins().iconst(types::I32, 0);
                let call = builder.ins().call_indirect(
                    self.concat_n_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ptr, count_v, flags_v],
                );
                let res = builder.inst_results(call)[0];
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::GetPropMega {
                obj,
                name_idx,
                atom_id,
                ic_idx,
                is_call_prop,
                frame,
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                if *is_call_prop {
                    self.emit_has_own_prop_call_prop_fast(builder, ob, done_blk);
                }
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                let (_cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    self.branch_if_false(builder, arena_ok, miss_blk);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    self.branch_if_false(builder, prefix_ok, miss_blk);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    self.branch_if_false(builder, cell_ok, miss_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    (cell_off, hdr)
                };
                let forbidden =
                    CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                self.branch_if_false(builder, flags_ok, miss_blk);
                let obj_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let atom_plus_one = builder.ins().iconst(types::I32, i64::from(*atom_id + 1));
                self.emit_mega_prop_probe(
                    builder,
                    hdr,
                    obj_shape,
                    atom_plus_one,
                    done_blk,
                    miss_blk,
                );

                builder.switch_to_block(miss_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let helpers_ptr = self.helpers_ptr_cold(builder);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    helpers_ptr,
                    offset_of!(JitHelpers, get_prop) as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let saved_fp = self.push_lazy_jit_fp(builder);
                let call = builder.ins().call_indirect(
                    self.get_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, ic_v],
                );
                let res = builder.inst_results(call)[0];
                self.pop_lazy_jit_fp(builder, saved_fp);
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.bb_dt_entry_cache = None;
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[BlockArg::Value(res)]);

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::LoadField { obj, slot } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let (cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else {
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    self.known_obj_hdr.insert(*obj, (cell_off, hdr));
                    (cell_off, hdr)
                };
                self.bump_ic_hit(builder);
                if (*slot as usize) < INLINE_PROP_SLOTS {
                    let val = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        hdr,
                        (16 + slot * 8) as i32,
                    );
                    self.set_val(id, val, Repr::Boxed);
                } else {
                    let done_blk = builder.create_block();
                    let out_param = builder.append_block_param(done_blk, types::I64);
                    let miss_blk = builder.create_block();
                    builder.set_cold_block(miss_blk);
                    let (_, slot_hdr, slot_off) =
                        self.emit_arena_slot_addr_checked(builder, cell_off, hdr, *slot, miss_blk);
                    let val =
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot_hdr, slot_off);
                    builder.ins().jump(done_blk, &[BlockArg::Value(val)]);
                    builder.switch_to_block(miss_blk);
                    let undef_v = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    builder.ins().jump(done_blk, &[BlockArg::Value(undef_v)]);
                    builder.switch_to_block(done_blk);
                    self.set_val(id, out_param, Repr::Boxed);
                }
            }
            Op::StoreField { obj, slot, val } => {
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let (cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else {
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    self.known_obj_hdr.insert(*obj, (cell_off, hdr));
                    (cell_off, hdr)
                };
                if (*slot as usize) < INLINE_PROP_SLOTS {
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), vb, hdr, (16 + slot * 8) as i32);
                    self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                } else {
                    let done_blk = builder.create_block();
                    let miss_blk = builder.create_block();
                    builder.set_cold_block(miss_blk);
                    let (slot_cell, slot_hdr, slot_off) =
                        self.emit_arena_slot_addr_checked(builder, cell_off, hdr, *slot, miss_blk);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), vb, slot_hdr, slot_off);
                    self.emit_arena_write_barrier(builder, slot_cell, slot_hdr, vb);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(miss_blk);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(done_blk);
                }
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::SetProp {
                obj,
                name_idx,
                ic_idx,
                val,
                define_own,
                frame,
            } => {
                if !*define_own
                    && let Some(ok) =
                        self.try_emit_promoted_global_this_set(builder, id, *name_idx, *val, *frame)
                {
                    return ok;
                }
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let done_blk = builder.create_block();
                if !*define_own {
                    let slow_blk = builder.create_block();
                    builder.set_cold_block(slow_blk);
                    self.emit_try_global_this_set_fast(
                        builder, ob, *name_idx, vb, done_blk, slow_blk,
                    );
                    builder.switch_to_block(slow_blk);
                }
                self.flush_fuel(builder);
                let helper_off = if *define_own {
                    offset_of!(JitHelpers, define_own_prop)
                } else {
                    offset_of!(JitHelpers, set_prop)
                };
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    helper_off as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let _ = builder.ins().call_indirect(
                    self.set_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, vb, ic_v],
                );
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[]);
                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::SetPropMega {
                obj,
                name_idx,
                atom_id,
                ic_idx,
                val,
                frame,
            } => {
                if let Some(ok) =
                    self.try_emit_promoted_global_this_set(builder, id, *name_idx, *val, *frame)
                {
                    return ok;
                }
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let done_blk = builder.create_block();
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                let non_global_blk = builder.create_block();
                self.emit_try_global_this_set_fast(
                    builder,
                    ob,
                    *name_idx,
                    vb,
                    done_blk,
                    non_global_blk,
                );
                builder.switch_to_block(non_global_blk);

                let (cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    self.branch_if_false(builder, arena_ok, miss_blk);
                    self.branch_if_false(builder, prefix_ok, miss_blk);
                    self.branch_if_false(builder, cell_ok, miss_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    (cell_off, hdr)
                };
                let forbidden =
                    CellFlags::DICT_MODE.bits() | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let obj_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder.ins().band_imm_s(obj_flags, i64::from(forbidden));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                self.branch_if_false(builder, flags_ok, miss_blk);
                let shape_i32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let atom_plus_one_i32 = builder.ins().iconst(types::I32, i64::from(*atom_id + 1));
                let global_this = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, global_this_bits) as i32,
                );
                let not_global = builder.ins().icmp(IntCC::NotEqual, ob, global_this);
                self.branch_if_false(builder, not_global, miss_blk);
                let base_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, mega_prop_cache_ptr) as i32,
                );
                let base_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, base_ptr, 0);
                self.branch_if_false(builder, base_ok, miss_blk);
                let atom_nz = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, atom_plus_one_i32, 0);
                self.branch_if_false(builder, atom_nz, miss_blk);
                let hash_mul = builder
                    .ins()
                    .iconst(types::I32, i64::from(crate::vm::MEGA_PROP_HASH_MUL));
                let h1 = builder.ins().imul(shape_i32, hash_mul);
                let h2 = builder.ins().bxor(h1, atom_plus_one_i32);
                let idx_i32 = builder
                    .ins()
                    .band_imm_s(h2, i64::from(crate::vm::MEGA_PROP_CACHE_MASK >> 1));
                let idx_ptr = if self.ptr_ty == types::I32 {
                    idx_i32
                } else {
                    builder.ins().uextend(self.ptr_ty, idx_i32)
                };
                let byte_off = builder.ins().ishl_imm_s(idx_ptr, 6);
                let entry_ptr = builder.ins().iadd(base_ptr, byte_off);

                let cached_shape =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 0);
                let cached_atom =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 4);
                let slot_and_flags =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 8);
                let new_shape_id_0 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 12);

                let sh_ok = builder.ins().icmp(IntCC::Equal, cached_shape, shape_i32);
                let at_ok = builder
                    .ins()
                    .icmp(IntCC::Equal, cached_atom, atom_plus_one_i32);
                let key_ok = builder.ins().band(sh_ok, at_ok);

                let way1_blk = builder.create_block();
                let flag_chk_blk = builder.create_block();
                let hit_slot_and_flags = builder.append_block_param(flag_chk_blk, types::I32);
                let new_shape_id = builder.append_block_param(flag_chk_blk, types::I32);
                let trans_chk_blk = builder.create_block();
                let store_blk = builder.create_block();
                let store_new_shape = builder.append_block_param(store_blk, types::I32);
                builder.ins().brif(
                    key_ok,
                    flag_chk_blk,
                    &[
                        BlockArg::Value(slot_and_flags),
                        BlockArg::Value(new_shape_id_0),
                    ],
                    way1_blk,
                    &[],
                );

                builder.switch_to_block(way1_blk);
                let cached_shape1 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 32);
                let cached_atom1 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 36);
                let slot_and_flags1 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 40);
                let new_shape_id_1 =
                    builder
                        .ins()
                        .load(types::I32, MemFlagsData::trusted(), entry_ptr, 44);
                let sh_ok1 = builder.ins().icmp(IntCC::Equal, cached_shape1, shape_i32);
                let at_ok1 = builder
                    .ins()
                    .icmp(IntCC::Equal, cached_atom1, atom_plus_one_i32);
                let key_ok1 = builder.ins().band(sh_ok1, at_ok1);
                builder.ins().brif(
                    key_ok1,
                    flag_chk_blk,
                    &[
                        BlockArg::Value(slot_and_flags1),
                        BlockArg::Value(new_shape_id_1),
                    ],
                    miss_blk,
                    &[],
                );

                // Fast path A: existing writable own data property.
                builder.switch_to_block(flag_chk_blk);
                let slot_idx = builder.ins().band_imm_s(
                    hit_slot_and_flags,
                    i64::from(crate::vm::MegaPropEntry::SLOT_MASK),
                );
                let flags = builder.ins().ushr_imm_u(
                    hit_slot_and_flags,
                    i64::from(crate::vm::MegaPropEntry::FLAGS_SHIFT),
                );
                let want_flags = crate::vm::MegaPropEntry::FLAG_OWN_DATA
                    | crate::vm::MegaPropEntry::FLAG_WRITABLE;
                let fl_bits = builder.ins().band_imm_s(flags, i64::from(want_flags));
                let fl_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::Equal, fl_bits, i64::from(want_flags));
                let zero_i32 = builder.ins().iconst(types::I32, 0);
                builder.ins().brif(
                    fl_ok,
                    store_blk,
                    &[BlockArg::Value(zero_i32)],
                    trans_chk_blk,
                    &[],
                );

                // Fast path B: shape transition adding a writable own data property on an
                // extensible ordinary object whose direct proto is clean `Object.prototype`.
                builder.switch_to_block(trans_chk_blk);
                let tr_bit = builder
                    .ins()
                    .band_imm_s(flags, i64::from(crate::vm::MegaPropEntry::FLAG_TRANSITION));
                let is_tr = builder.ins().icmp_imm_s(IntCC::NotEqual, tr_bit, 0);
                let ns_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, new_shape_id, 0);
                let proto_clean = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, object_proto_clean) as i32,
                );
                let clean_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, proto_clean, 0);
                let ext_bit = builder
                    .ins()
                    .band_imm_s(obj_flags, i64::from(CellFlags::EXTENSIBLE.bits()));
                let ext_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
                let obj_proto = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                let ctx_obj_proto_u64 = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    (offset_of!(JitContext, alloc)
                        + offset_of!(crate::jit::runtime::JitAllocState, object_proto))
                        as i32,
                );
                let ctx_obj_proto = builder.ins().ireduce(types::I32, ctx_obj_proto_u64);
                let proto_ok = builder.ins().icmp(IntCC::Equal, obj_proto, ctx_obj_proto);
                let tr_ok = builder.ins().band(is_tr, ns_nz);
                let tr_ok = builder.ins().band(tr_ok, clean_ok);
                let tr_ok = builder.ins().band(tr_ok, ext_ok);
                let tr_ok = builder.ins().band(tr_ok, proto_ok);
                builder.ins().brif(
                    tr_ok,
                    store_blk,
                    &[BlockArg::Value(new_shape_id)],
                    miss_blk,
                    &[],
                );

                builder.switch_to_block(store_blk);
                let is_inline = builder.ins().icmp_imm_s(
                    IntCC::UnsignedLessThan,
                    slot_idx,
                    INLINE_PROP_SLOTS as i64,
                );
                let inline_blk = builder.create_block();
                let ov_check_blk = builder.create_block();
                let ov_hdr_blk = builder.create_block();
                let ov_store_blk = builder.create_block();
                let shape_upd_blk = builder.create_block();
                let shape_done_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_inline, inline_blk, &[], ov_check_blk, &[]);

                // Inline slot store + write barrier on object cell.
                builder.switch_to_block(inline_blk);
                let in_idx_ptr = if self.ptr_ty == types::I32 {
                    slot_idx
                } else {
                    builder.ins().uextend(self.ptr_ty, slot_idx)
                };
                let in_off = builder.ins().ishl_imm_s(in_idx_ptr, 3);
                let in_addr = builder.ins().iadd(hdr, in_off);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), vb, in_addr, 16);
                self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                let upd_in = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, store_new_shape, 0);
                builder
                    .ins()
                    .brif(upd_in, shape_upd_blk, &[], shape_done_blk, &[]);

                // Overflow slot store + write barrier on overflow KIND_SLOTS cell.
                builder.switch_to_block(ov_check_blk);
                let ov = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                let ov_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                builder.ins().brif(ov_nz, ov_hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(ov_hdr_blk);
                let ov_hdr = self.emit_arena_hdr(builder, ov);
                let ov_len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                let ov_cap = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 20);
                let inline_cnt = builder.ins().iconst(types::I32, INLINE_PROP_SLOTS as i64);
                let ov_idx = builder.ins().isub(slot_idx, inline_cnt);
                let is_ov_tr = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, store_new_shape, 0);
                let ov_in_len = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_len);
                let ov_at_len = builder.ins().icmp(IntCC::Equal, ov_idx, ov_len);
                let ov_in_cap = builder.ins().icmp(IntCC::UnsignedLessThan, ov_idx, ov_cap);
                let ov_tr_ok = builder.ins().band(ov_at_len, ov_in_cap);
                let ov_can_store = builder.ins().select(is_ov_tr, ov_tr_ok, ov_in_len);
                builder
                    .ins()
                    .brif(ov_can_store, ov_store_blk, &[], miss_blk, &[]);

                builder.switch_to_block(ov_store_blk);
                let ov_idx_ptr = if self.ptr_ty == types::I32 {
                    ov_idx
                } else {
                    builder.ins().uextend(self.ptr_ty, ov_idx)
                };
                let ov_off = builder.ins().ishl_imm_s(ov_idx_ptr, 3);
                let ov_addr = builder.ins().iadd(ov_hdr, ov_off);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), vb, ov_addr, 24);
                self.emit_arena_write_barrier(builder, ov, ov_hdr, vb);
                let ov_upd_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_ov_tr, ov_upd_blk, &[], shape_done_blk, &[]);

                builder.switch_to_block(ov_upd_blk);
                let new_ov_len = builder.ins().iadd_imm_s(ov_idx, 1);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), new_ov_len, ov_hdr, 16);
                builder.ins().jump(shape_upd_blk, &[]);

                builder.switch_to_block(shape_upd_blk);
                let new_slot_len = builder.ins().iadd_imm_s(slot_idx, 1);
                builder.ins().store(
                    MemFlagsData::trusted(),
                    new_slot_len,
                    hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), store_new_shape, hdr, 0);
                builder.ins().jump(shape_done_blk, &[]);

                builder.switch_to_block(shape_done_blk);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(miss_blk);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, set_prop) as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let _ = builder.ins().call_indirect(
                    self.set_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, vb, ic_v],
                );
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[]);

                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::SetPropPoly {
                obj,
                name_idx,
                ic_idx,
                val,
                entries,
                transitions,
                define_own,
                frame,
            } => {
                if !*define_own
                    && let Some(ok) =
                        self.try_emit_promoted_global_this_set(builder, id, *name_idx, *val, *frame)
                {
                    return ok;
                }
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let done_blk = builder.create_block();
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                if !*define_own {
                    let non_global_blk = builder.create_block();
                    self.emit_try_global_this_set_fast(
                        builder,
                        ob,
                        *name_idx,
                        vb,
                        done_blk,
                        non_global_blk,
                    );
                    builder.switch_to_block(non_global_blk);
                }

                let (cell_off, hdr) = if let Some(&cached) = self.known_obj_hdr.get(obj) {
                    cached
                } else {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    self.branch_if_false(builder, arena_ok, miss_blk);
                    self.branch_if_false(builder, prefix_ok, miss_blk);
                    self.branch_if_false(builder, cell_ok, miss_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    (cell_off, hdr)
                };
                let forbidden = CellFlags::DICT_MODE.bits()
                    | CellFlags::IS_PROTOTYPE.bits()
                    | CellFlags::FROZEN.bits()
                    | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden));
                let flags_ok = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                self.branch_if_false(builder, flags_ok, miss_blk);
                let actual_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);

                for entry in entries.iter() {
                    let hit_blk = builder.create_block();
                    let next_blk = builder.create_block();
                    let want_shape = builder.ins().iconst(types::I32, i64::from(entry.shape));
                    let eq = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                    builder.ins().brif(eq, hit_blk, &[], next_blk, &[]);

                    builder.switch_to_block(hit_blk);
                    let (slot_cell, slot_hdr, slot_off) = self
                        .emit_arena_slot_addr_checked(builder, cell_off, hdr, entry.slot, miss_blk);
                    builder
                        .ins()
                        .store(MemFlagsData::trusted(), vb, slot_hdr, slot_off);
                    self.emit_arena_write_barrier(builder, slot_cell, slot_hdr, vb);
                    builder.ins().jump(done_blk, &[]);
                    builder.switch_to_block(next_blk);
                }

                if !transitions.is_empty() {
                    let global_bits = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, global_this_bits) as i32,
                    );
                    let not_global = builder.ins().icmp(IntCC::NotEqual, ob, global_bits);
                    let ext_bit = builder
                        .ins()
                        .band_imm_s(flags, i64::from(CellFlags::EXTENSIBLE.bits()));
                    let is_ext = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
                    let tr_gate = builder.ins().band(not_global, is_ext);
                    let tr_dispatch_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(tr_gate, tr_dispatch_blk, &[], miss_blk, &[]);

                    builder.switch_to_block(tr_dispatch_blk);
                    let actual_proto =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let slot_len = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        hdr,
                        (16 + INLINE_PROP_SLOTS * 8) as i32,
                    );
                    for tr in transitions.iter() {
                        let want_shape = builder.ins().iconst(types::I32, i64::from(tr.old_shape));
                        let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                        let proto_ok = if !*define_own && tr.expected_proto_idx != 0 {
                            self.emit_proto_or_clean_obj_proto_ok(
                                builder,
                                actual_proto,
                                tr.expected_proto_idx,
                            )
                        } else {
                            let want_proto = builder
                                .ins()
                                .iconst(types::I32, i64::from(tr.expected_proto_idx));
                            builder.ins().icmp(IntCC::Equal, actual_proto, want_proto)
                        };
                        let want_len = builder.ins().iconst(types::I32, i64::from(tr.slot));
                        let len_ok = builder.ins().icmp(IntCC::Equal, slot_len, want_len);
                        let mut tr_ok = builder.ins().band(shape_ok, proto_ok);
                        tr_ok = builder.ins().band(tr_ok, len_ok);
                        if !*define_own
                            && tr.validity_cell_ptr != 0
                            && !self
                                .verified_cells
                                .contains(&(tr.validity_cell_ptr, tr.expected_version))
                        {
                            let cell_ptr = builder
                                .ins()
                                .iconst(self.ptr_ty, tr.validity_cell_ptr as i64);
                            let cur_ver = builder.ins().load(
                                types::I32,
                                MemFlagsData::trusted(),
                                cell_ptr,
                                0,
                            );
                            let cell_ok = builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                cur_ver,
                                i64::from(tr.expected_version),
                            );
                            tr_ok = builder.ins().band(tr_ok, cell_ok);
                        }

                        let hit_blk = builder.create_block();
                        let next_tr_blk = builder.create_block();
                        if (tr.slot as usize) < INLINE_PROP_SLOTS {
                            builder.ins().brif(tr_ok, hit_blk, &[], next_tr_blk, &[]);

                            builder.switch_to_block(hit_blk);
                            let new_shape_v =
                                builder.ins().iconst(types::I32, i64::from(tr.new_shape));
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), new_shape_v, hdr, 0);
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                vb,
                                hdr,
                                (16 + tr.slot * 8) as i32,
                            );
                            let next_len = builder.ins().iconst(types::I32, i64::from(tr.slot + 1));
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                next_len,
                                hdr,
                                (16 + INLINE_PROP_SLOTS * 8) as i32,
                            );
                            self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                            builder.ins().jump(done_blk, &[]);
                        } else {
                            let ov_check_blk = builder.create_block();
                            let ov_cap_blk = builder.create_block();
                            let ov_call_blk = builder.create_block();
                            builder.set_cold_block(ov_call_blk);
                            builder
                                .ins()
                                .brif(tr_ok, ov_check_blk, &[], next_tr_blk, &[]);

                            builder.switch_to_block(ov_check_blk);
                            let ov_idx = tr.slot - INLINE_PROP_SLOTS as u32;
                            let ov =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                            let ov_nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                            builder
                                .ins()
                                .brif(ov_nonzero, ov_cap_blk, &[], ov_call_blk, &[]);

                            builder.switch_to_block(ov_cap_blk);
                            let ov_hdr = self.emit_arena_hdr(builder, ov);
                            let ov_len =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                            let ov_cap =
                                builder
                                    .ins()
                                    .load(types::I32, MemFlagsData::trusted(), ov_hdr, 20);
                            let len_eq =
                                builder
                                    .ins()
                                    .icmp_imm_s(IntCC::Equal, ov_len, i64::from(ov_idx));
                            let cap_ok = builder.ins().icmp_imm_s(
                                IntCC::UnsignedGreaterThan,
                                ov_cap,
                                i64::from(ov_idx),
                            );
                            let ov_fast_ok = builder.ins().band(len_eq, cap_ok);
                            builder
                                .ins()
                                .brif(ov_fast_ok, hit_blk, &[], ov_call_blk, &[]);

                            builder.switch_to_block(hit_blk);
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                vb,
                                ov_hdr,
                                (24 + ov_idx * 8) as i32,
                            );
                            let new_ov_len =
                                builder.ins().iconst(types::I32, i64::from(ov_idx + 1));
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), new_ov_len, ov_hdr, 16);
                            let next_len = builder.ins().iconst(types::I32, i64::from(tr.slot + 1));
                            builder.ins().store(
                                MemFlagsData::trusted(),
                                next_len,
                                hdr,
                                (16 + INLINE_PROP_SLOTS * 8) as i32,
                            );
                            let new_shape_v =
                                builder.ins().iconst(types::I32, i64::from(tr.new_shape));
                            builder
                                .ins()
                                .store(MemFlagsData::trusted(), new_shape_v, hdr, 0);
                            self.emit_arena_write_barrier(builder, ov, ov_hdr, vb);
                            builder.ins().jump(done_blk, &[]);

                            builder.switch_to_block(ov_call_blk);
                            self.store_resume_pc_for_frame(builder, *frame);
                            let t_fn = builder.ins().load(
                                self.ptr_ty,
                                MemFlagsData::trusted().with_readonly(),
                                self.helpers_ptr,
                                offset_of!(JitHelpers, set_prop_transition) as i32,
                            );
                            let old_v = builder.ins().iconst(types::I32, i64::from(tr.old_shape));
                            let new_v = builder.ins().iconst(types::I32, i64::from(tr.new_shape));
                            let slot_v = builder.ins().iconst(types::I32, i64::from(tr.slot));
                            let ver_v = builder.ins().iconst(types::I64, 0);
                            let t_call = builder.ins().call_indirect(
                                self.set_prop_transition_sig,
                                t_fn,
                                &[
                                    self.ctx_ptr,
                                    ob,
                                    vb,
                                    old_v,
                                    new_v,
                                    slot_v,
                                    actual_proto,
                                    ver_v,
                                ],
                            );
                            let ok_byte = builder.inst_results(t_call)[0];
                            let call_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ok_byte, 0);
                            builder.ins().brif(call_ok, done_blk, &[], miss_blk, &[]);
                        }
                        builder.switch_to_block(next_tr_blk);
                    }
                }
                builder.ins().jump(miss_blk, &[]);

                builder.switch_to_block(miss_blk);
                self.flush_fuel(builder);
                let helper_off = if *define_own {
                    offset_of!(JitHelpers, define_own_prop)
                } else {
                    offset_of!(JitHelpers, set_prop)
                };
                self.store_resume_pc_for_frame(builder, *frame);
                let fn_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    helper_off as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let _ = builder.ins().call_indirect(
                    self.set_prop_sig,
                    fn_ptr,
                    &[self.ctx_ptr, ob, n_v, vb, ic_v],
                );
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[]);

                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::SetPropTransition {
                obj,
                name_idx,
                ic_idx,
                val,
                old_shape,
                new_shape,
                slot,
                expected_proto_idx,
                validity_cell_ptr,
                expected_version,
                define_own,
                frame,
            } => {
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let done_blk = builder.create_block();
                let hit_blk = builder.create_block();
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                if crate::shape::ShapeId(*old_shape).is_plain()
                    && crate::shape::ShapeId(*new_shape).is_plain()
                {
                    let arena_ok = builder
                        .ins()
                        .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                    let prefix = builder.ins().ushr_imm_u(ob, 32);
                    let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                    let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                    let cell_off = builder.ins().ireduce(types::I32, ob);
                    let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                    let global_bits = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        self.ctx_ptr,
                        offset_of!(JitContext, global_this_bits) as i32,
                    );
                    let not_global = builder.ins().icmp(IntCC::NotEqual, ob, global_bits);
                    let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                    let addr_ok = builder.ins().band(addr_ok, cell_ok);
                    let addr_ok = builder.ins().band(addr_ok, not_global);
                    let hdr_blk = builder.create_block();
                    builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                    builder.switch_to_block(hdr_blk);
                    let hdr = self.emit_arena_hdr(builder, cell_off);
                    let forbidden = CellFlags::DICT_MODE.bits()
                        | CellFlags::IS_PROTOTYPE.bits()
                        | CellFlags::FROZEN.bits()
                        | OBJ_FLAG_HOST_COLLECTION_OVERRIDE.bits();
                    let flags = builder
                        .ins()
                        .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                    let bad_flags = builder.ins().band_imm_s(flags, i64::from(forbidden));
                    let no_bad = builder.ins().icmp_imm_s(IntCC::Equal, bad_flags, 0);
                    let ext_bit = builder
                        .ins()
                        .band_imm_s(flags, i64::from(CellFlags::EXTENSIBLE.bits()));
                    let is_ext = builder.ins().icmp_imm_s(IntCC::NotEqual, ext_bit, 0);
                    let actual_shape =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                    let want_shape = builder.ins().iconst(types::I32, i64::from(*old_shape));
                    let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                    let actual_proto =
                        builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 8);
                    let proto_ok = if !*define_own && *expected_proto_idx != 0 {
                        self.emit_proto_or_clean_obj_proto_ok(
                            builder,
                            actual_proto,
                            *expected_proto_idx,
                        )
                    } else {
                        let want_proto = builder
                            .ins()
                            .iconst(types::I32, i64::from(*expected_proto_idx));
                        builder.ins().icmp(IntCC::Equal, actual_proto, want_proto)
                    };
                    let slot_len = builder.ins().load(
                        types::I32,
                        MemFlagsData::trusted(),
                        hdr,
                        (16 + INLINE_PROP_SLOTS * 8) as i32,
                    );
                    let want_len = builder.ins().iconst(types::I32, i64::from(*slot));
                    let len_ok = builder.ins().icmp(IntCC::Equal, slot_len, want_len);
                    let mut ok = builder.ins().band(no_bad, is_ext);
                    ok = builder.ins().band(ok, shape_ok);
                    ok = builder.ins().band(ok, proto_ok);
                    ok = builder.ins().band(ok, len_ok);
                    if !*define_own
                        && *validity_cell_ptr != 0
                        && !self
                            .verified_cells
                            .contains(&(*validity_cell_ptr, *expected_version))
                    {
                        let cell_ptr = builder.ins().iconst(self.ptr_ty, *validity_cell_ptr as i64);
                        let cur_ver =
                            builder
                                .ins()
                                .load(types::I32, MemFlagsData::trusted(), cell_ptr, 0);
                        let cell_ok = builder.ins().icmp_imm_s(
                            IntCC::Equal,
                            cur_ver,
                            i64::from(*expected_version),
                        );
                        ok = builder.ins().band(ok, cell_ok);
                    }

                    if (*slot as usize) < INLINE_PROP_SLOTS {
                        builder.ins().brif(ok, hit_blk, &[], miss_blk, &[]);

                        builder.switch_to_block(hit_blk);
                        let new_shape_v = builder.ins().iconst(types::I32, i64::from(*new_shape));
                        builder
                            .ins()
                            .store(MemFlagsData::trusted(), new_shape_v, hdr, 0);
                        builder.ins().store(
                            MemFlagsData::trusted(),
                            vb,
                            hdr,
                            (16 + *slot * 8) as i32,
                        );
                        let next_len = builder.ins().iconst(types::I64, i64::from(*slot + 1));
                        builder.ins().store(
                            MemFlagsData::trusted(),
                            next_len,
                            hdr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                        builder.ins().jump(done_blk, &[]);
                    } else {
                        let ov_check_blk = builder.create_block();
                        let ov_cap_blk = builder.create_block();
                        let ov_call_blk = builder.create_block();
                        let ov_call_hit_blk = builder.create_block();
                        builder.ins().brif(ok, ov_check_blk, &[], miss_blk, &[]);

                        builder.switch_to_block(ov_check_blk);
                        let ov_idx = *slot - INLINE_PROP_SLOTS as u32;
                        let ov = builder
                            .ins()
                            .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                        let ov_nonzero = builder.ins().icmp_imm_s(IntCC::NotEqual, ov, 0);
                        builder
                            .ins()
                            .brif(ov_nonzero, ov_cap_blk, &[], ov_call_blk, &[]);

                        builder.switch_to_block(ov_cap_blk);
                        let ov_hdr = self.emit_arena_hdr(builder, ov);
                        let ov_len =
                            builder
                                .ins()
                                .load(types::I32, MemFlagsData::trusted(), ov_hdr, 16);
                        let ov_cap =
                            builder
                                .ins()
                                .load(types::I32, MemFlagsData::trusted(), ov_hdr, 20);
                        let len_eq =
                            builder
                                .ins()
                                .icmp_imm_s(IntCC::Equal, ov_len, i64::from(ov_idx));
                        let cap_ok = builder.ins().icmp_imm_s(
                            IntCC::UnsignedGreaterThan,
                            ov_cap,
                            i64::from(ov_idx),
                        );
                        let ov_fast_ok = builder.ins().band(len_eq, cap_ok);
                        builder
                            .ins()
                            .brif(ov_fast_ok, hit_blk, &[], ov_call_blk, &[]);

                        builder.switch_to_block(hit_blk);
                        builder.ins().store(
                            MemFlagsData::trusted(),
                            vb,
                            ov_hdr,
                            (24 + ov_idx * 8) as i32,
                        );
                        let new_ov_len = builder.ins().iconst(types::I32, i64::from(ov_idx + 1));
                        builder
                            .ins()
                            .store(MemFlagsData::trusted(), new_ov_len, ov_hdr, 16);
                        let next_len = builder.ins().iconst(types::I64, i64::from(*slot + 1));
                        builder.ins().store(
                            MemFlagsData::trusted(),
                            next_len,
                            hdr,
                            (16 + INLINE_PROP_SLOTS * 8) as i32,
                        );
                        let new_shape_v = builder.ins().iconst(types::I32, i64::from(*new_shape));
                        builder
                            .ins()
                            .store(MemFlagsData::trusted(), new_shape_v, hdr, 0);
                        self.emit_arena_write_barrier(builder, ov, ov_hdr, vb);
                        builder.ins().jump(done_blk, &[]);

                        builder.switch_to_block(ov_call_blk);
                        self.store_resume_pc_for_frame(builder, *frame);
                        let t_fn = builder.ins().load(
                            self.ptr_ty,
                            MemFlagsData::trusted().with_readonly(),
                            self.helpers_ptr,
                            offset_of!(JitHelpers, set_prop_transition) as i32,
                        );
                        let old_v = builder.ins().iconst(types::I32, i64::from(*old_shape));
                        let new_v = builder.ins().iconst(types::I32, i64::from(*new_shape));
                        let slot_v = builder.ins().iconst(types::I32, i64::from(*slot));
                        let ver_v = builder.ins().iconst(types::I64, 0);
                        let t_call = builder.ins().call_indirect(
                            self.set_prop_transition_sig,
                            t_fn,
                            &[
                                self.ctx_ptr,
                                ob,
                                vb,
                                old_v,
                                new_v,
                                slot_v,
                                actual_proto,
                                ver_v,
                            ],
                        );
                        let ok_byte = builder.inst_results(t_call)[0];
                        let call_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, ok_byte, 0);
                        builder
                            .ins()
                            .brif(call_ok, ov_call_hit_blk, &[], miss_blk, &[]);

                        builder.switch_to_block(ov_call_hit_blk);
                        builder.ins().jump(done_blk, &[]);
                    }
                } else {
                    builder.ins().jump(miss_blk, &[]);
                }

                builder.switch_to_block(miss_blk);
                self.flush_fuel(builder);
                let helper_off = if *define_own {
                    offset_of!(JitHelpers, define_own_prop)
                } else {
                    offset_of!(JitHelpers, set_prop)
                };
                self.store_resume_pc_for_frame(builder, *frame);
                let sp_fn = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    helper_off as i32,
                );
                let n_v = builder.ins().iconst(types::I32, i64::from(*name_idx));
                let ic_v = builder.ins().iconst(types::I32, i64::from(*ic_idx));
                let old_pid = self.emit_fast_call_save_proto_id(builder);
                let _ = builder.ins().call_indirect(
                    self.set_prop_sig,
                    sp_fn,
                    &[self.ctx_ptr, ob, n_v, vb, ic_v],
                );
                self.emit_fast_call_restore_proto_id(builder, old_pid);
                self.emit_check_helper_error_to(builder, *frame, done_blk, &[]);

                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::GetPrivate {
                obj,
                ic_idx: _,
                entries,
                pc,
                dst,
                frame,
            } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let is_dict = builder
                    .ins()
                    .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, is_dict, 0);
                let dispatch_blk = builder.create_block();
                builder
                    .ins()
                    .brif(not_dict, dispatch_blk, &[], miss_blk, &[]);

                builder.switch_to_block(dispatch_blk);
                let actual_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let slot_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );

                for &(shape, slot) in entries.iter() {
                    let hit_blk = builder.create_block();
                    let next_blk = builder.create_block();
                    let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                    let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                    let in_range = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThan,
                        slot_len,
                        i64::from(slot),
                    );
                    let arm_ok = builder.ins().band(shape_ok, in_range);
                    builder.ins().brif(arm_ok, hit_blk, &[], next_blk, &[]);

                    builder.switch_to_block(hit_blk);
                    let loaded = if (slot as usize) < INLINE_PROP_SLOTS {
                        builder.ins().load(
                            types::I64,
                            MemFlagsData::trusted(),
                            hdr,
                            (16 + slot * 8) as i32,
                        )
                    } else {
                        let (_, slot_hdr, slot_off) = self
                            .emit_arena_slot_addr_checked(builder, cell_off, hdr, slot, miss_blk);
                        builder
                            .ins()
                            .load(types::I64, MemFlagsData::trusted(), slot_hdr, slot_off)
                    };
                    self.bump_ic_hit(builder);
                    builder.ins().jump(done_blk, &[BlockArg::Value(loaded)]);

                    builder.switch_to_block(next_blk);
                }
                builder.ins().jump(miss_blk, &[]);

                let is_inlined = self
                    .graph
                    .frames
                    .get(*frame as usize)
                    .is_some_and(|f| f.caller.is_some());
                if is_inlined {
                    self.fill_cold_deopt_block_kind(builder, miss_blk, *frame, DeoptKind::Shape);
                } else {
                    builder.switch_to_block(miss_blk);
                    let miss_val = self.emit_bytecode_op_inner(builder, *pc, Some(*dst), *frame);
                    builder.ins().jump(done_blk, &[BlockArg::Value(miss_val)]);
                }

                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::SetPrivate {
                obj,
                val,
                ic_idx: _,
                entries,
                pc,
                frame,
            } => {
                let (Some((ov, or)), Some((vv, vr))) = (self.get_val(*obj), self.get_val(*val))
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let done_blk = builder.create_block();
                let miss_blk = builder.create_block();
                builder.set_cold_block(miss_blk);

                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let want_prefix = builder.ins().iconst(types::I64, OBJECT_HANDLE_PREFIX);
                let prefix_ok = builder.ins().icmp(IntCC::Equal, prefix, want_prefix);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let addr_ok = builder.ins().band(arena_ok, prefix_ok);
                let addr_ok = builder.ins().band(addr_ok, cell_ok);
                let hdr_blk = builder.create_block();
                builder.ins().brif(addr_ok, hdr_blk, &[], miss_blk, &[]);

                builder.switch_to_block(hdr_blk);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let is_dict = builder
                    .ins()
                    .band_imm_s(flags, i64::from(CellFlags::DICT_MODE.bits()));
                let not_dict = builder.ins().icmp_imm_s(IntCC::Equal, is_dict, 0);
                let dispatch_blk = builder.create_block();
                builder
                    .ins()
                    .brif(not_dict, dispatch_blk, &[], miss_blk, &[]);

                builder.switch_to_block(dispatch_blk);
                let actual_shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let slot_len = builder.ins().load(
                    types::I32,
                    MemFlagsData::trusted(),
                    hdr,
                    (16 + INLINE_PROP_SLOTS * 8) as i32,
                );

                for &(shape, slot) in entries.iter() {
                    let hit_blk = builder.create_block();
                    let next_blk = builder.create_block();
                    let want_shape = builder.ins().iconst(types::I32, i64::from(shape));
                    let shape_ok = builder.ins().icmp(IntCC::Equal, actual_shape, want_shape);
                    let in_range = builder.ins().icmp_imm_s(
                        IntCC::UnsignedGreaterThan,
                        slot_len,
                        i64::from(slot),
                    );
                    let arm_ok = builder.ins().band(shape_ok, in_range);
                    builder.ins().brif(arm_ok, hit_blk, &[], next_blk, &[]);

                    builder.switch_to_block(hit_blk);
                    if (slot as usize) < INLINE_PROP_SLOTS {
                        builder.ins().store(
                            MemFlagsData::trusted(),
                            vb,
                            hdr,
                            (16 + slot * 8) as i32,
                        );
                        self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                    } else {
                        let (slot_cell, slot_hdr, slot_off) = self
                            .emit_arena_slot_addr_checked(builder, cell_off, hdr, slot, miss_blk);
                        builder
                            .ins()
                            .store(MemFlagsData::trusted(), vb, slot_hdr, slot_off);
                        self.emit_arena_write_barrier(builder, slot_cell, slot_hdr, vb);
                    }
                    self.bump_ic_hit(builder);
                    builder.ins().jump(done_blk, &[]);

                    builder.switch_to_block(next_blk);
                }
                builder.ins().jump(miss_blk, &[]);

                let is_inlined = self
                    .graph
                    .frames
                    .get(*frame as usize)
                    .is_some_and(|f| f.caller.is_some());
                if is_inlined {
                    self.fill_cold_deopt_block_kind(builder, miss_blk, *frame, DeoptKind::Shape);
                } else {
                    builder.switch_to_block(miss_blk);
                    let _ = self.emit_bytecode_op_inner(builder, *pc, None, *frame);
                    builder.ins().jump(done_blk, &[]);
                }

                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }

            // --- Dense Arrays & TypedArrays ---
            Op::CheckSeq { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let _ = self.emit_check_seq_hdr(builder, ob, *frame);
                self.set_val(id, ob, Repr::Boxed);
            }
            Op::CheckDenseVecArray { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let arena_ok = builder
                    .ins()
                    .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let cell_ok = builder.ins().icmp_imm_s(IntCC::NotEqual, cell_off, 0);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let arr_pref = builder.ins().iconst(types::I64, ARRAY_HANDLE_PREFIX);
                let is_arr_h = builder.ins().icmp(IntCC::Equal, prefix, arr_pref);
                let pre_ok = builder.ins().band(arena_ok, cell_ok);
                let pre_ok = builder.ins().band(pre_ok, is_arr_h);
                self.emit_deopt_unless_kind(builder, pre_ok, *frame, DeoptKind::Shape);

                let hdr = self.emit_arena_hdr(builder, cell_off);
                let shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                let not_vec = builder.ins().icmp(IntCC::NotEqual, shape, vec_tag);
                self.emit_deopt_if_kind(builder, not_vec, *frame, DeoptKind::Shape);
                self.set_val(id, ob, Repr::Boxed);
            }
            Op::LoadDenseVecLen { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                let neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, len, 0);
                self.emit_deopt_if(builder, neg, *frame);
                self.set_val(id, len, Repr::I32);
            }
            Op::LoadDenseVecDataPtr { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let data_ptr = builder
                    .ins()
                    .load(self.ptr_ty, MemFlagsData::trusted(), hdr, 24);
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, data_ptr, 0);
                self.emit_deopt_if(builder, is_null, *frame);
                self.set_val(id, data_ptr, Repr::Boxed);
            }
            Op::LoadDenseVecElem { data, idx, frame } => {
                let (Some((data_ptr, _)), Some((iv, ir))) =
                    (self.get_val(*data), self.get_val(*idx))
                else {
                    return false;
                };
                let idx_i32 = self.unbox_index_to_i32(builder, iv, ir, *frame);
                let idx_ext = self.idx_to_ptr(builder, idx_i32);
                let off8 = builder.ins().ishl_imm_s(idx_ext, 3);
                let ep = builder.ins().iadd(data_ptr, off8);
                let raw = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ep, 0);
                let top16 = builder.ins().ushr_imm_u(raw, 48);
                let not_int = builder.ins().icmp_imm_s(IntCC::NotEqual, top16, 0xfff9);
                self.emit_deopt_if_kind(builder, not_int, *frame, DeoptKind::Type);
                let val = builder.ins().ireduce(types::I32, raw);
                self.set_val(id, val, Repr::I32);
            }
            Op::LoadSeqLen { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let len = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 12);
                let neg = builder.ins().icmp_imm_s(IntCC::SignedLessThan, len, 0);
                self.emit_deopt_if(builder, neg, *frame);
                self.set_val(id, len, Repr::I32);
            }
            Op::LoadSeqDataPtr { obj, frame } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let prefix = builder.ins().ushr_imm_u(ob, 32);
                let str_pref = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                let is_str = builder.ins().icmp(IntCC::Equal, prefix, str_pref);
                let str_data_blk = builder.create_block();
                let str_miss_blk = builder.create_block();
                let arr_data_blk = builder.create_block();
                let join_blk = builder.create_block();
                let data_ptr = builder.append_block_param(join_blk, self.ptr_ty);
                builder
                    .ins()
                    .brif(is_str, str_data_blk, &[], arr_data_blk, &[]);

                builder.switch_to_block(str_data_blk);
                let str_data_ptr = self.emit_ascii_str_data_ptr(builder, hdr, str_miss_blk);
                builder
                    .ins()
                    .jump(join_blk, &[BlockArg::Value(str_data_ptr)]);

                builder.switch_to_block(str_miss_blk);
                let zero_ptr = builder.ins().iconst(self.ptr_ty, 0);
                builder.ins().jump(join_blk, &[BlockArg::Value(zero_ptr)]);

                builder.switch_to_block(arr_data_blk);
                let shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                let arr_data_ptr = self.emit_seq_data_ptr(builder, hdr, shape);
                let is_null = builder.ins().icmp_imm_s(IntCC::Equal, arr_data_ptr, 0);
                self.emit_deopt_if(builder, is_null, *frame);
                builder
                    .ins()
                    .jump(join_blk, &[BlockArg::Value(arr_data_ptr)]);

                builder.switch_to_block(join_blk);
                self.set_val(id, data_ptr, Repr::Boxed);
            }
            Op::LoadSeqTag { obj } => {
                let Some((ov, or)) = self.get_val(*obj) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);
                let shape = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), hdr, 0);
                self.set_val(id, shape, Repr::U32);
            }
            Op::CheckBounds { idx, len, frame } => {
                let (Some((iv, ir)), Some((lv, lr))) = (self.get_val(*idx), self.get_val(*len))
                else {
                    return false;
                };
                let ii = self.unbox_index_to_i32(builder, iv, ir, *frame);
                let li = self.convert_repr(builder, lv, lr, Repr::I32);
                let oob = builder
                    .ins()
                    .icmp(IntCC::UnsignedGreaterThanOrEqual, ii, li);
                self.emit_deopt_if_kind(builder, oob, *frame, DeoptKind::Bounds);
                self.set_val(id, ii, Repr::I32);
            }
            Op::CheckNotHole { val, frame } => {
                let Some((vv, vr)) = self.get_val(*val) else {
                    return false;
                };
                let vb = self.box_to_i64(builder, vv, vr);
                let is_hole = builder.ins().icmp_imm_s(IntCC::Equal, vb, TAG_EMPTY);
                self.emit_deopt_if_kind(builder, is_hole, *frame, DeoptKind::Hole);
                self.set_val(id, vb, Repr::Boxed);
            }
            Op::LoadSeqElement {
                obj,
                data,
                tag,
                idx,
                frame,
            } => {
                let (Some((ov, or)), Some((data_ptr, _)), Some((shape, _)), Some((iv, ir))) = (
                    self.get_val(*obj),
                    self.get_val(*data),
                    self.get_val(*tag),
                    self.get_val(*idx),
                ) else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let done_blk = builder.create_block();
                let out_param = builder.append_block_param(done_blk, types::I64);
                if self.pure_for_in_dead_keys.contains(&id)
                    && let Some(&(_, _, _, pflag_opt, _)) = self.pure_for_in_by_bb.get(&self.cur_bb)
                {
                    let Some(pflag_var) = pflag_opt else {
                        let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                        self.set_val(id, undef, Repr::Boxed);
                        return true;
                    };
                    let pflag = builder.use_var(pflag_var);
                    let skip_blk = builder.create_block();
                    let load_slow_blk = builder.create_block();
                    builder.set_cold_block(load_slow_blk);
                    builder.ins().brif(pflag, skip_blk, &[], load_slow_blk, &[]);
                    builder.switch_to_block(skip_blk);
                    let undef = builder.ins().iconst(types::I64, TAG_UNDEFINED);
                    builder.ins().jump(done_blk, &[BlockArg::Value(undef)]);
                    builder.switch_to_block(load_slow_blk);
                }
                let idx_i32 = self.unbox_index_to_i32(builder, iv, ir, *frame);
                let idx_ext = self.idx_to_ptr(builder, idx_i32);

                // Dispatch order: 1) FAST_META_ARRAY (dense Vec array), 2) FAST_META_TA_F64,
                // 3) FAST_META_INLINE_ARRAY, 4) STRING_HANDLE_PREFIX (inline ASCII),
                // 5) all other TypedArray kinds (cold).
                let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);

                let arr_blk = builder.create_block();
                let not_vec_blk = builder.create_block();
                let f64_blk = builder.create_block();
                let not_f64_blk = builder.create_block();
                let str_check_blk = builder.create_block();
                let str_blk = builder.create_block();
                let str_hit_blk = builder.create_block();
                let str_slow_blk = builder.create_block();
                builder.set_cold_block(str_slow_blk);
                let other_ta_blk = builder.create_block();
                builder.ins().brif(is_vec, arr_blk, &[], not_vec_blk, &[]);

                // 1) Dense JS Array / inline Array element load + hole guard.
                builder.switch_to_block(arr_blk);
                let off8 = builder.ins().ishl_imm_s(idx_ext, 3);
                let ep_arr = builder.ins().iadd(data_ptr, off8);
                let raw = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ep_arr, 0);
                let is_hole = builder.ins().icmp_imm_s(IntCC::Equal, raw, TAG_EMPTY);
                self.emit_deopt_if(builder, is_hole, *frame);
                builder.ins().jump(done_blk, &[BlockArg::Value(raw)]);

                // 2) Float64Array element load.
                builder.switch_to_block(not_vec_blk);
                let f64_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_F64));
                let is_f64 = builder.ins().icmp(IntCC::Equal, shape, f64_tag);
                builder.ins().brif(is_f64, f64_blk, &[], not_f64_blk, &[]);

                builder.switch_to_block(f64_blk);
                let off_f64 = builder.ins().ishl_imm_s(idx_ext, 3);
                let ep_f64 = builder.ins().iadd(data_ptr, off_f64);
                let fv = builder
                    .ins()
                    .load(types::F64, MemFlagsData::trusted(), ep_f64, 0);
                let boxed_f64 = self.box_f64(builder, fv);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_f64)]);

                // 3) Inline JS Array shares the exact same element layout as FAST_META_ARRAY.
                builder.switch_to_block(not_f64_blk);
                let inl_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                let is_inl = builder.ins().icmp(IntCC::Equal, shape, inl_tag);
                builder.ins().brif(is_inl, arr_blk, &[], str_check_blk, &[]);

                // 4) Inline ASCII string character read via `JitContext::ascii_chars_ptr`.
                builder.switch_to_block(str_check_blk);
                let str_prefix = builder.ins().ushr_imm_u(ob, 32);
                let str_pref_const = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
                let is_str = builder.ins().icmp(IntCC::Equal, str_prefix, str_pref_const);
                builder.ins().brif(is_str, str_blk, &[], other_ta_blk, &[]);

                builder.switch_to_block(str_blk);
                let str_cell_off = builder.ins().ireduce(types::I32, ob);
                let str_hdr = self.emit_arena_hdr(builder, str_cell_off);
                let str_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), str_hdr, 7);
                let ascii_bit = builder
                    .ins()
                    .band_imm_s(str_flags, i64::from(crate::heap::STR_FLAG_ASCII.bits()));
                let is_ascii = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_bit, 0);
                let has_data = builder.ins().icmp_imm_s(IntCC::NotEqual, data_ptr, 0);
                let ascii_tbl_ptr = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted(),
                    self.ctx_ptr,
                    offset_of!(JitContext, ascii_chars_ptr) as i32,
                );
                let has_tbl = builder.ins().icmp_imm_s(IntCC::NotEqual, ascii_tbl_ptr, 0);
                let str_ok = builder.ins().band(is_ascii, has_data);
                let str_ok = builder.ins().band(str_ok, has_tbl);
                builder
                    .ins()
                    .brif(str_ok, str_hit_blk, &[], str_slow_blk, &[]);

                builder.switch_to_block(str_hit_blk);
                let byte_ptr = builder.ins().iadd(data_ptr, idx_ext);
                let ch_u8 = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), byte_ptr, 0);
                let ch_idx = builder.ins().uextend(self.ptr_ty, ch_u8);
                let ch_off = builder.ins().ishl_imm_s(ch_idx, 3);
                let ch_ptr = builder.ins().iadd(ascii_tbl_ptr, ch_off);
                let ch_bits = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ch_ptr, 0);
                builder.ins().jump(done_blk, &[BlockArg::Value(ch_bits)]);

                builder.switch_to_block(str_slow_blk);
                self.flush_promoted_globals(builder);
                self.flush_fuel(builder);
                self.store_resume_pc_for_frame(builder, *frame);
                let boxed_idx = self.box_i32(builder, idx_i32);
                let get_idx_fn = builder.ins().load(
                    self.ptr_ty,
                    MemFlagsData::trusted().with_readonly(),
                    self.helpers_ptr,
                    offset_of!(JitHelpers, get_index) as i32,
                );
                let str_call = builder.ins().call_indirect(
                    self.array_push_one_sig,
                    get_idx_fn,
                    &[self.ctx_ptr, ob, boxed_idx],
                );
                let str_res = builder.inst_results(str_call)[0];
                self.reload_promoted_globals(builder, *frame);
                self.emit_check_helper_error_to(
                    builder,
                    *frame,
                    done_blk,
                    &[BlockArg::Value(str_res)],
                );

                // 5) All other TypedArray kinds (cold).
                builder.set_cold_block(other_ta_blk);
                builder.switch_to_block(other_ta_blk);
                let i32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_I32));
                let is_i32 = builder.ins().icmp(IntCC::Equal, shape, i32_tag);
                let i32_blk = builder.create_block();
                let more_ta_blk = builder.create_block();
                builder.ins().brif(is_i32, i32_blk, &[], more_ta_blk, &[]);

                builder.switch_to_block(i32_blk);
                let off_i32 = builder.ins().ishl_imm_s(idx_ext, 2);
                let ep_i32 = builder.ins().iadd(data_ptr, off_i32);
                let v_i32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ep_i32, 0);
                let boxed_i32 = self.box_i32(builder, v_i32);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_i32)]);

                builder.switch_to_block(more_ta_blk);
                let u32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U32));
                let is_u32 = builder.ins().icmp(IntCC::Equal, shape, u32_tag);
                let u32_blk = builder.create_block();
                let byte_ta_blk = builder.create_block();
                builder.ins().brif(is_u32, u32_blk, &[], byte_ta_blk, &[]);

                builder.switch_to_block(u32_blk);
                let off_u32 = builder.ins().ishl_imm_s(idx_ext, 2);
                let ep_u32 = builder.ins().iadd(data_ptr, off_u32);
                let v_u32 = builder
                    .ins()
                    .load(types::I32, MemFlagsData::trusted(), ep_u32, 0);
                let boxed_u32 = self.box_u32(builder, v_u32);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_u32)]);

                builder.switch_to_block(byte_ta_blk);
                let u8_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_U8));
                let u8c_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U8C));
                let is_u8 = builder.ins().icmp(IntCC::Equal, shape, u8_tag);
                let is_u8c = builder.ins().icmp(IntCC::Equal, shape, u8c_tag);
                let is_u8_any = builder.ins().bor(is_u8, is_u8c);
                let u8_blk = builder.create_block();
                let rest_ta_blk = builder.create_block();
                builder.ins().brif(is_u8_any, u8_blk, &[], rest_ta_blk, &[]);

                builder.switch_to_block(u8_blk);
                let ep_u8 = builder.ins().iadd(data_ptr, idx_ext);
                let v_u8 = builder
                    .ins()
                    .uload8(types::I32, MemFlagsData::trusted(), ep_u8, 0);
                let boxed_u8 = self.box_i32(builder, v_u8);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_u8)]);

                builder.switch_to_block(rest_ta_blk);
                let f32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_F32));
                let is_f32 = builder.ins().icmp(IntCC::Equal, shape, f32_tag);
                let f32_blk = builder.create_block();
                let small_ta_blk = builder.create_block();
                builder.ins().brif(is_f32, f32_blk, &[], small_ta_blk, &[]);

                builder.switch_to_block(f32_blk);
                let off_f32 = builder.ins().ishl_imm_s(idx_ext, 2);
                let ep_f32 = builder.ins().iadd(data_ptr, off_f32);
                let v_f32 = builder
                    .ins()
                    .load(types::F32, MemFlagsData::trusted(), ep_f32, 0);
                let v_f32_64 = builder.ins().fpromote(types::F64, v_f32);
                let boxed_f32 = self.box_f64(builder, v_f32_64);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_f32)]);

                builder.switch_to_block(small_ta_blk);
                let i8_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_I8));
                let i16_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_I16));
                let u16_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U16));
                let is_i8 = builder.ins().icmp(IntCC::Equal, shape, i8_tag);
                let is_i16 = builder.ins().icmp(IntCC::Equal, shape, i16_tag);
                let is_u16 = builder.ins().icmp(IntCC::Equal, shape, u16_tag);
                let i8_blk = builder.create_block();
                let i16_check_blk = builder.create_block();
                let i16_blk = builder.create_block();
                let u16_check_blk = builder.create_block();
                let u16_blk = builder.create_block();
                let deopt_blk = builder.create_block();
                builder.ins().brif(is_i8, i8_blk, &[], i16_check_blk, &[]);

                builder.switch_to_block(i8_blk);
                let ep_i8 = builder.ins().iadd(data_ptr, idx_ext);
                let v_i8 = builder
                    .ins()
                    .sload8(types::I32, MemFlagsData::trusted(), ep_i8, 0);
                let boxed_i8 = self.box_i32(builder, v_i8);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_i8)]);

                builder.switch_to_block(i16_check_blk);
                builder.ins().brif(is_i16, i16_blk, &[], u16_check_blk, &[]);

                builder.switch_to_block(i16_blk);
                let off_i16 = builder.ins().ishl_imm_s(idx_ext, 1);
                let ep_i16 = builder.ins().iadd(data_ptr, off_i16);
                let v_i16 = builder
                    .ins()
                    .sload16(types::I32, MemFlagsData::trusted(), ep_i16, 0);
                let boxed_i16 = self.box_i32(builder, v_i16);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_i16)]);

                builder.switch_to_block(u16_check_blk);
                builder.ins().brif(is_u16, u16_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(u16_blk);
                let off_u16 = builder.ins().ishl_imm_s(idx_ext, 1);
                let ep_u16 = builder.ins().iadd(data_ptr, off_u16);
                let v_u16 = builder
                    .ins()
                    .uload16(types::I32, MemFlagsData::trusted(), ep_u16, 0);
                let boxed_u16 = self.box_i32(builder, v_u16);
                builder.ins().jump(done_blk, &[BlockArg::Value(boxed_u16)]);

                self.fill_cold_deopt_block(builder, deopt_blk, *frame);
                builder.switch_to_block(done_blk);
                self.set_val(id, out_param, Repr::Boxed);
            }
            Op::StoreSeqElement {
                obj,
                data,
                tag,
                idx,
                val,
                frame,
            } => {
                let (
                    Some((ov, or)),
                    Some((data_ptr, _)),
                    Some((shape, _)),
                    Some((iv, ir)),
                    Some((vv, vr)),
                ) = (
                    self.get_val(*obj),
                    self.get_val(*data),
                    self.get_val(*tag),
                    self.get_val(*idx),
                    self.get_val(*val),
                )
                else {
                    return false;
                };
                let ob = self.box_to_i64(builder, ov, or);
                let vb = self.box_to_i64(builder, vv, vr);
                let idx_i32 = self.unbox_index_to_i32(builder, iv, ir, *frame);
                let idx_ext = self.idx_to_ptr(builder, idx_i32);
                let cell_off = builder.ins().ireduce(types::I32, ob);
                let hdr = self.emit_arena_hdr(builder, cell_off);

                let vec_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_ARRAY));
                let inl_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_INLINE_ARRAY));
                let is_vec = builder.ins().icmp(IntCC::Equal, shape, vec_tag);
                let is_inl = builder.ins().icmp(IntCC::Equal, shape, inl_tag);
                let is_arr = builder.ins().bor(is_vec, is_inl);

                let arr_blk = builder.create_block();
                let ta_blk = builder.create_block();
                let done_blk = builder.create_block();
                builder.ins().brif(is_arr, arr_blk, &[], ta_blk, &[]);

                // Dense JS Array store + frozen/hole guards + GC write barrier.
                builder.switch_to_block(arr_blk);
                let arr_flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let frozen = builder
                    .ins()
                    .band_imm_s(arr_flags, i64::from(CellFlags::FROZEN.bits()));
                let is_frozen = builder.ins().icmp_imm_s(IntCC::NotEqual, frozen, 0);
                self.emit_deopt_if(builder, is_frozen, *frame);
                let off8 = builder.ins().ishl_imm_s(idx_ext, 3);
                let ep_arr = builder.ins().iadd(data_ptr, off8);
                let old_val = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), ep_arr, 0);
                let is_hole = builder.ins().icmp_imm_s(IntCC::Equal, old_val, TAG_EMPTY);
                self.emit_deopt_if(builder, is_hole, *frame);
                builder.ins().store(MemFlagsData::trusted(), vb, ep_arr, 0);
                self.emit_arena_write_barrier(builder, cell_off, hdr, vb);
                builder.ins().jump(done_blk, &[]);

                // TypedArray store fast paths for all 9 element kinds (writable + numeric).
                builder.switch_to_block(ta_blk);
                let flags = builder
                    .ins()
                    .load(types::I8, MemFlagsData::trusted(), hdr, 7);
                let writable = builder
                    .ins()
                    .band_imm_s(flags, i64::from(TA_FLAG_WRITABLE.bits()));
                let not_writable = builder.ins().icmp_imm_s(IntCC::Equal, writable, 0);
                self.emit_deopt_if(builder, not_writable, *frame);

                let is_num = self.is_number(builder, vb);
                self.emit_deopt_unless(builder, is_num, *frame);

                let f64_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_F64));
                let is_f64 = builder.ins().icmp(IntCC::Equal, shape, f64_tag);
                let f64_blk = builder.create_block();
                let f32_check_blk = builder.create_block();
                let f32_blk = builder.create_block();
                let int_ta_blk = builder.create_block();
                let u8c_blk = builder.create_block();
                let int_conv_blk = builder.create_block();
                let int_from_f64_blk = builder.create_block();
                let int_store_blk = builder.create_block();
                let store_i32_blk = builder.create_block();
                let store_i16_chk_blk = builder.create_block();
                let store_i16_blk = builder.create_block();
                let store_i8_blk = builder.create_block();
                let int_i32_p = builder.append_block_param(int_store_blk, types::I32);
                let deopt_blk = builder.create_block();
                builder.ins().brif(is_f64, f64_blk, &[], f32_check_blk, &[]);

                builder.switch_to_block(f64_blk);
                let fv = self.unbox_to_f64(builder, vb, Repr::Boxed);
                let off_f64 = builder.ins().ishl_imm_s(idx_ext, 3);
                let ep_f64 = builder.ins().iadd(data_ptr, off_f64);
                builder.ins().store(MemFlagsData::trusted(), fv, ep_f64, 0);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(f32_check_blk);
                let f32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_F32));
                let is_f32 = builder.ins().icmp(IntCC::Equal, shape, f32_tag);
                builder.ins().brif(is_f32, f32_blk, &[], int_ta_blk, &[]);

                builder.switch_to_block(f32_blk);
                let fv32_64 = self.unbox_to_f64(builder, vb, Repr::Boxed);
                let fv32 = builder.ins().fdemote(types::F32, fv32_64);
                let off_f32 = builder.ins().ishl_imm_s(idx_ext, 2);
                let ep_f32 = builder.ins().iadd(data_ptr, off_f32);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), fv32, ep_f32, 0);
                builder.ins().jump(done_blk, &[]);

                // Remaining kinds are integer TypedArrays: U8C / I8 / U8 / I16 / U16 / I32 / U32.
                builder.switch_to_block(int_ta_blk);
                let u8c_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U8C));
                let is_u8c = builder.ins().icmp(IntCC::Equal, shape, u8c_tag);
                builder.ins().brif(is_u8c, u8c_blk, &[], int_conv_blk, &[]);

                // ES2024 ToUint8Clamp: NaN -> 0, <= 0 -> 0, >= 255 -> 255, half-to-even.
                builder.switch_to_block(u8c_blk);
                let uf = self.unbox_to_f64(builder, vb, Repr::Boxed);
                let zero_f = builder.ins().f64const(0.0);
                let max_f = builder.ins().f64const(255.0);
                let gt_zero = builder.ins().fcmp(FloatCC::GreaterThan, uf, zero_f);
                let clamped_lo = builder.ins().select(gt_zero, uf, zero_f);
                let lt_max = builder.ins().fcmp(FloatCC::LessThan, clamped_lo, max_f);
                let clamped = builder.ins().select(lt_max, clamped_lo, max_f);
                let rounded = builder.ins().nearest(clamped);
                let u8c_i32 = builder.ins().fcvt_to_uint(types::I32, rounded);
                let u8c_i8 = builder.ins().ireduce(types::I8, u8c_i32);
                let ep_u8c = builder.ins().iadd(data_ptr, idx_ext);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), u8c_i8, ep_u8c, 0);
                builder.ins().jump(done_blk, &[]);

                // ToInt32 / ToUint32 conversion for I8, U8, I16, U16, I32, U32.
                builder.switch_to_block(int_conv_blk);
                let is_i = self.is_int(builder, vb);
                let iv_fast = builder.ins().ireduce(types::I32, vb);
                builder.ins().brif(
                    is_i,
                    int_store_blk,
                    &[BlockArg::Value(iv_fast)],
                    int_from_f64_blk,
                    &[],
                );

                // Finite f64 in [-2^52, 2^52] fits exactly in i64; truncating toward zero
                // and reducing to i32 matches ECMAScript ToInt32 / ToUint32.
                builder.switch_to_block(int_from_f64_blk);
                let fv_int = builder.ins().bitcast(types::F64, MemFlagsData::new(), vb);
                let min_f = builder.ins().f64const(-4_503_599_627_370_496.0);
                let max_f_int = builder.ins().f64const(4_503_599_627_370_496.0);
                let ge_min = builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, fv_int, min_f);
                let le_max = builder
                    .ins()
                    .fcmp(FloatCC::LessThanOrEqual, fv_int, max_f_int);
                let in_range = builder.ins().band(ge_min, le_max);
                self.emit_deopt_unless(builder, in_range, *frame);
                let iv_64 = builder.ins().fcvt_to_sint_sat(types::I64, fv_int);
                let iv_conv = builder.ins().ireduce(types::I32, iv_64);
                builder
                    .ins()
                    .jump(int_store_blk, &[BlockArg::Value(iv_conv)]);

                builder.switch_to_block(int_store_blk);
                let i32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_I32));
                let u32_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U32));
                let is_i32 = builder.ins().icmp(IntCC::Equal, shape, i32_tag);
                let is_u32 = builder.ins().icmp(IntCC::Equal, shape, u32_tag);
                let is_w4 = builder.ins().bor(is_i32, is_u32);
                builder
                    .ins()
                    .brif(is_w4, store_i32_blk, &[], store_i16_chk_blk, &[]);

                builder.switch_to_block(store_i32_blk);
                let off_i32 = builder.ins().ishl_imm_s(idx_ext, 2);
                let ep_i32 = builder.ins().iadd(data_ptr, off_i32);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), int_i32_p, ep_i32, 0);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(store_i16_chk_blk);
                let i16_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_I16));
                let u16_tag = builder
                    .ins()
                    .iconst(types::I32, i64::from(FAST_META_TA_U16));
                let is_i16 = builder.ins().icmp(IntCC::Equal, shape, i16_tag);
                let is_u16 = builder.ins().icmp(IntCC::Equal, shape, u16_tag);
                let is_w2 = builder.ins().bor(is_i16, is_u16);
                let store_i8_chk_blk = builder.create_block();
                builder
                    .ins()
                    .brif(is_w2, store_i16_blk, &[], store_i8_chk_blk, &[]);

                builder.switch_to_block(store_i16_blk);
                let off_i16 = builder.ins().ishl_imm_s(idx_ext, 1);
                let ep_i16 = builder.ins().iadd(data_ptr, off_i16);
                let iv_16 = builder.ins().ireduce(types::I16, int_i32_p);
                builder
                    .ins()
                    .store(MemFlagsData::trusted(), iv_16, ep_i16, 0);
                builder.ins().jump(done_blk, &[]);

                builder.switch_to_block(store_i8_chk_blk);
                let i8_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_I8));
                let u8_tag = builder.ins().iconst(types::I32, i64::from(FAST_META_TA_U8));
                let is_i8 = builder.ins().icmp(IntCC::Equal, shape, i8_tag);
                let is_u8 = builder.ins().icmp(IntCC::Equal, shape, u8_tag);
                let is_w1 = builder.ins().bor(is_i8, is_u8);
                builder.ins().brif(is_w1, store_i8_blk, &[], deopt_blk, &[]);

                builder.switch_to_block(store_i8_blk);
                let ep_i8 = builder.ins().iadd(data_ptr, idx_ext);
                let iv_8 = builder.ins().ireduce(types::I8, int_i32_p);
                builder.ins().store(MemFlagsData::trusted(), iv_8, ep_i8, 0);
                builder.ins().jump(done_blk, &[]);

                self.fill_cold_deopt_block(builder, deopt_blk, *frame);
                builder.switch_to_block(done_blk);
                self.set_val(id, vb, Repr::Boxed);
            }
            _ => return false,
        }
        true
    }

    /// Strict equality `lhs === rhs` for NaN-boxed `I64` values (handles `TAG_INT` vs `F64`,
    /// `-0.0 === +0.0`, `NaN !== NaN`, strings, and `BigInt`).
    fn emit_strict_eq_boxed(
        &self,
        builder: &mut FunctionBuilder<'_>,
        lhs: Value,
        rhs: Value,
    ) -> Value {
        let bits_eq = builder.ins().icmp(IntCC::Equal, lhs, rhs);
        let l_is_f64 = self.is_f64(builder, lhs);
        let r_is_f64 = self.is_f64(builder, rhs);
        let l_is_int = self.is_int(builder, lhs);
        let r_is_int = self.is_int(builder, rhs);
        let l_is_num = builder.ins().bor(l_is_f64, l_is_int);
        let r_is_num = builder.ins().bor(r_is_f64, r_is_int);
        let both_num = builder.ins().band(l_is_num, r_is_num);

        let num_blk = builder.create_block();
        let non_num_blk = builder.create_block();
        let done_blk = builder.create_block();
        let out_p = builder.append_block_param(done_blk, types::I8);
        builder.ins().brif(both_num, num_blk, &[], non_num_blk, &[]);

        // Handles f64/f64, int/f64, f64/int, and int/int (`1 === 1.0`, `-0 === 0`, `NaN !== NaN`).
        builder.switch_to_block(num_blk);
        let lf_raw = builder.ins().bitcast(types::F64, MemFlagsData::new(), lhs);
        let li_raw = builder.ins().ireduce(types::I32, lhs);
        let li_f = builder.ins().fcvt_from_sint(types::F64, li_raw);
        let lf = builder.ins().select(l_is_f64, lf_raw, li_f);
        let rf_raw = builder.ins().bitcast(types::F64, MemFlagsData::new(), rhs);
        let ri_raw = builder.ins().ireduce(types::I32, rhs);
        let ri_f = builder.ins().fcvt_from_sint(types::F64, ri_raw);
        let rf = builder.ins().select(r_is_f64, rf_raw, ri_f);
        let feq = builder.ins().fcmp(FloatCC::Equal, lf, rf);
        builder.ins().jump(done_blk, &[BlockArg::Value(feq)]);

        builder.switch_to_block(non_num_blk);
        let check_str_blk = builder.create_block();
        let str_hdr_blk = builder.create_block();
        let str_packed_blk = builder.create_block();
        let str_slow_blk = builder.create_block();
        let bi_eq_blk = builder.create_block();
        let false_i8 = builder.ins().iconst(types::I8, 0);
        let true_i8 = builder.ins().iconst(types::I8, 1);
        builder.ins().brif(
            bits_eq,
            done_blk,
            &[BlockArg::Value(true_i8)],
            check_str_blk,
            &[],
        );

        builder.switch_to_block(check_str_blk);
        let lp = builder.ins().ushr_imm_u(lhs, 32);
        let rp = builder.ins().ushr_imm_u(rhs, 32);
        let str_pref = builder.ins().iconst(types::I64, STRING_HANDLE_PREFIX);
        let l_is_str = builder.ins().icmp(IntCC::Equal, lp, str_pref);
        let r_is_str = builder.ins().icmp(IntCC::Equal, rp, str_pref);
        let both_str = builder.ins().band(l_is_str, r_is_str);
        let l_off = builder.ins().ireduce(types::I32, lhs);
        let r_off = builder.ins().ireduce(types::I32, rhs);
        let l_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, l_off, 0);
        let r_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, r_off, 0);
        let both_nz = builder.ins().band(l_nz, r_nz);
        let can_fast_str = builder.ins().band(both_str, both_nz);
        let arena_ok = builder
            .ins()
            .icmp_imm_s(IntCC::NotEqual, self.arena_base, 0);
        let use_hdr = builder.ins().band(can_fast_str, arena_ok);
        let check_slow_str_blk = builder.create_block();
        builder
            .ins()
            .brif(use_hdr, str_hdr_blk, &[], check_slow_str_blk, &[]);

        builder.switch_to_block(check_slow_str_blk);
        let check_bi_blk = builder.create_block();
        builder
            .ins()
            .brif(can_fast_str, str_slow_blk, &[], check_bi_blk, &[]);

        builder.switch_to_block(check_bi_blk);
        let bi_pref = builder.ins().iconst(types::I64, BIGINT_HANDLE_PREFIX);
        let l_is_bi = builder.ins().icmp(IntCC::Equal, lp, bi_pref);
        let r_is_bi = builder.ins().icmp(IntCC::Equal, rp, bi_pref);
        let both_bi = builder.ins().band(l_is_bi, r_is_bi);
        builder.ins().brif(
            both_bi,
            bi_eq_blk,
            &[],
            done_blk,
            &[BlockArg::Value(false_i8)],
        );

        builder.set_cold_block(bi_eq_blk);
        builder.switch_to_block(bi_eq_blk);
        let bi_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, bigint_binop) as i32,
        );
        let eq_op = builder.ins().iconst(types::I32, 14);
        let call = builder.ins().call_indirect(
            self.bigint_binop_sig,
            bi_fn,
            &[self.ctx_ptr, eq_op, lhs, rhs],
        );
        let bi_res = builder.inst_results(call)[0];
        let bi_eq = builder.ins().icmp_imm_s(IntCC::Equal, bi_res, 1);
        builder.ins().jump(done_blk, &[BlockArg::Value(bi_eq)]);

        builder.switch_to_block(str_hdr_blk);
        let l_hdr = self.emit_arena_hdr(builder, l_off);
        let r_hdr = self.emit_arena_hdr(builder, r_off);
        let l_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), l_hdr, 12);
        let r_len = builder
            .ins()
            .load(types::I32, MemFlagsData::trusted(), r_hdr, 12);
        let len_eq = builder.ins().icmp(IntCC::Equal, l_len, r_len);
        let check_packed_blk = builder.create_block();
        builder.ins().brif(
            len_eq,
            check_packed_blk,
            &[],
            done_blk,
            &[BlockArg::Value(false_i8)],
        );

        builder.switch_to_block(check_packed_blk);
        let true_i8 = builder.ins().iconst(types::I8, 1);
        let len_zero = builder.ins().icmp_imm_s(IntCC::Equal, l_len, 0);
        let nz_str_blk = builder.create_block();
        builder.ins().brif(
            len_zero,
            done_blk,
            &[BlockArg::Value(true_i8)],
            nz_str_blk,
            &[],
        );

        builder.switch_to_block(nz_str_blk);
        let mem = MemFlagsData::trusted();
        let ha = builder
            .ins()
            .load(types::I32, mem, l_hdr, STR_HASH_BYTE_OFFSET as i32);
        let hb = builder
            .ins()
            .load(types::I32, mem, r_hdr, STR_HASH_BYTE_OFFSET as i32);
        let ha_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, ha, 0);
        let hb_nz = builder.ins().icmp_imm_s(IntCC::NotEqual, hb, 0);
        let h_diff = builder.ins().icmp(IntCC::NotEqual, ha, hb);
        let h_both = builder.ins().band(ha_nz, hb_nz);
        let h_reject = builder.ins().band(h_both, h_diff);
        let hash_ok_blk = builder.create_block();
        builder.ins().brif(
            h_reject,
            done_blk,
            &[BlockArg::Value(false_i8)],
            hash_ok_blk,
            &[],
        );

        builder.switch_to_block(hash_ok_blk);
        let l_flags = builder.ins().load(types::I8, mem, l_hdr, 7);
        let r_flags = builder.ins().load(types::I8, mem, r_hdr, 7);
        let either_flags = builder.ins().bor(l_flags, r_flags);
        let either_kind = builder
            .ins()
            .band_imm_s(either_flags, i64::from(STR_KIND_MASK));
        // `STR_KIND_FLAT_ASCII == 0`, so `(sub_l | sub_r) == 0` iff both are flat ASCII.
        let both_flat_ascii = builder.ins().icmp_imm_s(IntCC::Equal, either_kind, 0);
        builder
            .ins()
            .brif(both_flat_ascii, str_packed_blk, &[], str_slow_blk, &[]);

        let word_off = STR_FLAT_DATA_BYTE_OFFSET as i32;
        builder.switch_to_block(str_packed_blk);
        let la0 = builder.ins().load(types::I64, mem, l_hdr, word_off);
        let ra0 = builder.ins().load(types::I64, mem, r_hdr, word_off);
        let w0_eq = builder.ins().icmp(IntCC::Equal, la0, ra0);
        let w0_eq_blk = builder.create_block();
        builder.ins().brif(
            w0_eq,
            w0_eq_blk,
            &[],
            done_blk,
            &[BlockArg::Value(false_i8)],
        );

        builder.switch_to_block(w0_eq_blk);
        let len_le8 = builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, l_len, 8);
        let gt8_blk = builder.create_block();
        builder
            .ins()
            .brif(len_le8, done_blk, &[BlockArg::Value(true_i8)], gt8_blk, &[]);

        builder.switch_to_block(gt8_blk);
        let len_le16 = builder
            .ins()
            .icmp_imm_s(IntCC::UnsignedLessThanOrEqual, l_len, 16);
        let flat16_blk = builder.create_block();
        let flat_long_blk = builder.create_block();
        builder
            .ins()
            .brif(len_le16, flat16_blk, &[], flat_long_blk, &[]);

        builder.switch_to_block(flat16_blk);
        let la1 = builder.ins().load(types::I64, mem, l_hdr, word_off + 8);
        let ra1 = builder.ins().load(types::I64, mem, r_hdr, word_off + 8);
        let w1_eq = builder.ins().icmp(IntCC::Equal, la1, ra1);
        builder.ins().jump(done_blk, &[BlockArg::Value(w1_eq)]);

        // `len > 16`: quick reject on last 8 bytes, then fall back to `str_eq` for middle bytes.
        builder.switch_to_block(flat_long_blk);
        let tail_off_i32 = builder.ins().iadd_imm_s(l_len, i64::from(word_off) - 8);
        let tail_off = if self.ptr_ty == types::I32 {
            tail_off_i32
        } else {
            builder.ins().uextend(self.ptr_ty, tail_off_i32)
        };
        let ta_ptr = builder.ins().iadd(l_hdr, tail_off);
        let tb_ptr = builder.ins().iadd(r_hdr, tail_off);
        let unaligned = MemFlagsData::new();
        let tail_a = builder.ins().load(types::I64, unaligned, ta_ptr, 0);
        let tail_b = builder.ins().load(types::I64, unaligned, tb_ptr, 0);
        let tail_eq = builder.ins().icmp(IntCC::Equal, tail_a, tail_b);
        builder.ins().brif(
            tail_eq,
            str_slow_blk,
            &[],
            done_blk,
            &[BlockArg::Value(false_i8)],
        );

        builder.set_cold_block(str_slow_blk);
        builder.switch_to_block(str_slow_blk);
        let eq_fn = builder.ins().load(
            self.ptr_ty,
            MemFlagsData::trusted().with_readonly(),
            self.helpers_ptr,
            offset_of!(JitHelpers, str_eq) as i32,
        );
        let call = builder
            .ins()
            .call_indirect(self.str_eq_sig, eq_fn, &[self.ctx_ptr, lhs, rhs]);
        let eq_i32 = builder.inst_results(call)[0];
        let eq_i8 = builder.ins().icmp_imm_s(IntCC::NotEqual, eq_i32, 0);
        builder.ins().jump(done_blk, &[BlockArg::Value(eq_i8)]);

        builder.switch_to_block(done_blk);
        out_p
    }

    fn collect_phi_args(
        &self,
        builder: &mut FunctionBuilder<'_>,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Option<Vec<BlockArg>> {
        let phis = &self.graph.blocks[dst_bb.idx()].phis;
        let extra = self.extra_exit_params.get(&dst_bb);
        let mut args = Vec::with_capacity(phis.len() + extra.map_or(0, Vec::len));
        for phi in phis {
            let vid = phi
                .args
                .iter()
                .find_map(|&(pred, v)| (pred == src_bb).then_some(v))?;
            let (val, repr) = self.get_val(vid)?;
            let converted = self.convert_repr(builder, val, repr, phi.repr);
            args.push(BlockArg::Value(converted));
        }
        if let Some(extra) = extra {
            for &(val_id, repr) in extra {
                let (raw, cur_repr) = self.get_val(val_id)?;
                let cv = self.convert_repr(builder, raw, cur_repr, repr);
                args.push(BlockArg::Value(cv));
            }
        }
        Some(args)
    }

    fn collect_backedge_live_regs(
        &self,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Vec<(u16, Value, Repr)> {
        let phis = &self.graph.blocks[dst_bb.idx()].phis;
        let mut live = Vec::with_capacity(phis.len());
        for phi in phis {
            if let Some(vid) = phi
                .args
                .iter()
                .find_map(|&(pred, v)| (pred == src_bb).then_some(v))
                && let Some((val, repr)) = self.get_val(vid)
            {
                live.push((phi.reg, val, repr));
            }
        }
        live
    }

    /// Emits a jump from `src_bb` to `dst_bb`, inserting cooperative stop & fuel checks
    /// on every loop backedge.
    fn emit_jump_edge(
        &self,
        builder: &mut FunctionBuilder<'_>,
        src_bb: BlockId,
        dst_bb: BlockId,
    ) -> Option<()> {
        let phi_args = self.collect_phi_args(builder, src_bb, dst_bb)?;
        let dst_cl = self.cl_blocks[dst_bb.idx()];

        if !self.backedges.contains(&(src_bb, dst_bb)) {
            self.flush_promoted_globals_on_edge(builder, src_bb, dst_bb);
            builder.ins().jump(dst_cl, &phi_args);
            return Some(());
        }

        // Loop backedge: cooperative stop check first.
        let resume_pc = self.graph.blocks[dst_bb.idx()].start_pc;
        let live_regs = self.collect_backedge_live_regs(src_bb, dst_bb);

        // Non-hoistable cooperative stop check: lowers to a plain `mov` on x86_64
        // and `ldar` on aarch64, while `AtomicLoad` prevents LICM/egraph hoisting.
        let stop_word =
            builder
                .ins()
                .atomic_load(types::I64, MemFlagsData::trusted(), self.stop_word_ptr);
        let stop_bit = builder.ins().band_imm_u(stop_word, 1);
        let is_stopped = builder.ins().icmp_imm_s(IntCC::NotEqual, stop_bit, 0);
        let stop_prep = builder.create_block();
        builder.set_cold_block(stop_prep);
        let after_stop = builder.create_block();
        builder
            .ins()
            .brif(is_stopped, stop_prep, &[], after_stop, &[]);

        builder.switch_to_block(stop_prep);
        self.emit_fuel_exhausted_return(builder, resume_pc, &live_regs);

        builder.switch_to_block(after_stop);
        if !self.has_fuel_limit {
            builder.ins().jump(dst_cl, &phi_args);
            return Some(());
        }

        let fuel = builder.use_var(self.fuel_var);
        let is_empty = builder.ins().icmp_imm_s(IntCC::Equal, fuel, 0);
        let exhausted_prep = builder.create_block();
        builder.set_cold_block(exhausted_prep);
        let cont = builder.create_block();
        builder.ins().brif(is_empty, exhausted_prep, &[], cont, &[]);

        builder.switch_to_block(exhausted_prep);
        self.emit_fuel_exhausted_return(builder, resume_pc, &live_regs);

        builder.switch_to_block(cont);
        let next_fuel = builder.ins().iadd_imm_s(fuel, -1);
        builder.def_var(self.fuel_var, next_fuel);
        builder.ins().jump(dst_cl, &phi_args);
        Some(())
    }

    fn lower_terminator(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        bb_id: BlockId,
        term: Terminator,
        fused_cmp: Option<&Op>,
    ) -> Option<()> {
        match term {
            Terminator::Jump(target) => {
                self.emit_jump_edge(builder, bb_id, target)?;
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => {
                let b = if let Some(Op::CmpI32 { kind, lhs, rhs }) = fused_cmp {
                    let (lv, lr) = self.get_val(*lhs)?;
                    let (rv, rr) = self.get_val(*rhs)?;
                    let li = self.convert_repr(builder, lv, lr, Repr::I32);
                    let ri = self.convert_repr(builder, rv, rr, Repr::I32);
                    let cc = match kind {
                        CmpKind::Lt => IntCC::SignedLessThan,
                        CmpKind::Le => IntCC::SignedLessThanOrEqual,
                        CmpKind::Gt => IntCC::SignedGreaterThan,
                        CmpKind::Ge => IntCC::SignedGreaterThanOrEqual,
                        CmpKind::Eq | CmpKind::StrictEq => IntCC::Equal,
                        CmpKind::Ne | CmpKind::StrictNe => IntCC::NotEqual,
                    };
                    builder.ins().icmp(cc, li, ri)
                } else {
                    let (cv, cr) = self.get_val(cond)?;
                    if cr == Repr::Boxed {
                        self.emit_is_truthy(builder, cv)
                    } else {
                        self.convert_repr(builder, cv, cr, Repr::Bool)
                    }
                };
                let then_is_back = self.backedges.contains(&(bb_id, then_bb));
                let else_is_back = self.backedges.contains(&(bb_id, else_bb));
                let then_has_phis = !self.graph.blocks[then_bb.idx()].phis.is_empty()
                    || self.extra_exit_params.contains_key(&then_bb);
                let else_has_phis = !self.graph.blocks[else_bb.idx()].phis.is_empty()
                    || self.extra_exit_params.contains_key(&else_bb);

                let then_exits_promo = self.edge_exits_promoted_global(bb_id, then_bb);
                let else_exits_promo = self.edge_exits_promoted_global(bb_id, else_bb);

                if !then_is_back
                    && !else_is_back
                    && !then_has_phis
                    && !else_has_phis
                    && !then_exits_promo
                    && !else_exits_promo
                {
                    builder.ins().brif(
                        b,
                        self.cl_blocks[then_bb.idx()],
                        &[],
                        self.cl_blocks[else_bb.idx()],
                        &[],
                    );
                } else {
                    let then_tramp = builder.create_block();
                    let else_tramp = builder.create_block();
                    builder.ins().brif(b, then_tramp, &[], else_tramp, &[]);

                    builder.switch_to_block(then_tramp);
                    self.emit_jump_edge(builder, bb_id, then_bb)?;

                    builder.switch_to_block(else_tramp);
                    self.emit_jump_edge(builder, bb_id, else_bb)?;
                }
            }
            Terminator::Return(val_id) => {
                self.flush_promoted_globals(builder);
                let (val, repr) = self.get_val(val_id)?;
                let boxed = self.box_to_i64(builder, val, repr);
                self.flush_fuel(builder);
                if !self.lazy_jit_fp {
                    self.restore_jit_fp(builder);
                }
                if self.fast_call_abi {
                    self.emit_fast_call_depth_dec(builder);
                    builder.ins().return_(&[boxed]);
                } else {
                    builder.ins().store(
                        MemFlagsData::trusted(),
                        boxed,
                        self.ctx_ptr,
                        offset_of!(JitContext, out_bits) as i32,
                    );
                    let status = builder
                        .ins()
                        .iconst(types::I32, i64::from(JIT_STATUS_OK_INT));
                    builder.ins().return_(&[status]);
                }
            }
            Terminator::Deopt { frame } => {
                let deopt_blk = builder.create_block();
                builder.ins().jump(deopt_blk, &[]);
                self.fill_cold_deopt_block(builder, deopt_blk, frame);
            }
            Terminator::Unreachable => {
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(1));
            }
        }
        Some(())
    }
}
