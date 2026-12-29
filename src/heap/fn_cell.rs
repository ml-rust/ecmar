//! Body layout of `HeapKind::Function` cells.
//!
//! JIT code reads the header: the shape word holds `proto_id`, the flags hold
//! [`FN_FLAG_DIRECT`](super::arena_store::FN_FLAG_DIRECT), and word 1 holds the
//! `[[Prototype]]` handle (low half) and the context handle (high half).
//!
//! | Word | Low half | High half |
//! |---|---|---|
//! | 2 | `prototype` handle | `props` handle |
//! | 3 | `super_ctor` handle | state bits |
//! | 4 | bound `this` bits | |
//! | 5 | bound `new.target` bits | |
//!
//! Handle 0 means none. A bound value word is 0 unless its state bit is set.
//! The captured `with` stack is rare and lives in
//! [`SideTables::with_stacks`].

use super::JsClosure;
use super::arena_store::{FN_FLAG_DIRECT, SideTables, set_cell_flag};
use crate::gc::header::{encode_word1, word1_proto, word1_storage};
use crate::gc::{Arena, CellFlags, Gc, HEADER_WORDS};
use crate::value::{Handle, JsValue};

/// Sentinel stored in header word 1's proto half when a function's
/// `[[Prototype]]` is explicitly set to `null`.
///
/// Distinct from `0` (default `Function.prototype`) so JIT inline proto-IC
/// checks (`word1_proto == 0`) miss without extra instructions.
pub(crate) const PROTO_NULL_SENTINEL: u32 = u32::MAX;

/// Word holding the `prototype` and `props` handles.
const PROTOTYPE_PROPS: u32 = HEADER_WORDS;
/// Word holding the `super_ctor` handle and the state bits.
const SUPER_AND_BITS: u32 = HEADER_WORDS + 1;
/// Word holding the bound `this` value.
pub(super) const BOUND_THIS: u32 = HEADER_WORDS + 2;
/// Word holding the bound `new.target` value.
pub(super) const BOUND_NEW_TARGET: u32 = HEADER_WORDS + 3;

#[cfg(feature = "jit")]
/// Byte offset of the `prototype` handle inside a function cell, for JIT code.
pub(crate) const FN_PROTOTYPE_OFFSET: i32 = (PROTOTYPE_PROPS * 8) as i32;
#[cfg(feature = "jit")]
/// Byte offset of the `props` handle inside a function cell, for JIT code.
pub(crate) const FN_PROPS_OFFSET: i32 = (PROTOTYPE_PROPS * 8 + 4) as i32;
#[cfg(feature = "jit")]
/// Byte offset of the `super_ctor` handle inside a function cell, for JIT code.
pub(crate) const FN_SUPER_CTOR_OFFSET: i32 = (SUPER_AND_BITS * 8) as i32;
#[cfg(feature = "jit")]
/// Byte offset of the `u32` state bits inside a function cell, for JIT code.
pub(crate) const FN_STATE_OFFSET: i32 = (SUPER_AND_BITS * 8 + 4) as i32;
#[cfg(feature = "jit")]
/// Byte offset of the bound `this` value bits, for JIT code.
pub(crate) const FN_BOUND_THIS_OFFSET: i32 = (BOUND_THIS * 8) as i32;
#[cfg(feature = "jit")]
/// Byte offset of the bound `new.target` value bits (0 when none), for JIT code.
pub(crate) const FN_BOUND_NEW_TARGET_OFFSET: i32 = (BOUND_NEW_TARGET * 8) as i32;
#[cfg(feature = "jit")]
/// State bit set while a bound `this` is stored, for JIT code.
pub(crate) const FN_STATE_BOUND_THIS: u32 = HAS_BOUND_THIS;
#[cfg(feature = "jit")]
/// State bits JIT code tests: a direct arrow call needs exactly [`FN_STATE_BOUND_THIS`].
pub(crate) const FN_STATE_ARROW_MASK: u32 = HAS_BOUND_THIS | HAS_WITH_STACK;
#[cfg(feature = "jit")]
/// State bit of a function that creates `prototype` on first access, for JIT code.
pub(crate) const FN_STATE_LAZY_PROTO: u32 = LAZY_PROTO;
#[cfg(feature = "jit")]
/// State bit set while a closure carries a per-evaluation template ID, for JIT code.
pub(crate) const FN_STATE_HAS_EVAL_ID: u32 = HAS_EVAL_ID;
/// Bit shift of the 16-bit realm slot index inside `fn_state`.
pub(super) const REALM_SHIFT: u32 = 16;
#[cfg(feature = "jit")]
/// Bit shift of the 16-bit realm slot index inside `fn_state`, for JIT code.
pub(crate) const FN_STATE_REALM_SHIFT: u32 = REALM_SHIFT;

/// State bit of an `async` function.
pub(super) const IS_ASYNC: u32 = 1 << 0;
/// State bit of a generator function.
pub(super) const IS_GENERATOR: u32 = 1 << 1;
/// State bit of a function that creates `prototype` on first access.
pub(super) const LAZY_PROTO: u32 = 1 << 2;
/// State bit set while a bound `this` is stored.
pub(super) const HAS_BOUND_THIS: u32 = 1 << 3;
/// State bit set while a bound `new.target` is stored.
pub(super) const HAS_BOUND_NEW_TARGET: u32 = 1 << 4;
/// State bit set while a `with` stack is stored.
pub(super) const HAS_WITH_STACK: u32 = 1 << 5;
/// State bit set while a captured active constructor handle is stored.
pub(super) const HAS_ACTIVE_FN: u32 = 1 << 6;
/// State bit set while a closure carries a per-evaluation template ID.
pub(super) const HAS_EVAL_ID: u32 = 1 << 7;

/// Captured `with` scope objects of one closure.
#[derive(Debug)]
pub struct WithStack {
    /// Scope objects, outermost first.
    pub values: Vec<JsValue>,
    /// Bytes charged to the heap budget for this entry, released with it.
    pub charged: usize,
}

/// A handle field of the closure body.
#[derive(Debug, Clone, Copy)]
pub(super) enum HandleField {
    /// The `prototype` object.
    Prototype,
    /// The own property bag.
    Props,
    /// The parent constructor of `class extends`.
    SuperCtor,
}

impl HandleField {
    /// Returns the body word and the bit shift of the field.
    const fn position(self) -> (u32, u32) {
        match self {
            Self::Prototype => (PROTOTYPE_PROPS, 0),
            Self::Props => (PROTOTYPE_PROPS, 32),
            Self::SuperCtor => (SUPER_AND_BITS, 0),
        }
    }
}

/// Returns the raw cell offset stored in `field`.
#[inline]
pub(super) fn handle_field(gc: &Gc, cell: u32, field: HandleField) -> u32 {
    let (off, shift) = field.position();
    (gc.read(cell, off) >> shift) as u32
}

/// Stores `handle` into `field` and runs the write barrier.
#[inline]
pub(super) fn set_handle_field(gc: &mut Gc, cell: u32, field: HandleField, handle: Option<Handle>) {
    let (off, shift) = field.position();
    let index = handle.map_or(0, Handle::index);
    let word = gc.read(cell, off) & !(u64::from(u32::MAX) << shift);
    gc.write_raw(cell, off, word | (u64::from(index) << shift));
    if index != 0 {
        gc.barrier(cell);
    }
}

/// Returns the state bits of the closure.
#[inline]
pub(super) fn state_bits(gc: &Gc, cell: u32) -> u32 {
    (gc.read(cell, SUPER_AND_BITS) >> 32) as u32
}

/// Returns the 16-bit realm slot index stored in the high half of `fn_state`.
#[inline]
pub(super) fn realm_slot_idx(gc: &Gc, cell: u32) -> u16 {
    (state_bits(gc, cell) >> REALM_SHIFT) as u16
}

/// Stores the 16-bit realm slot index in the high half of `fn_state`.
#[inline]
pub(super) fn set_realm_slot_idx(gc: &mut Gc, cell: u32, idx: u16) {
    let word = gc.read(cell, SUPER_AND_BITS);
    let mask = u64::from(u16::MAX) << (32 + REALM_SHIFT);
    let next = (word & !mask) | (u64::from(idx) << (32 + REALM_SHIFT));
    gc.write_raw(cell, SUPER_AND_BITS, next);
}

/// Sets or clears one state bit.
#[inline]
pub(super) fn set_state_bit(gc: &mut Gc, cell: u32, bit: u32, on: bool) {
    let word = gc.read(cell, SUPER_AND_BITS);
    let mask = u64::from(bit) << 32;
    let next = if on { word | mask } else { word & !mask };
    gc.write_raw(cell, SUPER_AND_BITS, next);
}

/// Recomputes [`FN_FLAG_DIRECT`]: no bound values and no `with` stack.
#[inline]
pub(super) fn sync_direct_flag(gc: &mut Gc, cell: u32) {
    debug_assert_eq!(gc.kind(cell), crate::value::HeapKind::Function as u8);
    let blocking = HAS_BOUND_THIS | HAS_BOUND_NEW_TARGET | HAS_WITH_STACK;
    let direct = state_bits(gc, cell) & blocking == 0;
    set_cell_flag(gc, cell, FN_FLAG_DIRECT, direct);
}

/// Stores or removes the bound value in word `off`, guarded by state bit `bit`.
pub(super) fn set_bound_value(gc: &mut Gc, cell: u32, off: u32, bit: u32, value: Option<JsValue>) {
    gc.write_value(cell, off, value.map_or(0, JsValue::to_bits));
    set_state_bit(gc, cell, bit, value.is_some());
    sync_direct_flag(gc, cell);
}

/// Sets the context handle (header word 1, high half).
#[inline]
pub(super) fn set_context(gc: &mut Gc, cell: u32, context: Option<Handle>) {
    gc.set_storage(cell, context.map_or(0, Handle::index));
}

/// Stores or removes the `with` stack. `charged` is the budget share of the entry.
pub(super) fn set_with_stack(
    gc: &mut Gc,
    tables: &mut SideTables,
    cell: u32,
    stack: Option<Vec<JsValue>>,
    charged: usize,
) {
    let present = stack.is_some();
    let previous = match stack {
        Some(values) => {
            set_cell_flag(gc, cell, CellFlags::HAS_SPARSE_DATA, true);
            gc.barrier(cell);
            tables
                .with_stacks
                .insert(cell, WithStack { values, charged })
        }
        None => tables.with_stacks.remove(&cell),
    };
    if let Some(old) = previous {
        tables.freed_side_bytes = tables.freed_side_bytes.saturating_add(old.charged);
    }
    set_state_bit(gc, cell, HAS_WITH_STACK, present);
    sync_direct_flag(gc, cell);
}

/// Installs or clears the captured active constructor handle of an arrow function.
pub(super) fn set_active_fn(
    gc: &mut Gc,
    tables: &mut SideTables,
    cell: u32,
    active_fn: Option<Handle>,
) {
    let present = active_fn.is_some();
    match active_fn {
        Some(h) => {
            set_cell_flag(gc, cell, CellFlags::HAS_SPARSE_DATA, true);
            gc.barrier(cell);
            tables.active_fns.insert(cell, h);
        }
        None => {
            tables.active_fns.remove(&cell);
        }
    }
    set_state_bit(gc, cell, HAS_ACTIVE_FN, present);
}

/// Returns the per-evaluation template ID of a closure, or `0` if none.
#[inline]
pub(super) fn eval_id(gc: &Gc, tables: &SideTables, cell: u32) -> u64 {
    if state_bits(gc, cell) & HAS_EVAL_ID != 0 {
        tables.fn_eval_ids.get(&cell).copied().unwrap_or(0)
    } else {
        0
    }
}

/// Installs or clears the per-evaluation template ID of a closure.
#[inline]
pub(super) fn set_eval_id(gc: &mut Gc, tables: &mut SideTables, cell: u32, eval_id: u64) {
    if eval_id != 0 {
        set_cell_flag(gc, cell, CellFlags::HAS_SPARSE_DATA, true);
        tables.fn_eval_ids.insert(cell, eval_id);
        set_state_bit(gc, cell, HAS_EVAL_ID, true);
    } else {
        tables.fn_eval_ids.remove(&cell);
        set_state_bit(gc, cell, HAS_EVAL_ID, false);
    }
}

/// Writes every closure field into the freshly allocated `cell`.
///
/// The cell header already holds `proto_id` and the `[[Prototype]]` handle.
pub(super) fn init(gc: &mut Gc, tables: &mut SideTables, cell: u32, f: JsClosure) {
    let index = |h: Option<Handle>| h.map_or(0, Handle::index);
    gc.write_raw(cell, 1, encode_word1(index(f.proto), index(f.context)));
    gc.write_raw(
        cell,
        PROTOTYPE_PROPS,
        u64::from(index(f.prototype)) | (u64::from(index(f.props)) << 32),
    );
    let mut bits = 0u32;
    for (on, bit) in [
        (f.is_async, IS_ASYNC),
        (f.is_generator, IS_GENERATOR),
        (f.has_lazy_proto, LAZY_PROTO),
        (f.bound_this.is_some(), HAS_BOUND_THIS),
        (f.bound_new_target.is_some(), HAS_BOUND_NEW_TARGET),
    ] {
        if on {
            bits |= bit;
        }
    }
    gc.write_raw(
        cell,
        SUPER_AND_BITS,
        u64::from(index(f.super_ctor)) | (u64::from(bits) << 32),
    );
    gc.write_value(cell, BOUND_THIS, f.bound_this.map_or(0, JsValue::to_bits));
    gc.write_value(
        cell,
        BOUND_NEW_TARGET,
        f.bound_new_target.map_or(0, JsValue::to_bits),
    );
    match f.captured_with_stack {
        Some(stack) => {
            let charged = stack.len().saturating_mul(super::VALUE_BYTES);
            set_with_stack(gc, tables, cell, Some(*stack), charged);
        }
        None => sync_direct_flag(gc, cell),
    }
}

/// Reports every handle the closure at `cell` references to `visitor`.
pub(super) fn visit_edges<V: super::host::CellEdgeVisitor>(
    arena: &Arena,
    tables: &SideTables,
    cell: u32,
    visitor: &mut V,
) {
    use super::host::{EdgeDesc, RangeKind};
    let word1 = arena.read(cell, 1);
    let proto = word1_proto(word1);
    if proto != PROTO_NULL_SENTINEL {
        visitor.edge(EdgeDesc::Internal("prototype"), proto);
    }
    visitor.edge(EdgeDesc::Internal("context"), word1_storage(word1));
    let prototype_props = arena.read(cell, PROTOTYPE_PROPS);
    visitor.edge(EdgeDesc::Internal("fn_prototype"), prototype_props as u32);
    visitor.edge(
        EdgeDesc::Internal("fn_props"),
        (prototype_props >> 32) as u32,
    );
    let super_and_bits = arena.read(cell, SUPER_AND_BITS);
    visitor.edge(EdgeDesc::Internal("super_ctor"), super_and_bits as u32);
    visitor.values_range(arena, cell, BOUND_THIS, 2, RangeKind::FnBound);
    if (super_and_bits >> 32) as u32 & HAS_WITH_STACK != 0
        && let Some(stack) = tables.with_stacks.get(&cell)
    {
        for (i, &v) in stack.values.iter().enumerate() {
            visitor.value_bits(
                EdgeDesc::IndexedInternal("with_stack", i as u32),
                v.to_bits(),
            );
        }
    }
    if (super_and_bits >> 32) as u32 & HAS_ACTIVE_FN != 0
        && let Some(&h) = tables.active_fns.get(&cell)
    {
        visitor.edge(EdgeDesc::Internal("active_fn"), h.index());
    }
    if (super_and_bits >> 32) as u32 & HAS_EVAL_ID != 0
        && let Some(&eval_id) = tables.fn_eval_ids.get(&cell)
    {
        visitor.record_fn_eval_id(eval_id);
    }
}

#[cfg(test)]
mod tests {
    use crate::heap::{Heap, HeapObject, JsClosure};
    use crate::value::{Handle, JsValue};

    fn closure(context: Option<Handle>) -> JsClosure {
        JsClosure {
            proto_id: 7,
            context,
            is_async: false,
            is_generator: true,
            has_lazy_proto: true,
            prototype: None,
            props: None,
            super_ctor: None,
            proto: None,
            bound_this: None,
            bound_new_target: None,
            captured_with_stack: None,
        }
    }

    #[test]
    fn fields_round_trip_through_the_cell() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let ctx = heap.alloc_context(None, 1)?;
        let target = heap.alloc_object(None)?;
        let mut record = closure(Some(ctx));
        record.bound_this = Some(JsValue::undefined());
        record.captured_with_stack = Some(Box::new(vec![JsValue::from_handle(target)]));
        let h = heap.alloc(HeapObject::Function(record))?;
        {
            let Some(f) = heap.func(h) else {
                return Err(crate::error::EcmaError::OutOfMemory);
            };
            assert_eq!(f.proto_id(), 7);
            assert_eq!(f.context(), Some(ctx));
            assert!(f.is_generator() && f.has_lazy_proto() && !f.is_async());
            assert_eq!(f.bound_this(), Some(JsValue::undefined()));
            assert_eq!(f.bound_new_target(), None);
            assert_eq!(
                f.captured_with_stack(),
                Some(&[JsValue::from_handle(target)][..])
            );
        }
        if let Some(mut f) = heap.func_mut(h) {
            f.set_prototype(Some(target));
            f.set_props(Some(target));
            f.set_super_ctor(Some(h));
            f.set_proto(Some(target));
            f.set_bound_this(None);
            f.set_captured_with_stack(None);
            f.set_has_lazy_proto(false);
        }
        let Some(f) = heap.func(h) else {
            return Err(crate::error::EcmaError::OutOfMemory);
        };
        assert_eq!(f.prototype(), Some(target));
        assert_eq!(f.props(), Some(target));
        assert_eq!(f.super_ctor(), Some(h));
        assert_eq!(f.proto(), Some(target));
        assert_eq!(f.context(), Some(ctx));
        assert_eq!(f.bound_this(), None);
        assert_eq!(f.captured_with_stack(), None);
        assert!(!f.has_lazy_proto() && f.is_generator());
        Ok(())
    }

    #[test]
    fn closure_keeps_its_references_alive_and_frees_its_with_stack() -> crate::error::EcmaResult<()>
    {
        let mut heap = Heap::default();
        let ctx = heap.alloc_context(None, 1)?;
        let scope = heap.alloc_object(None)?;
        let bound = heap.alloc_object(None)?;
        let mut record = closure(Some(ctx));
        record.bound_new_target = Some(JsValue::from_handle(bound));
        record.captured_with_stack = Some(Box::new(vec![JsValue::from_handle(scope)]));
        let h = heap.alloc(HeapObject::Function(record))?;
        let _ = heap.collect_garbage(&[JsValue::from_handle(h)]);
        for live in [h, ctx, scope, bound] {
            assert!(heap.is_live(live));
        }
        let _ = heap.collect_garbage(&[]);
        for dead in [h, ctx, scope, bound] {
            assert!(!heap.is_live(dead));
        }
        assert!(heap.tables.with_stacks.is_empty());
        Ok(())
    }
}
