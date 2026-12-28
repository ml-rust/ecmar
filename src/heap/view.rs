//! Typed access to heap cells.
//!
//! Code outside the heap reads and writes cells through these views. A view
//! never exposes the storage layout of ordinary objects, arrays, or closures.
//! Only the implementation in this file knows how a cell is stored, so the
//! heap can change its storage without touching call sites.
//!
//! Kinds with a Rust payload (Map, Promise, RegExp, and others) are reached
//! through per-kind accessors that return the payload by reference.
//!
//! Mutable views run the write barrier for the cell when they are created.
//! Every handle store into a cell goes through a mutable view.

use std::ops::{Deref, DerefMut, RangeBounds};

use super::arena_store::{
    ARRAY_FLAG_INLINE, BIGINT_FLAG_LARGE, BIGINT_HI_OFFSET, BIGINT_LO_OFFSET, CTX_SLOTS_OFFSET,
    OBJ_SLOT_LEN_OFFSET, PAYLOAD_INDEX_OFFSET, SideTables, array_side_cost, cache_is_current,
    handle_from_cell, heap_kind_from_u8, inline_array_cap, inline_array_slice,
    inline_array_slice_mut, promote_inline_array, read_obj_slot, set_cell_flag, sync_array_cell,
    write_obj_slot,
};
use super::fn_cell::{self, HandleField};
use super::{
    DictProperties, JsArrayBuffer, JsClosure, JsDataView, JsFinalizationRegistry, JsGenerator,
    JsIterator, JsMap, JsPromise, JsProxy, JsRegExp, JsSet, JsString, JsSymbol, JsTypedArray,
    JsWeakMap, JsWeakRef, JsWeakSet, NativeFnId,
};
use crate::fxhash::FxHashMap;
use crate::gc::header::HEADER_WORDS;
use crate::gc::{CellFlags, Gc};
use crate::property::{AccessorPair, HostData};
use crate::shape::ShapeId;
use crate::value::{Handle, HeapKind, JsValue};

/// Read-only view of an ordinary object.
#[derive(Clone, Copy)]
pub struct ObjView<'a> {
    gc: &'a Gc,
    tables: &'a SideTables,
    cell: u32,
}

impl<'a> ObjView<'a> {
    /// Returns the hidden class.
    #[inline]
    pub fn shape(self) -> ShapeId {
        ShapeId(self.gc.shape(self.cell))
    }

    /// Returns the `[[Prototype]]` handle.
    #[inline]
    pub fn proto(self) -> Option<Handle> {
        handle_from_cell(self.gc, self.gc.proto(self.cell))
    }

    /// Returns the number of initialized property slots.
    #[inline]
    pub fn slot_len(self) -> u32 {
        self.gc.read(self.cell, OBJ_SLOT_LEN_OFFSET) as u32
    }

    /// Reads property slot `slot`. Returns `None` past the initialized slots.
    #[inline]
    pub fn slot(self, slot: u32) -> Option<JsValue> {
        read_obj_slot(self.gc, self.cell, slot)
    }

    /// Returns `true` if slots past the inline capacity are allocated.
    #[inline]
    pub fn has_overflow(self) -> bool {
        self.gc.storage(self.cell) != 0
    }

    /// Returns `true` if new properties can be added.
    #[inline]
    pub fn extensible(self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::EXTENSIBLE)
    }

    /// Returns `true` if `Object.freeze` ran on this object.
    #[inline]
    pub fn frozen(self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::FROZEN)
    }

    /// Returns `true` if this object is installed as a prototype.
    #[inline]
    pub fn is_prototype(self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::IS_PROTOTYPE)
    }

    /// Returns `true` if the object uses dictionary storage.
    #[inline]
    pub fn is_dict(self) -> bool {
        debug_assert_eq!(self.gc.kind(self.cell), HeapKind::Object as u8);
        self.gc.flags(self.cell).contains(CellFlags::DICT_MODE)
    }

    /// Returns the dictionary storage, if the object is in dictionary mode.
    #[inline]
    pub fn dict(self) -> Option<&'a DictProperties> {
        self.tables.dict_props.get(&self.cell).map(Box::as_ref)
    }

    /// Returns `true` if any accessor slot pair is stored.
    #[inline]
    pub fn has_accessors(self) -> bool {
        self.tables
            .accessors
            .get(&self.cell)
            .is_some_and(|m| !m.is_empty())
    }

    /// Returns the accessor pair of shape slot `slot`, if present.
    #[inline]
    pub fn accessor(self, slot: u32) -> Option<AccessorPair> {
        self.tables.get_accessor(self.cell, slot)
    }

    /// Returns the table of accessor slot pairs.
    #[inline]
    pub fn accessors(self) -> Option<&'a FxHashMap<u32, AccessorPair>> {
        self.tables.accessors.get(&self.cell).map(Box::as_ref)
    }

    /// Returns `true` if embedder host data is attached.
    #[inline]
    pub fn has_host_data(self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::HAS_HOST_DATA)
    }

    /// Returns the attached embedder host data.
    #[inline]
    pub fn host_data(self) -> Option<&'a dyn HostData> {
        self.tables.host_data.get(&self.cell).map(Box::as_ref)
    }
}

/// Mutable view of an ordinary object.
pub struct ObjViewMut<'a> {
    gc: &'a mut Gc,
    tables: &'a mut SideTables,
    cell: u32,
}

impl ObjViewMut<'_> {
    /// Returns a read-only view of the same object.
    #[inline]
    pub fn view(&self) -> ObjView<'_> {
        ObjView {
            gc: &*self.gc,
            tables: &*self.tables,
            cell: self.cell,
        }
    }

    /// Returns the hidden class.
    #[inline]
    pub fn shape(&self) -> ShapeId {
        ShapeId(self.gc.shape(self.cell))
    }

    /// Sets the hidden class.
    #[inline]
    pub fn set_shape(&mut self, shape: ShapeId) {
        self.gc.set_shape(self.cell, shape.0);
    }

    /// Returns the `[[Prototype]]` handle.
    #[inline]
    pub fn proto(&self) -> Option<Handle> {
        handle_from_cell(self.gc, self.gc.proto(self.cell))
    }

    /// Sets the `[[Prototype]]` handle.
    #[inline]
    pub fn set_proto(&mut self, proto: Option<Handle>) {
        self.gc.set_proto(self.cell, proto.map_or(0, Handle::index));
    }

    /// Returns the number of initialized property slots.
    #[inline]
    pub fn slot_len(&self) -> u32 {
        self.gc.read(self.cell, OBJ_SLOT_LEN_OFFSET) as u32
    }

    /// Reads property slot `slot`.
    #[inline]
    pub fn slot(&self, slot: u32) -> Option<JsValue> {
        read_obj_slot(self.gc, self.cell, slot)
    }

    /// Writes property slot `slot`, extending the initialized slots if needed.
    #[inline]
    pub fn set_slot(&mut self, slot: u32, val: JsValue) {
        let res = write_obj_slot(self.gc, self.tables, self.cell, slot, val);
        debug_assert!(
            res.is_ok(),
            "OOM growing object slots in ObjViewMut::set_slot"
        );
    }

    /// Returns `true` if new properties can be added.
    #[inline]
    pub fn extensible(&self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::EXTENSIBLE)
    }

    /// Sets whether new properties can be added.
    #[inline]
    pub fn set_extensible(&mut self, extensible: bool) {
        set_cell_flag(self.gc, self.cell, CellFlags::EXTENSIBLE, extensible);
    }

    /// Returns `true` if `Object.freeze` ran on this object.
    #[inline]
    pub fn frozen(&self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::FROZEN)
    }

    /// Sets the frozen flag.
    #[inline]
    pub fn set_frozen(&mut self, frozen: bool) {
        set_cell_flag(self.gc, self.cell, CellFlags::FROZEN, frozen);
    }

    /// Returns `true` if this object is installed as a prototype.
    #[inline]
    pub fn is_prototype(&self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::IS_PROTOTYPE)
    }

    /// Sets the prototype flag.
    #[inline]
    pub fn set_is_prototype(&mut self, is_prototype: bool) {
        set_cell_flag(self.gc, self.cell, CellFlags::IS_PROTOTYPE, is_prototype);
    }

    /// Returns `true` if the object uses dictionary storage.
    #[inline]
    pub fn is_dict(&self) -> bool {
        debug_assert_eq!(self.gc.kind(self.cell), HeapKind::Object as u8);
        self.gc.flags(self.cell).contains(CellFlags::DICT_MODE)
    }

    /// Returns the dictionary storage.
    #[inline]
    pub fn dict(&self) -> Option<&DictProperties> {
        self.tables.dict_props.get(&self.cell).map(Box::as_ref)
    }

    /// Returns the dictionary storage for modification.
    #[inline]
    pub fn dict_mut(&mut self) -> Option<&mut DictProperties> {
        self.tables.dict_props.get_mut(&self.cell).map(Box::as_mut)
    }

    /// Returns `true` if any accessor slot pair is stored.
    #[inline]
    pub fn has_accessors(&self) -> bool {
        self.tables
            .accessors
            .get(&self.cell)
            .is_some_and(|m| !m.is_empty())
    }

    /// Returns the accessor pair of shape slot `slot`, if present.
    #[inline]
    pub fn accessor(&self, slot: u32) -> Option<AccessorPair> {
        self.tables.get_accessor(self.cell, slot)
    }

    /// Returns the table of accessor slot pairs.
    #[inline]
    pub fn accessors(&self) -> Option<&FxHashMap<u32, AccessorPair>> {
        self.tables.accessors.get(&self.cell).map(Box::as_ref)
    }

    /// Sets or clears the accessor pair of shape slot `slot`.
    #[inline]
    pub fn set_accessor(&mut self, slot: u32, pair: Option<AccessorPair>) {
        self.tables.put_accessor(self.gc, self.cell, slot, pair);
    }

    /// Returns `true` if embedder host data is attached.
    #[inline]
    pub fn has_host_data(&self) -> bool {
        self.gc.flags(self.cell).contains(CellFlags::HAS_HOST_DATA)
    }

    /// Returns the attached embedder host data for modification.
    #[inline]
    pub fn host_data_mut(&mut self) -> Option<&mut (dyn HostData + 'static)> {
        self.tables.host_data.get_mut(&self.cell).map(Box::as_mut)
    }

    /// Replaces the attached host data and returns the previous value.
    #[inline]
    pub fn replace_host_data(
        &mut self,
        data: Option<Box<dyn HostData>>,
    ) -> Option<Box<dyn HostData>> {
        let has_data = data.is_some();
        set_cell_flag(self.gc, self.cell, CellFlags::HAS_HOST_DATA, has_data);
        match data {
            Some(d) => self.tables.host_data.insert(self.cell, d),
            None => self.tables.host_data.remove(&self.cell),
        }
    }
}

/// Read-only view of a captured-variable context stored directly in the arena.
#[derive(Clone, Copy)]
pub struct CtxView<'a> {
    gc: &'a Gc,
    cell: u32,
}

impl CtxView<'_> {
    /// Returns the parent context handle.
    #[inline]
    pub fn parent(self) -> Option<Handle> {
        handle_from_cell(self.gc, self.gc.proto(self.cell))
    }

    /// Returns the number of captured variable slots.
    #[inline]
    pub fn len(self) -> usize {
        self.gc.storage(self.cell) as usize
    }

    /// Returns `true` if the context has zero slots.
    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Reads slot `slot`.
    #[inline]
    pub fn slot(self, slot: u32) -> Option<JsValue> {
        if slot >= self.gc.storage(self.cell) {
            return None;
        }
        Some(JsValue::from_bits(
            self.gc.read(self.cell, CTX_SLOTS_OFFSET + slot),
        ))
    }
}

/// Mutable view of a captured-variable context stored directly in the arena.
pub struct CtxViewMut<'a> {
    gc: &'a mut Gc,
    cell: u32,
}

impl CtxViewMut<'_> {
    /// Returns a read-only view of the same context.
    #[inline]
    pub fn view(&self) -> CtxView<'_> {
        CtxView {
            gc: &*self.gc,
            cell: self.cell,
        }
    }

    /// Returns the parent context handle.
    #[inline]
    pub fn parent(&self) -> Option<Handle> {
        handle_from_cell(self.gc, self.gc.proto(self.cell))
    }

    /// Returns the number of captured variable slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.gc.storage(self.cell) as usize
    }

    /// Returns `true` if the context has zero slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Writes slot `slot` through the write barrier.
    #[inline]
    pub fn set_slot(&mut self, slot: u32, val: JsValue) -> bool {
        if slot >= self.gc.storage(self.cell) {
            return false;
        }
        self.gc
            .write_value(self.cell, CTX_SLOTS_OFFSET + slot, val.to_bits());
        true
    }
}

/// Read-only view of a dense array.
///
/// Dereferences to the element slice.
#[derive(Clone, Copy)]
pub struct ArrayView<'a> {
    elems: &'a [JsValue],
}

impl<'a> ArrayView<'a> {
    /// Returns the element slice with the view's lifetime.
    #[inline]
    pub fn as_slice(self) -> &'a [JsValue] {
        self.elems
    }

    /// Returns element `index` by copy.
    #[inline]
    pub fn at(self, index: usize) -> Option<JsValue> {
        self.elems.get(index).copied()
    }
}

impl Deref for ArrayView<'_> {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        self.elems
    }
}

/// Mutable view of a dense array (either inline in the arena cell or `Vec`-backed).
///
/// Dereferences to the element slice. Length changes go through the methods.
/// Growing past inline capacity promotes the cell to a `SideTables::arrays` `Vec`.
/// Dropping the view synchronizes the arena cell's cached length/pointer and `side_bytes`.
pub struct ArrayViewMut<'a> {
    gc: &'a mut Gc,
    tables: &'a mut SideTables,
    side_bytes: &'a mut usize,
    cell: u32,
    /// `u32::MAX` while inline; otherwise the `SideTables::arrays` slot index.
    payload_idx: u32,
    /// Length of the `Vec` payload when the view was created (`0` if created inline).
    old_vec_len: usize,
}

impl Drop for ArrayViewMut<'_> {
    #[inline]
    fn drop(&mut self) {
        if self.payload_idx != u32::MAX
            && let Some(elems) = self.tables.arrays.get(self.payload_idx)
        {
            sync_array_cell(self.gc, self.cell, elems);
            let old_cost = array_side_cost(self.old_vec_len);
            let new_cost = array_side_cost(elems.len());
            if new_cost > old_cost {
                *self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
            } else if old_cost > new_cost {
                *self.side_bytes = self.side_bytes.saturating_sub(old_cost - new_cost);
            }
        }
    }
}

impl ArrayViewMut<'_> {
    /// Returns `true` if elements currently live inline in the arena cell.
    #[inline]
    pub fn is_inline(&self) -> bool {
        self.payload_idx == u32::MAX
    }

    #[inline]
    fn inline_len(&self) -> usize {
        self.gc.storage(self.cell) as usize
    }

    #[inline]
    fn set_inline_len(&mut self, len: usize) {
        self.gc.set_storage_raw(self.cell, len as u32);
    }

    #[inline]
    fn ensure_vec(&mut self) -> Option<&mut Vec<JsValue>> {
        if self.payload_idx == u32::MAX {
            self.payload_idx = promote_inline_array(self.gc, self.tables, self.cell);
        }
        self.tables.arrays.get_mut(self.payload_idx)
    }

    /// Returns element `index` by copy.
    #[inline]
    pub fn at(&self, index: usize) -> Option<JsValue> {
        if self.payload_idx == u32::MAX {
            let len = self.inline_len();
            if index < len {
                Some(JsValue::from_bits(
                    self.gc.read(self.cell, HEADER_WORDS + index as u32),
                ))
            } else {
                None
            }
        } else {
            self.tables
                .arrays
                .get(self.payload_idx)
                .and_then(|v| v.get(index).copied())
        }
    }

    /// Writes element `index`. Returns `false` if `index` is out of bounds.
    #[inline]
    pub fn set(&mut self, index: usize, val: JsValue) -> bool {
        if self.payload_idx == u32::MAX {
            let len = self.inline_len();
            if index < len {
                self.gc
                    .write_raw(self.cell, HEADER_WORDS + index as u32, val.to_bits());
                true
            } else {
                false
            }
        } else if let Some(slot) = self
            .tables
            .arrays
            .get_mut(self.payload_idx)
            .and_then(|v| v.get_mut(index))
        {
            *slot = val;
            true
        } else {
            false
        }
    }

    /// Appends one element.
    #[inline]
    pub fn push(&mut self, val: JsValue) {
        if self.payload_idx == u32::MAX {
            let len = self.inline_len();
            let cap = inline_array_cap(self.gc, self.cell);
            if len < cap {
                self.gc
                    .write_raw(self.cell, HEADER_WORDS + len as u32, val.to_bits());
                self.set_inline_len(len + 1);
                return;
            }
        }
        if let Some(v) = self.ensure_vec() {
            v.push(val);
        }
    }

    /// Removes and returns the last element.
    #[inline]
    pub fn pop(&mut self) -> Option<JsValue> {
        if self.payload_idx == u32::MAX {
            let len = self.inline_len();
            if len == 0 {
                return None;
            }
            let last = JsValue::from_bits(self.gc.read(self.cell, HEADER_WORDS + (len - 1) as u32));
            self.gc
                .write_raw(self.cell, HEADER_WORDS + (len - 1) as u32, 0);
            self.set_inline_len(len - 1);
            Some(last)
        } else {
            self.tables.arrays.get_mut(self.payload_idx)?.pop()
        }
    }

    /// Shortens the array to `len` elements.
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            if len < cur {
                for i in len..cur {
                    self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, 0);
                }
                self.set_inline_len(len);
            }
        } else if let Some(v) = self.tables.arrays.get_mut(self.payload_idx) {
            v.truncate(len);
        }
    }

    /// Resizes the array to `len`, filling new elements with `fill`.
    #[inline]
    pub fn resize(&mut self, len: usize, fill: JsValue) {
        if self.payload_idx == u32::MAX {
            let cap = inline_array_cap(self.gc, self.cell);
            if len <= cap {
                let cur = self.inline_len();
                if len > cur {
                    let bits = fill.to_bits();
                    for i in cur..len {
                        self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, bits);
                    }
                } else {
                    for i in len..cur {
                        self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, 0);
                    }
                }
                self.set_inline_len(len);
                return;
            }
        }
        if let Some(v) = self.ensure_vec() {
            v.resize(len, fill);
        }
    }

    /// Inserts `val` at `index`, shifting later elements up.
    #[inline]
    pub fn insert(&mut self, index: usize, val: JsValue) {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            let cap = inline_array_cap(self.gc, self.cell);
            if cur < cap && index <= cur {
                for i in (index..cur).rev() {
                    let bits = self.gc.read(self.cell, HEADER_WORDS + i as u32);
                    self.gc
                        .write_raw(self.cell, HEADER_WORDS + (i + 1) as u32, bits);
                }
                self.gc
                    .write_raw(self.cell, HEADER_WORDS + index as u32, val.to_bits());
                self.set_inline_len(cur + 1);
                return;
            }
        }
        if let Some(v) = self.ensure_vec() {
            v.insert(index, val);
        }
    }

    /// Removes the element at `index`, shifting later elements down.
    #[inline]
    pub fn remove(&mut self, index: usize) -> Option<JsValue> {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            if index >= cur {
                return None;
            }
            let removed = JsValue::from_bits(self.gc.read(self.cell, HEADER_WORDS + index as u32));
            for i in index..(cur - 1) {
                let bits = self.gc.read(self.cell, HEADER_WORDS + (i + 1) as u32);
                self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, bits);
            }
            self.gc
                .write_raw(self.cell, HEADER_WORDS + (cur - 1) as u32, 0);
            self.set_inline_len(cur - 1);
            Some(removed)
        } else {
            let v = self.tables.arrays.get_mut(self.payload_idx)?;
            (index < v.len()).then(|| v.remove(index))
        }
    }

    /// Removes all elements.
    #[inline]
    pub fn clear(&mut self) {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            for i in 0..cur {
                self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, 0);
            }
            self.set_inline_len(0);
        } else if let Some(v) = self.tables.arrays.get_mut(self.payload_idx) {
            v.clear();
        }
    }

    /// Reserves capacity for `additional` more elements.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            let cap = inline_array_cap(self.gc, self.cell);
            if cur.saturating_add(additional) <= cap {
                return;
            }
        }
        if let Some(v) = self.ensure_vec() {
            v.reserve(additional);
        }
    }

    /// Appends every element of `vals`.
    #[inline]
    pub fn extend_from_slice(&mut self, vals: &[JsValue]) {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            let cap = inline_array_cap(self.gc, self.cell);
            if cur.saturating_add(vals.len()) <= cap {
                for (i, &v) in vals.iter().enumerate() {
                    self.gc
                        .write_raw(self.cell, HEADER_WORDS + (cur + i) as u32, v.to_bits());
                }
                self.set_inline_len(cur + vals.len());
                return;
            }
        }
        if let Some(v) = self.ensure_vec() {
            v.extend_from_slice(vals);
        }
    }

    /// Appends every element yielded by `vals`.
    #[inline]
    pub fn extend<I: IntoIterator<Item = JsValue>>(&mut self, vals: I) {
        if let Some(v) = self.ensure_vec() {
            v.extend(vals);
        }
    }

    /// Replaces `range` with `replace_with` and returns the removed elements.
    #[inline]
    pub fn splice<R, I>(&mut self, range: R, replace_with: I) -> Vec<JsValue>
    where
        R: RangeBounds<usize>,
        I: IntoIterator<Item = JsValue>,
    {
        self.ensure_vec()
            .map_or_else(Vec::new, |v| v.splice(range, replace_with).collect())
    }

    /// Removes `range` and returns the removed elements.
    #[inline]
    pub fn drain<R: RangeBounds<usize>>(&mut self, range: R) -> Vec<JsValue> {
        self.ensure_vec()
            .map_or_else(Vec::new, |v| v.drain(range).collect())
    }

    /// Replaces all elements with `vals`.
    #[inline]
    pub fn replace_all(&mut self, vals: Vec<JsValue>) -> Vec<JsValue> {
        if self.payload_idx == u32::MAX {
            let cur = self.inline_len();
            let mut old = Vec::with_capacity(cur);
            for i in 0..cur {
                old.push(JsValue::from_bits(
                    self.gc.read(self.cell, HEADER_WORDS + i as u32),
                ));
            }
            let cap = inline_array_cap(self.gc, self.cell);
            if vals.len() <= cap {
                for (i, &v) in vals.iter().enumerate() {
                    self.gc
                        .write_raw(self.cell, HEADER_WORDS + i as u32, v.to_bits());
                }
                for i in vals.len()..cur {
                    self.gc.write_raw(self.cell, HEADER_WORDS + i as u32, 0);
                }
                self.set_inline_len(vals.len());
                return old;
            }
        }
        self.ensure_vec()
            .map_or_else(Vec::new, |v| std::mem::replace(v, vals))
    }

    /// Runs `f` with the element vector for edits the other methods do not cover.
    #[inline]
    pub fn with_vec<R>(&mut self, f: impl FnOnce(&mut Vec<JsValue>) -> R) -> R {
        match self.ensure_vec() {
            Some(v) => f(v),
            None => {
                let mut empty = Vec::new();
                f(&mut empty)
            }
        }
    }
}

impl Deref for ArrayViewMut<'_> {
    type Target = [JsValue];

    #[inline]
    fn deref(&self) -> &[JsValue] {
        if self.payload_idx == u32::MAX {
            inline_array_slice(self.gc, self.cell)
        } else {
            self.tables
                .arrays
                .get(self.payload_idx)
                .map_or(&[], Vec::as_slice)
        }
    }
}

impl DerefMut for ArrayViewMut<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [JsValue] {
        if self.payload_idx == u32::MAX {
            inline_array_slice_mut(self.gc, self.cell)
        } else {
            self.tables
                .arrays
                .get_mut(self.payload_idx)
                .map_or(&mut [], Vec::as_mut_slice)
        }
    }
}

/// Read-only view of a bytecode closure.
#[derive(Clone, Copy)]
pub struct FnView<'a> {
    gc: &'a Gc,
    tables: &'a SideTables,
    cell: u32,
}

impl<'a> FnView<'a> {
    /// Returns the handle stored in `field`, typed by the target cell.
    #[inline]
    fn field(self, field: HandleField) -> Option<Handle> {
        handle_from_cell(self.gc, fn_cell::handle_field(self.gc, self.cell, field))
    }

    /// Returns `true` if state bit `bit` is set.
    #[inline]
    fn has(self, bit: u32) -> bool {
        fn_cell::state_bits(self.gc, self.cell) & bit != 0
    }

    /// Returns the bound value in word `off` if state bit `bit` is set.
    #[inline]
    fn bound(self, off: u32, bit: u32) -> Option<JsValue> {
        self.has(bit)
            .then(|| JsValue::from_bits(self.gc.read(self.cell, off)))
    }

    /// Returns the function prototype table index.
    #[inline]
    pub fn proto_id(self) -> u32 {
        self.gc.shape(self.cell)
    }

    /// Returns the captured heap context handle.
    #[inline]
    pub fn context(self) -> Option<Handle> {
        let context = self.gc.storage(self.cell);
        (context != 0).then(|| Handle::new(HeapKind::Context, context))
    }

    /// Returns `true` for an `async` function.
    #[inline]
    pub fn is_async(self) -> bool {
        self.has(fn_cell::IS_ASYNC)
    }

    /// Returns `true` for a generator function.
    #[inline]
    pub fn is_generator(self) -> bool {
        self.has(fn_cell::IS_GENERATOR)
    }

    /// Returns `true` if `prototype` is created on first access.
    #[inline]
    pub fn has_lazy_proto(self) -> bool {
        self.has(fn_cell::LAZY_PROTO)
    }

    /// Returns the `prototype` object handle.
    #[inline]
    pub fn prototype(self) -> Option<Handle> {
        self.field(HandleField::Prototype)
    }

    /// Returns the own property bag handle.
    #[inline]
    pub fn props(self) -> Option<Handle> {
        self.field(HandleField::Props)
    }

    /// Returns the parent constructor for `class extends`.
    #[inline]
    pub fn super_ctor(self) -> Option<Handle> {
        self.field(HandleField::SuperCtor)
    }

    /// Returns the custom `[[Prototype]]` handle (`None` for both default and explicit `null`).
    #[inline]
    pub fn proto(self) -> Option<Handle> {
        let raw = self.gc.proto(self.cell);
        if raw == fn_cell::PROTO_NULL_SENTINEL {
            return None;
        }
        handle_from_cell(self.gc, raw)
    }

    /// Returns whether the function's `[[Prototype]]` was explicitly set to `null`.
    #[inline]
    pub fn has_null_proto(self) -> bool {
        self.gc.proto(self.cell) == fn_cell::PROTO_NULL_SENTINEL
    }

    /// Returns the bound `this` of an arrow function.
    #[inline]
    pub fn bound_this(self) -> Option<JsValue> {
        self.bound(fn_cell::BOUND_THIS, fn_cell::HAS_BOUND_THIS)
    }

    /// Returns the bound `new.target` of an arrow function.
    #[inline]
    pub fn bound_new_target(self) -> Option<JsValue> {
        self.bound(fn_cell::BOUND_NEW_TARGET, fn_cell::HAS_BOUND_NEW_TARGET)
    }

    /// Returns the captured `with` scope objects.
    #[inline]
    pub fn captured_with_stack(self) -> Option<&'a [JsValue]> {
        if !self.has(fn_cell::HAS_WITH_STACK) {
            return None;
        }
        self.tables
            .with_stacks
            .get(&self.cell)
            .map(|stack| stack.values.as_slice())
    }

    /// Returns the captured active constructor handle for an arrow inside a derived constructor.
    #[inline]
    pub fn active_fn(self) -> Option<Handle> {
        if !self.has(fn_cell::HAS_ACTIVE_FN) {
            return None;
        }
        self.tables.active_fns.get(&self.cell).copied()
    }

    /// Returns a copy of the closure record.
    #[inline]
    pub fn to_closure(self) -> JsClosure {
        JsClosure {
            proto_id: self.proto_id(),
            context: self.context(),
            is_async: self.is_async(),
            is_generator: self.is_generator(),
            has_lazy_proto: self.has_lazy_proto(),
            prototype: self.prototype(),
            props: self.props(),
            super_ctor: self.super_ctor(),
            proto: self.proto(),
            bound_this: self.bound_this(),
            bound_new_target: self.bound_new_target(),
            captured_with_stack: self.captured_with_stack().map(|s| Box::new(s.to_vec())),
        }
    }
}

/// Mutable view of a bytecode closure.
pub struct FnViewMut<'a> {
    gc: &'a mut Gc,
    tables: &'a mut SideTables,
    cell: u32,
}

impl FnViewMut<'_> {
    /// Returns a read-only view of the same closure.
    #[inline]
    pub fn view(&self) -> FnView<'_> {
        FnView {
            gc: &*self.gc,
            tables: &*self.tables,
            cell: self.cell,
        }
    }

    /// Returns the function prototype table index.
    #[inline]
    pub fn proto_id(&self) -> u32 {
        self.view().proto_id()
    }

    /// Returns `true` for an `async` function.
    #[inline]
    pub fn is_async(&self) -> bool {
        self.view().is_async()
    }

    /// Returns `true` for a generator function.
    #[inline]
    pub fn is_generator(&self) -> bool {
        self.view().is_generator()
    }

    /// Returns the bound `this` of an arrow function.
    #[inline]
    pub fn bound_this(&self) -> Option<JsValue> {
        self.view().bound_this()
    }

    /// Returns the bound `new.target` of an arrow function.
    #[inline]
    pub fn bound_new_target(&self) -> Option<JsValue> {
        self.view().bound_new_target()
    }

    /// Returns `true` if `prototype` is created on first access.
    #[inline]
    pub fn has_lazy_proto(&self) -> bool {
        self.view().has_lazy_proto()
    }

    /// Sets whether `prototype` is created on first access.
    #[inline]
    pub fn set_has_lazy_proto(&mut self, lazy: bool) {
        fn_cell::set_state_bit(self.gc, self.cell, fn_cell::LAZY_PROTO, lazy);
    }

    /// Returns the `prototype` object handle.
    #[inline]
    pub fn prototype(&self) -> Option<Handle> {
        self.view().prototype()
    }

    /// Sets the `prototype` object handle.
    #[inline]
    pub fn set_prototype(&mut self, prototype: Option<Handle>) {
        fn_cell::set_handle_field(self.gc, self.cell, HandleField::Prototype, prototype);
    }

    /// Returns the own property bag handle.
    #[inline]
    pub fn props(&self) -> Option<Handle> {
        self.view().props()
    }

    /// Sets the own property bag handle.
    #[inline]
    pub fn set_props(&mut self, props: Option<Handle>) {
        fn_cell::set_handle_field(self.gc, self.cell, HandleField::Props, props);
    }

    /// Returns the parent constructor for `class extends`.
    #[inline]
    pub fn super_ctor(&self) -> Option<Handle> {
        self.view().super_ctor()
    }

    /// Sets the parent constructor for `class extends`.
    #[inline]
    pub fn set_super_ctor(&mut self, ctor: Option<Handle>) {
        fn_cell::set_handle_field(self.gc, self.cell, HandleField::SuperCtor, ctor);
    }

    /// Returns the custom `[[Prototype]]` handle (`None` for both default and explicit `null`).
    #[inline]
    pub fn proto(&self) -> Option<Handle> {
        self.view().proto()
    }

    /// Returns whether the function's `[[Prototype]]` was explicitly set to `null`.
    #[inline]
    pub fn has_null_proto(&self) -> bool {
        self.view().has_null_proto()
    }

    /// Sets the custom `[[Prototype]]` handle.
    #[inline]
    pub fn set_proto(&mut self, proto: Option<Handle>) {
        self.gc.set_proto(self.cell, proto.map_or(0, Handle::index));
    }

    /// Marks the function's `[[Prototype]]` as explicitly `null` (distinct from default `0`).
    #[inline]
    pub fn set_null_proto(&mut self) {
        self.gc
            .set_proto_raw(self.cell, fn_cell::PROTO_NULL_SENTINEL);
    }

    /// Sets the bound `this` of an arrow function.
    #[inline]
    pub fn set_bound_this(&mut self, this: Option<JsValue>) {
        fn_cell::set_bound_value(
            self.gc,
            self.cell,
            fn_cell::BOUND_THIS,
            fn_cell::HAS_BOUND_THIS,
            this,
        );
    }

    /// Sets the bound `new.target` of an arrow function.
    #[inline]
    pub fn set_bound_new_target(&mut self, new_target: Option<JsValue>) {
        fn_cell::set_bound_value(
            self.gc,
            self.cell,
            fn_cell::BOUND_NEW_TARGET,
            fn_cell::HAS_BOUND_NEW_TARGET,
            new_target,
        );
    }

    /// Sets the captured `with` scope objects.
    ///
    /// The new stack is not charged to the heap budget.
    #[inline]
    pub fn set_captured_with_stack(&mut self, stack: Option<Vec<JsValue>>) {
        fn_cell::set_with_stack(self.gc, self.tables, self.cell, stack, 0);
    }

    /// Installs or clears the captured active constructor handle for an arrow inside a derived constructor.
    #[inline]
    pub fn set_active_fn(&mut self, active_fn: Option<Handle>) {
        fn_cell::set_active_fn(self.gc, self.tables, self.cell, active_fn);
    }

    /// Sets the captured heap context handle.
    #[inline]
    pub fn set_context(&mut self, context: Option<Handle>) {
        fn_cell::set_context(self.gc, self.cell, context);
    }
}

/// Read-only view of any heap cell, by kind.
#[derive(Clone)]
pub enum CellRef<'a> {
    /// String payload.
    String(&'a JsString),
    /// Ordinary object.
    Object(ObjView<'a>),
    /// Dense array.
    Array(ArrayView<'a>),
    /// Bytecode closure.
    Function(FnView<'a>),
    /// Native or host function.
    NativeFn(NativeFnId),
    /// Promise payload.
    Promise(&'a JsPromise),
    /// Map payload.
    Map(&'a JsMap),
    /// Set payload.
    Set(&'a JsSet),
    /// Symbol payload.
    Symbol(&'a JsSymbol),
    /// `ArrayBuffer` payload.
    ArrayBuffer(&'a JsArrayBuffer),
    /// Typed array payload.
    TypedArray(&'a JsTypedArray),
    /// `RegExp` payload.
    RegExp(&'a JsRegExp),
    /// Generator payload.
    Generator(&'a JsGenerator),
    /// Proxy payload.
    Proxy(&'a JsProxy),
    /// `WeakMap` payload.
    WeakMap(&'a JsWeakMap),
    /// `WeakSet` payload.
    WeakSet(&'a JsWeakSet),
    /// `WeakRef` payload.
    WeakRef(&'a JsWeakRef),
    /// `FinalizationRegistry` payload.
    FinalizationRegistry(&'a JsFinalizationRegistry),
    /// `BigInt` value.
    BigInt(crate::bigint::JsBigInt),
    /// `DataView` payload.
    DataView(&'a JsDataView),
    /// `SharedArrayBuffer` bytes.
    SharedArrayBuffer(&'a Vec<u8>),
    /// Iterator helper payload.
    Iterator(&'a JsIterator),
    /// Heap context view.
    Context(CtxView<'a>),
}

impl CellRef<'_> {
    /// Returns the kind of the cell.
    pub fn kind(&self) -> HeapKind {
        match self {
            Self::String(_) => HeapKind::String,
            Self::Object(_) => HeapKind::Object,
            Self::Array(_) => HeapKind::Array,
            Self::Function(_) => HeapKind::Function,
            Self::NativeFn(_) => HeapKind::NativeFn,
            Self::Promise(_) => HeapKind::Promise,
            Self::Map(_) => HeapKind::Map,
            Self::Set(_) => HeapKind::Set,
            Self::Symbol(_) => HeapKind::Symbol,
            Self::ArrayBuffer(_) => HeapKind::ArrayBuffer,
            Self::TypedArray(_) => HeapKind::TypedArray,
            Self::RegExp(_) => HeapKind::RegExp,
            Self::Generator(_) => HeapKind::Generator,
            Self::Proxy(_) => HeapKind::Proxy,
            Self::WeakMap(_) => HeapKind::WeakMap,
            Self::WeakSet(_) => HeapKind::WeakSet,
            Self::WeakRef(_) => HeapKind::WeakRef,
            Self::FinalizationRegistry(_) => HeapKind::FinalizationRegistry,
            Self::BigInt(_) => HeapKind::BigInt,
            Self::DataView(_) => HeapKind::DataView,
            Self::SharedArrayBuffer(_) => HeapKind::SharedArrayBuffer,
            Self::Iterator(_) => HeapKind::Iterator,
            Self::Context(_) => HeapKind::Context,
        }
    }
}

/// Mutable view of any heap cell, by kind.
pub enum CellMut<'a> {
    /// String payload.
    String(&'a JsString),
    /// Ordinary object.
    Object(ObjViewMut<'a>),
    /// Dense array.
    Array(ArrayViewMut<'a>),
    /// Bytecode closure.
    Function(FnViewMut<'a>),
    /// Native or host function.
    NativeFn(NativeFnId),
    /// Promise payload.
    Promise(&'a mut JsPromise),
    /// Map payload.
    Map(&'a mut JsMap),
    /// Set payload.
    Set(&'a mut JsSet),
    /// Symbol payload.
    Symbol(&'a mut JsSymbol),
    /// `ArrayBuffer` payload.
    ArrayBuffer(&'a JsArrayBuffer),
    /// Typed array payload.
    TypedArray(&'a JsTypedArray),
    /// `RegExp` payload.
    RegExp(&'a mut JsRegExp),
    /// Generator payload.
    Generator(&'a mut JsGenerator),
    /// Proxy payload.
    Proxy(&'a mut JsProxy),
    /// `WeakMap` payload.
    WeakMap(&'a mut JsWeakMap),
    /// `WeakSet` payload.
    WeakSet(&'a mut JsWeakSet),
    /// `WeakRef` payload.
    WeakRef(&'a mut JsWeakRef),
    /// `FinalizationRegistry` payload.
    FinalizationRegistry(&'a mut JsFinalizationRegistry),
    /// `BigInt` value.
    BigInt(crate::bigint::JsBigInt),
    /// `DataView` payload.
    DataView(&'a mut JsDataView),
    /// `SharedArrayBuffer` bytes.
    SharedArrayBuffer(&'a Vec<u8>),
    /// Iterator helper payload.
    Iterator(&'a mut JsIterator),
    /// Heap context view.
    Context(CtxViewMut<'a>),
}

/// Generates a read accessor and a mutable accessor for a side-table payload kind.
macro_rules! payload_accessors {
    ($($variant:ident => $table:ident, $get:ident, [$($vis:vis $get_mut:ident)?], $ty:ty;)*) => {
        impl super::Heap {
            $(
                #[doc = concat!("Returns the `", stringify!($variant), "` payload of `handle`.")]
                #[inline]
                pub fn $get(&self, handle: Handle) -> Option<&$ty> {
                    let cell = handle.index();
                    if !self.gc.is_allocated(cell)
                        || self.gc.kind(cell) != HeapKind::$variant as u8
                    {
                        return None;
                    }
                    debug_assert!(cache_is_current(&self.gc, &self.tables, cell));
                    let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                    self.tables.$table.get(idx)
                }

                $(
                #[doc = concat!("Returns the `", stringify!($variant), "` payload of `handle` for modification.")]
                #[doc = ""]
                #[doc = "Runs the write barrier for the cell."]
                #[inline]
                $vis fn $get_mut(&mut self, handle: Handle) -> Option<&mut $ty> {
                    let cell = handle.index();
                    if !self.gc.is_allocated(cell)
                        || self.gc.kind(cell) != HeapKind::$variant as u8
                    {
                        return None;
                    }
                    self.gc.barrier(cell);
                    let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
                    self.tables.$table.get_mut(idx)
                }
                )?
            )*
        }
    };
}

payload_accessors! {
    String => strings, js_string, [pub(crate) js_string_mut], JsString;
    Promise => promises, promise, [pub promise_mut], JsPromise;
    Map => maps, map, [pub map_mut], JsMap;
    Set => sets, js_set, [pub js_set_mut], JsSet;
    Symbol => symbols, symbol, [pub symbol_mut], JsSymbol;
    ArrayBuffer => array_buffers, array_buffer, [pub(crate) array_buffer_mut], JsArrayBuffer;
    TypedArray => typed_arrays, typed_array, [], JsTypedArray;
    RegExp => regexps, regexp, [pub regexp_mut], JsRegExp;
    Generator => generators, generator, [pub generator_mut], JsGenerator;
    Proxy => proxies, proxy, [pub proxy_mut], JsProxy;
    WeakMap => weak_maps, weak_map, [pub weak_map_mut], JsWeakMap;
    WeakSet => weak_sets, weak_set, [pub weak_set_mut], JsWeakSet;
    WeakRef => weak_refs, weak_ref, [pub weak_ref_mut], JsWeakRef;
    FinalizationRegistry => finalization_registries, finalization_registry, [pub finalization_registry_mut], JsFinalizationRegistry;
    DataView => data_views, data_view, [pub data_view_mut], JsDataView;
    SharedArrayBuffer => shared_array_buffers, shared_buffer, [pub(crate) shared_buffer_mut], Vec<u8>;
    Iterator => iterators, iterator, [pub iterator_mut], JsIterator;
}

impl super::Heap {
    /// Returns `true` if `handle` refers to a live cell.
    #[inline]
    pub fn is_live(&self, handle: Handle) -> bool {
        let cell = handle.index();
        self.gc.is_live(cell) && self.gc.kind(cell) == handle.kind() as u8
    }

    /// Returns the kind of the live cell at `handle`.
    #[inline]
    pub fn kind_of(&self, handle: Handle) -> Option<HeapKind> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        heap_kind_from_u8(self.gc.kind(cell))
    }

    /// Returns a read-only view of the cell at `handle`.
    #[inline]
    pub fn cell(&self, handle: Handle) -> Option<CellRef<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        let hk = heap_kind_from_u8(self.gc.kind(cell))?;
        let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
        Some(match hk {
            HeapKind::String => CellRef::String(self.tables.strings.get(idx)?),
            HeapKind::Object => CellRef::Object(ObjView {
                gc: &self.gc,
                tables: &self.tables,
                cell,
            }),
            HeapKind::Array => {
                let elems = if self.gc.flags(cell).contains(ARRAY_FLAG_INLINE) {
                    inline_array_slice(&self.gc, cell)
                } else {
                    self.tables.arrays.get(idx)?.as_slice()
                };
                CellRef::Array(ArrayView { elems })
            }
            HeapKind::Function => CellRef::Function(FnView {
                gc: &self.gc,
                tables: &self.tables,
                cell,
            }),
            HeapKind::NativeFn => CellRef::NativeFn(*self.tables.native_fns.get(idx)?),
            HeapKind::Promise => CellRef::Promise(self.tables.promises.get(idx)?),
            HeapKind::Map => CellRef::Map(self.tables.maps.get(idx)?),
            HeapKind::Set => CellRef::Set(self.tables.sets.get(idx)?),
            HeapKind::Symbol => CellRef::Symbol(self.tables.symbols.get(idx)?),
            HeapKind::ArrayBuffer => CellRef::ArrayBuffer(self.tables.array_buffers.get(idx)?),
            HeapKind::TypedArray => CellRef::TypedArray(self.tables.typed_arrays.get(idx)?),
            HeapKind::RegExp => CellRef::RegExp(self.tables.regexps.get(idx)?),
            HeapKind::Generator => CellRef::Generator(self.tables.generators.get(idx)?),
            HeapKind::Proxy => CellRef::Proxy(self.tables.proxies.get(idx)?),
            HeapKind::WeakMap => CellRef::WeakMap(self.tables.weak_maps.get(idx)?),
            HeapKind::WeakSet => CellRef::WeakSet(self.tables.weak_sets.get(idx)?),
            HeapKind::WeakRef => CellRef::WeakRef(self.tables.weak_refs.get(idx)?),
            HeapKind::FinalizationRegistry => {
                CellRef::FinalizationRegistry(self.tables.finalization_registries.get(idx)?)
            }
            HeapKind::BigInt => {
                if self.gc.flags(cell).contains(BIGINT_FLAG_LARGE) {
                    let b = self.tables.large_bigint_cells.get(&cell)?;
                    CellRef::BigInt(crate::bigint::JsBigInt::Large(Box::new(b.clone())))
                } else {
                    let lo = self.gc.read(cell, BIGINT_LO_OFFSET);
                    let hi = self.gc.read(cell, BIGINT_HI_OFFSET);
                    CellRef::BigInt(crate::bigint::JsBigInt::Small(
                        (u128::from(lo) | (u128::from(hi) << 64)) as i128,
                    ))
                }
            }
            HeapKind::DataView => CellRef::DataView(self.tables.data_views.get(idx)?),
            HeapKind::SharedArrayBuffer => {
                CellRef::SharedArrayBuffer(self.tables.shared_array_buffers.get(idx)?)
            }
            HeapKind::Iterator => CellRef::Iterator(self.tables.iterators.get(idx)?),
            HeapKind::Context => CellRef::Context(CtxView { gc: &self.gc, cell }),
        })
    }

    /// Returns a mutable view of the cell at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn cell_mut(&mut self, handle: Handle) -> Option<CellMut<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        let hk = heap_kind_from_u8(self.gc.kind(cell))?;
        self.gc.barrier(cell);
        let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
        Some(match hk {
            HeapKind::String => CellMut::String(self.tables.strings.get(idx)?),
            HeapKind::Object => CellMut::Object(ObjViewMut {
                gc: &mut self.gc,
                tables: &mut self.tables,
                cell,
            }),
            HeapKind::Array => {
                let (payload_idx, old_vec_len) = if self.gc.flags(cell).contains(ARRAY_FLAG_INLINE)
                {
                    (u32::MAX, 0)
                } else {
                    let len = self.tables.arrays.get(idx)?.len();
                    (idx, len)
                };
                CellMut::Array(ArrayViewMut {
                    gc: &mut self.gc,
                    tables: &mut self.tables,
                    side_bytes: &mut self.side_bytes,
                    cell,
                    payload_idx,
                    old_vec_len,
                })
            }
            HeapKind::Function => CellMut::Function(FnViewMut {
                gc: &mut self.gc,
                tables: &mut self.tables,
                cell,
            }),
            HeapKind::NativeFn => CellMut::NativeFn(*self.tables.native_fns.get(idx)?),
            HeapKind::Promise => CellMut::Promise(self.tables.promises.get_mut(idx)?),
            HeapKind::Map => CellMut::Map(self.tables.maps.get_mut(idx)?),
            HeapKind::Set => CellMut::Set(self.tables.sets.get_mut(idx)?),
            HeapKind::Symbol => CellMut::Symbol(self.tables.symbols.get_mut(idx)?),
            HeapKind::ArrayBuffer => CellMut::ArrayBuffer(self.tables.array_buffers.get(idx)?),
            HeapKind::TypedArray => CellMut::TypedArray(self.tables.typed_arrays.get(idx)?),
            HeapKind::RegExp => CellMut::RegExp(self.tables.regexps.get_mut(idx)?),
            HeapKind::Generator => CellMut::Generator(self.tables.generators.get_mut(idx)?),
            HeapKind::Proxy => CellMut::Proxy(self.tables.proxies.get_mut(idx)?),
            HeapKind::WeakMap => CellMut::WeakMap(self.tables.weak_maps.get_mut(idx)?),
            HeapKind::WeakSet => CellMut::WeakSet(self.tables.weak_sets.get_mut(idx)?),
            HeapKind::WeakRef => CellMut::WeakRef(self.tables.weak_refs.get_mut(idx)?),
            HeapKind::FinalizationRegistry => {
                CellMut::FinalizationRegistry(self.tables.finalization_registries.get_mut(idx)?)
            }
            HeapKind::BigInt => {
                if self.gc.flags(cell).contains(BIGINT_FLAG_LARGE) {
                    let b = self.tables.large_bigint_cells.get(&cell)?;
                    CellMut::BigInt(crate::bigint::JsBigInt::Large(Box::new(b.clone())))
                } else {
                    let lo = self.gc.read(cell, BIGINT_LO_OFFSET);
                    let hi = self.gc.read(cell, BIGINT_HI_OFFSET);
                    CellMut::BigInt(crate::bigint::JsBigInt::Small(
                        (u128::from(lo) | (u128::from(hi) << 64)) as i128,
                    ))
                }
            }
            HeapKind::DataView => CellMut::DataView(self.tables.data_views.get_mut(idx)?),
            HeapKind::SharedArrayBuffer => {
                CellMut::SharedArrayBuffer(self.tables.shared_array_buffers.get(idx)?)
            }
            HeapKind::Iterator => CellMut::Iterator(self.tables.iterators.get_mut(idx)?),
            HeapKind::Context => CellMut::Context(CtxViewMut {
                gc: &mut self.gc,
                cell,
            }),
        })
    }

    /// Returns a read-only view of the ordinary object at `handle`.
    #[inline]
    pub fn obj(&self, handle: Handle) -> Option<ObjView<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Object as u8 {
            return None;
        }
        Some(ObjView {
            gc: &self.gc,
            tables: &self.tables,
            cell,
        })
    }

    /// Returns a mutable view of the ordinary object at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn obj_mut(&mut self, handle: Handle) -> Option<ObjViewMut<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Object as u8 {
            return None;
        }
        self.gc.barrier(cell);
        Some(ObjViewMut {
            gc: &mut self.gc,
            tables: &mut self.tables,
            cell,
        })
    }

    /// Returns a read-only view of the context at `handle`.
    #[inline]
    pub fn context(&self, handle: Handle) -> Option<CtxView<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Context as u8 {
            return None;
        }
        Some(CtxView { gc: &self.gc, cell })
    }

    /// Returns a mutable view of the context at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn context_mut(&mut self, handle: Handle) -> Option<CtxViewMut<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Context as u8 {
            return None;
        }
        self.gc.barrier(cell);
        Some(CtxViewMut {
            gc: &mut self.gc,
            cell,
        })
    }

    /// Returns a read-only view of the dense array at `handle`.
    #[inline]
    pub fn array(&self, handle: Handle) -> Option<ArrayView<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        debug_assert!(cache_is_current(&self.gc, &self.tables, cell));
        let elems = if self.gc.flags(cell).contains(ARRAY_FLAG_INLINE) {
            inline_array_slice(&self.gc, cell)
        } else {
            let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            self.tables.arrays.get(idx)?.as_slice()
        };
        Some(ArrayView { elems })
    }

    /// Returns a mutable view of the dense array at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn array_mut(&mut self, handle: Handle) -> Option<ArrayViewMut<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        self.gc.barrier(cell);
        let (payload_idx, old_vec_len) = if self.gc.flags(cell).contains(ARRAY_FLAG_INLINE) {
            (u32::MAX, 0)
        } else {
            let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            let len = self.tables.arrays.get(idx)?.len();
            (idx, len)
        };
        Some(ArrayViewMut {
            gc: &mut self.gc,
            tables: &mut self.tables,
            side_bytes: &mut self.side_bytes,
            cell,
            payload_idx,
            old_vec_len,
        })
    }

    /// Returns the length of the dense array at `handle`.
    #[inline]
    pub fn array_len(&self, handle: Handle) -> Option<usize> {
        self.array(handle).map(|a| a.len())
    }

    /// Runs `f` with the element slice of the dense array at `handle`.
    #[inline]
    pub fn with_elements<R>(&self, handle: Handle, f: impl FnOnce(&[JsValue]) -> R) -> Option<R> {
        self.array(handle).map(|a| f(a.as_slice()))
    }

    /// Runs `f` with the element vector of the dense array at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn with_elements_mut<R>(
        &mut self,
        handle: Handle,
        f: impl FnOnce(&mut Vec<JsValue>) -> R,
    ) -> Option<R> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Array as u8 {
            return None;
        }
        self.gc.barrier(cell);
        let (idx, old_vec_len) = if self.gc.flags(cell).contains(ARRAY_FLAG_INLINE) {
            (
                promote_inline_array(&mut self.gc, &mut self.tables, cell),
                0,
            )
        } else {
            let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
            let len = self.tables.arrays.get(idx)?.len();
            (idx, len)
        };
        let elems = self.tables.arrays.get_mut(idx)?;
        let out = f(elems);
        let new_vec_len = elems.len();
        sync_array_cell(&mut self.gc, cell, elems);
        let old_cost = array_side_cost(old_vec_len);
        let new_cost = array_side_cost(new_vec_len);
        if new_cost > old_cost {
            self.side_bytes = self.side_bytes.saturating_add(new_cost - old_cost);
        } else if old_cost > new_cost {
            self.shrink_accounting(old_cost - new_cost);
        }
        Some(out)
    }

    /// Returns a read-only view of the bytecode closure at `handle`.
    #[inline]
    pub fn func(&self, handle: Handle) -> Option<FnView<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Function as u8 {
            return None;
        }
        Some(FnView {
            gc: &self.gc,
            tables: &self.tables,
            cell,
        })
    }

    /// Returns a mutable view of the bytecode closure at `handle`.
    ///
    /// Runs the write barrier for the cell.
    #[inline]
    pub fn func_mut(&mut self, handle: Handle) -> Option<FnViewMut<'_>> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::Function as u8 {
            return None;
        }
        self.gc.barrier(cell);
        Some(FnViewMut {
            gc: &mut self.gc,
            tables: &mut self.tables,
            cell,
        })
    }

    /// Returns the native function id stored at `handle`.
    #[inline]
    pub fn native_fn(&self, handle: Handle) -> Option<NativeFnId> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) || self.gc.kind(cell) != HeapKind::NativeFn as u8 {
            return None;
        }
        let idx = self.gc.read(cell, PAYLOAD_INDEX_OFFSET) as u32;
        self.tables.native_fns.get(idx).copied()
    }

    /// Returns the inline `i128` `BigInt` value stored at `handle`, or `None` if large or non-BigInt.
    #[inline]
    pub fn bigint(&self, handle: Handle) -> Option<i128> {
        let cell = handle.index();
        if handle.kind() != HeapKind::BigInt
            || !self.gc.is_allocated(cell)
            || self.gc.kind(cell) != HeapKind::BigInt as u8
            || self.gc.flags(cell).contains(BIGINT_FLAG_LARGE)
        {
            return None;
        }
        let lo = self.gc.read(cell, BIGINT_LO_OFFSET);
        let hi = self.gc.read(cell, BIGINT_HI_OFFSET);
        Some((u128::from(lo) | (u128::from(hi) << 64)) as i128)
    }

    /// Returns the arbitrary-precision [`crate::bigint::JsBigInt`] stored at `handle`.
    #[inline]
    pub fn js_bigint(&self, handle: Handle) -> Option<crate::bigint::JsBigInt> {
        let cell = handle.index();
        if handle.kind() != HeapKind::BigInt
            || !self.gc.is_allocated(cell)
            || self.gc.kind(cell) != HeapKind::BigInt as u8
        {
            return None;
        }
        if self.gc.flags(cell).contains(BIGINT_FLAG_LARGE) {
            let b = self.tables.large_bigint_cells.get(&cell)?;
            Some(crate::bigint::JsBigInt::Large(Box::new(b.clone())))
        } else {
            let lo = self.gc.read(cell, BIGINT_LO_OFFSET);
            let hi = self.gc.read(cell, BIGINT_HI_OFFSET);
            Some(crate::bigint::JsBigInt::Small(
                (u128::from(lo) | (u128::from(hi) << 64)) as i128,
            ))
        }
    }

    /// Returns the `[[Prototype]]` of an ordinary object or closure.
    #[inline]
    pub fn proto_of(&self, handle: Handle) -> Option<Handle> {
        let cell = handle.index();
        if !self.gc.is_allocated(cell) {
            return None;
        }
        match heap_kind_from_u8(self.gc.kind(cell))? {
            HeapKind::Object | HeapKind::Function => {
                handle_from_cell(&self.gc, self.gc.proto(cell))
            }
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heap::Heap;

    #[test]
    fn obj_view_reads_and_writes_inline_and_overflow_slots() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let proto = heap.alloc_object(None)?;
        let h = heap.alloc_object(Some(proto))?;
        let total_slots = crate::heap::INLINE_PROP_SLOTS as u32 + 4;
        {
            let Some(mut o) = heap.obj_mut(h) else {
                return Err(crate::error::EcmaError::OutOfMemory);
            };
            for i in 0..total_slots {
                o.set_slot(i, JsValue::from_f64(f64::from(i)));
            }
            o.set_extensible(false);
        }
        let Some(o) = heap.obj(h) else {
            return Err(crate::error::EcmaError::OutOfMemory);
        };
        assert_eq!(o.slot_len(), total_slots);
        assert!(o.has_overflow());
        assert_eq!(o.slot(2), Some(JsValue::from_f64(2.0)));
        assert_eq!(
            o.slot(total_slots - 1),
            Some(JsValue::from_f64(f64::from(total_slots - 1)))
        );
        assert_eq!(o.slot(total_slots), None);
        assert_eq!(o.proto(), Some(proto));
        assert!(!o.extensible());
        assert!(!o.is_dict());
        assert_eq!(
            heap.get_object_slot(h, total_slots - 1),
            Some(JsValue::from_f64(f64::from(total_slots - 1)))
        );
        Ok(())
    }

    #[test]
    fn obj_view_accessor_set_and_clear() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let h = heap.alloc_object(None)?;
        let pair = AccessorPair {
            getter: Some(JsValue::from_f64(1.0)),
            setter: None,
        };
        if let Some(mut o) = heap.obj_mut(h) {
            o.set_accessor(0, Some(pair));
        }
        assert!(heap.obj(h).is_some_and(ObjView::has_accessors));
        assert_eq!(heap.obj(h).and_then(|o| o.accessor(0)), Some(pair));
        if let Some(mut o) = heap.obj_mut(h) {
            o.set_accessor(0, None);
        }
        assert!(heap.obj(h).is_some_and(|o| !o.has_accessors()));
        Ok(())
    }

    #[test]
    fn array_view_mut_vec_ops() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let one = JsValue::from_f64(1.0);
        let two = JsValue::from_f64(2.0);
        let h = heap.alloc_array(vec![one])?;
        if let Some(mut a) = heap.array_mut(h) {
            a.push(two);
            a.insert(0, two);
            assert!(a.set(1, two));
            assert!(!a.set(9, two));
            let removed = a.splice(0..1, [one, one]);
            assert_eq!(removed, vec![two]);
            a.reverse();
        }
        assert_eq!(heap.array_len(h), Some(4));
        assert_eq!(
            heap.with_elements(h, <[JsValue]>::to_vec),
            Some(vec![two, two, one, one])
        );
        assert_eq!(heap.array(h).and_then(|a| a.at(3)), Some(one));
        assert_eq!(heap.with_elements_mut(h, |v| v.pop()), Some(Some(one)));
        assert!(heap.obj(h).is_none());
        Ok(())
    }

    #[test]
    fn cell_dispatches_by_kind() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let o = heap.alloc_object(None)?;
        let a = heap.alloc_array(Vec::new())?;
        let p = heap.alloc_promise()?;
        let n = heap.alloc_bigint(7)?;
        assert!(matches!(heap.cell(o), Some(CellRef::Object(_))));
        assert!(matches!(heap.cell(a), Some(CellRef::Array(_))));
        assert!(matches!(heap.cell(p), Some(CellRef::Promise(_))));
        assert_eq!(heap.kind_of(a), Some(HeapKind::Array));
        assert!(heap.promise(p).is_some());
        assert!(heap.promise_mut(p).is_some());
        assert!(heap.map(p).is_none());
        let nh = n.as_handle().ok_or(crate::error::EcmaError::OutOfMemory)?;
        assert_eq!(heap.bigint(nh), Some(7));
        assert!(matches!(heap.cell_mut(o), Some(CellMut::Object(_))));
        assert!(heap.is_live(o));
        Ok(())
    }

    #[test]
    fn mutable_view_runs_write_barrier() -> crate::error::EcmaResult<()> {
        let mut heap = Heap::default();
        let h = heap.alloc_object(None)?;
        let cell = h.index();
        let _ = heap.collect_garbage(&[JsValue::from_handle(h)]);
        assert_eq!(heap.gc.state(cell), Some(crate::gc::CellState::Old));
        let _ = heap.obj_mut(h);
        assert_eq!(heap.gc.state(cell), Some(crate::gc::CellState::Remembered));
        assert!(heap.gc.remembered().contains(&cell));
        Ok(())
    }
}
